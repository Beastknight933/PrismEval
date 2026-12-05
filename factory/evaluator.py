"""Async multi-model VLM evaluator for PrismEval (Section 7).

Supports:
- Single litellm interface at temperature 0.0 across providers
- Structured JSON prompting + deterministic normalizer + hybrid grader
- Per-provider concurrency limits + exponential backoff retries
- Content-hash on-disk response caching
- Resumable append-only JSONL evaluation logs
- Keyless deterministic mock layer (perfect-oracle, random-guesser, prior-only)
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

from factory.eval_schemas import (
    AnswerType,
    EvalCase,
    EvalCondition,
    EvalRecord,
    ModelSpec,
    RunSummary,
)
from factory.grader import grade_prediction, summarize_model_records
from factory.normalizer import parse_and_normalize

PROMPT_VERSION = "v1.0"

SYSTEM_PROMPT = (
    "You are evaluating a chart or diagram image precisely. "
    "Read values directly from the provided image without assuming standard color conventions. "
    "Respond ONLY with a single JSON object matching this schema:\n"
    '{"answer": <number or string>, "unit": <string or null>, "confidence": <number between 0 and 1>}\n'
    'If the image is blank or does not contain enough information to answer, set "answer" to "cannot determine".'
)


CompletionFn = Callable[[ModelSpec, list[dict[str, Any]]], Awaitable[dict[str, Any]]]


@dataclass
class RetryConfig:
    """Retry and backoff settings for transient API/rate-limit errors."""

    max_attempts: int = 5
    base_delay_sec: float = 0.5
    max_delay_sec: float = 20.0
    jitter_ratio: float = 0.25


def build_user_prompt(case: EvalCase) -> str:
    """Format the task prompt without leaking ground truth or distractors."""
    lines = [f"Question: {case.question}"]
    if case.unit:
        lines.append(f"Expected unit (if numeric): {case.unit}")
    if case.choices:
        if isinstance(case.choices, dict):
            opts = ", ".join(f"{k}: {v}" for k, v in case.choices.items())
        else:
            opts = ", ".join(
                f"{chr(ord('A') + idx)}: {val}" for idx, val in enumerate(case.choices)
            )
        lines.append(f"Choices: {opts}")
    lines.append(
        'Return JSON only: {"answer": ..., "unit": ..., "confidence": ...}'
    )
    return "\n".join(lines)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_cache_key(
    model_id: str,
    temperature: float,
    prompt_text: str,
    image_bytes: bytes,
    prompt_version: str = PROMPT_VERSION,
) -> str:
    """Deterministic SHA-256 content-hash cache key."""
    img_hash = _sha256_bytes(image_bytes)
    material = json.dumps(
        {
            "prompt_version": prompt_version,
            "model_id": model_id,
            "temperature": temperature,
            "prompt_text": prompt_text,
            "image_sha256": img_hash,
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _encode_image_data_uri(image_bytes: bytes, image_path: str) -> str:
    suffix = Path(image_path).suffix.lower().lstrip(".")
    mime = "image/png" if suffix in {"", "png"} else f"image/{suffix}"
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_multimodal_messages(
    case: EvalCase,
    image_bytes: bytes,
) -> list[dict[str, Any]]:
    """Build OpenAI/litellm-compatible multimodal chat messages."""
    prompt_text = build_user_prompt(case)
    data_uri = _encode_image_data_uri(image_bytes, case.image_path)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        },
    ]


def _is_retryable_error(exc: Exception) -> bool:
    """Identify rate-limit, timeout, and transient server errors."""
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    retry_markers = (
        "ratelimit",
        "rate_limit",
        "429",
        "timeout",
        "timed out",
        "apiconnection",
        "connection",
        "serviceunavailable",
        "internalserver",
        "502",
        "503",
        "504",
        "overloaded",
    )
    return any(m in name or m in msg for m in retry_markers)


async def _default_litellm_call(
    model_spec: ModelSpec,
    messages: list[dict[str, Any]],
) -> dict[str, Any]:
    """Call a multimodal model via litellm at temperature 0."""
    try:
        import litellm  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "litellm is required for live VLM evaluation. Install requirements.txt or use keyless mock models."
        ) from exc

    response = await litellm.acompletion(
        model=model_spec.model_id,
        messages=messages,
        temperature=model_spec.temperature,
        max_tokens=model_spec.max_tokens,
    )
    choice = response.choices[0]
    content = choice.message.content
    if isinstance(content, list):
        content = "\n".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    usage_obj = getattr(response, "usage", None)
    usage = (
        usage_obj.model_dump()
        if hasattr(usage_obj, "model_dump")
        else (dict(usage_obj) if isinstance(usage_obj, dict) else {})
    )
    resolved_model = getattr(response, "model", None) or model_spec.model_id
    return {
        "raw_reply": content or "",
        "model_version": str(resolved_model),
        "usage": usage,
    }


def _mock_model_response(model_spec: ModelSpec, case: EvalCase) -> dict[str, Any]:
    """Deterministic keyless mock VLM baselines (Section 7)."""
    mid = model_spec.model_id.lower()

    if "perfect" in mid or "oracle" in mid:
        if case.condition == EvalCondition.BLANK:
            payload = {"answer": "cannot determine", "unit": None, "confidence": 0.99}
        elif case.condition == EvalCondition.MISMATCHED:
            if case.mismatched_image_answer is not None:
                payload = {
                    "answer": case.mismatched_image_answer,
                    "unit": case.unit,
                    "confidence": 0.92,
                }
            else:
                payload = {"answer": "cannot determine", "unit": None, "confidence": 0.95}
        else:
            payload = {
                "answer": case.ground_truth,
                "unit": case.unit,
                "confidence": 1.0,
            }
        return {
            "raw_reply": json.dumps(payload),
            "model_version": model_spec.model_version or "deterministic-v1",
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "mock": True},
        }

    if "prior" in mid:
        if case.prior_answer is not None:
            ans = case.prior_answer
        elif case.distractors:
            ans = case.distractors[0].value
        elif case.choices:
            if isinstance(case.choices, dict):
                ans = next(iter(case.choices.values()))
            else:
                ans = case.choices[0]
        else:
            ans = 0.0 if case.answer_type == AnswerType.NUMERIC else "unknown"
        payload = {"answer": ans, "unit": case.unit, "confidence": 0.75}
        return {
            "raw_reply": json.dumps(payload),
            "model_version": model_spec.model_version or "deterministic-v1",
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "mock": True},
        }

    # Default: deterministic random guesser seeded by (seed, task_id, condition).
    rng_seed = int(
        hashlib.sha256(
            f"{case.seed}:{case.task_id}:{case.condition.value}".encode("utf-8")
        ).hexdigest()[:16],
        16,
    )
    rng = random.Random(rng_seed)

    if case.answer_type == AnswerType.DISCRETE:
        pool: list[Any] = []
        if case.choices:
            pool = (
                list(case.choices.values())
                if isinstance(case.choices, dict)
                else list(case.choices)
            )
        else:
            pool = [case.ground_truth] + [d.value for d in case.distractors]
        ans = rng.choice(pool) if pool else "unknown"
    else:
        candidates: list[float] = []
        try:
            candidates.append(float(case.ground_truth))
        except (TypeError, ValueError):
            pass
        for d in case.distractors:
            try:
                candidates.append(float(d.value))
            except (TypeError, ValueError):
                pass
        if len(candidates) >= 2:
            lo, hi = min(candidates), max(candidates)
            span = max(hi - lo, 1.0)
            ans = round(rng.uniform(lo - 0.1 * span, hi + 0.1 * span), 2)
        else:
            ans = round(rng.uniform(0.0, 100.0), 2)

    payload = {"answer": ans, "unit": case.unit, "confidence": 0.25}
    return {
        "raw_reply": json.dumps(payload),
        "model_version": model_spec.model_version or "deterministic-v1",
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "mock": True},
    }


class ResponseCache:
    """Simple content-hash on-disk JSON cache."""

    def __init__(self, cache_dir: Path | None) -> None:
        self.cache_dir = cache_dir
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get(self, key: str) -> dict[str, Any] | None:
        if self.cache_dir is None:
            return None
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def set(self, key: str, value: dict[str, Any]) -> None:
        if self.cache_dir is None:
            return
        path = self.cache_dir / f"{key}.json"
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def load_completed_records(log_path: Path) -> list[EvalRecord]:
    """Read existing JSONL evaluation records for resumable runs."""
    if not log_path.exists():
        return []
    records: list[EvalRecord] = []
    with log_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(EvalRecord.model_validate_json(stripped))
            except Exception:
                # Ignore partially written trailing line if a crash occurred mid-flush.
                continue
    return records


class Evaluator:
    """Async VLM evaluation orchestrator with caching, backoff, and resumable JSONL logs."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        retry_config: RetryConfig | None = None,
        completion_fn: CompletionFn | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self.cache = ResponseCache(cache_dir)
        self.retry_config = retry_config or RetryConfig()
        self.completion_fn = completion_fn or _default_litellm_call
        self._sleep = sleep_fn or asyncio.sleep

    async def _call_with_backoff(
        self,
        model_spec: ModelSpec,
        messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        attempt = 0
        while True:
            attempt += 1
            try:
                return await self.completion_fn(model_spec, messages)
            except Exception as exc:
                if attempt >= self.retry_config.max_attempts or not _is_retryable_error(exc):
                    raise
                delay = min(
                    self.retry_config.max_delay_sec,
                    self.retry_config.base_delay_sec * (2 ** (attempt - 1)),
                )
                jitter = delay * self.retry_config.jitter_ratio * random.random()
                await self._sleep(delay + jitter)

    async def evaluate_case(
        self,
        case: EvalCase,
        model_spec: ModelSpec,
        semaphore: asyncio.Semaphore | None = None,
    ) -> EvalRecord:
        """Evaluate a single (task, condition) case against one model."""
        img_path = Path(case.image_path)
        image_bytes = img_path.read_bytes() if img_path.exists() else b""
        prompt_text = build_user_prompt(case)
        cache_key = compute_cache_key(
            model_id=model_spec.model_id,
            temperature=model_spec.temperature,
            prompt_text=prompt_text,
            image_bytes=image_bytes,
        )

        start = time.perf_counter()
        cached_hit = False
        error_msg: str | None = None
        response_data: dict[str, Any] | None = None

        if model_spec.is_mock:
            response_data = _mock_model_response(model_spec, case)
        else:
            cached_payload = self.cache.get(cache_key)
            if cached_payload is not None:
                response_data = cached_payload
                cached_hit = True
            else:
                messages = build_multimodal_messages(case, image_bytes)
                try:
                    if semaphore is not None:
                        async with semaphore:
                            response_data = await self._call_with_backoff(
                                model_spec, messages
                            )
                    else:
                        response_data = await self._call_with_backoff(
                            model_spec, messages
                        )
                    self.cache.set(cache_key, response_data)
                except Exception as exc:
                    error_msg = f"{type(exc).__name__}: {exc}"
                    response_data = {
                        "raw_reply": "",
                        "model_version": model_spec.model_version or model_spec.model_id,
                        "usage": {},
                    }

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        raw_reply = str(response_data.get("raw_reply", ""))
        model_version = str(
            response_data.get("model_version")
            or model_spec.model_version
            or model_spec.model_id
        )
        usage = response_data.get("usage") or {}

        norm = parse_and_normalize(
            raw_reply=raw_reply,
            answer_type=case.answer_type,
            expected_unit=case.unit,
            choices=case.choices,
        )
        is_correct, failure_type, matched_cause = grade_prediction(case, norm)

        return EvalRecord(
            task_id=case.task_id,
            seed=case.seed,
            axis=case.axis,
            tier=case.tier,
            condition=case.condition,
            model_id=model_spec.model_id,
            provider=model_spec.provider,
            model_version=model_version,
            temperature=model_spec.temperature,
            prompt_version=PROMPT_VERSION,
            cache_key=cache_key,
            raw_reply=raw_reply,
            parsed_json=norm.parsed_json,
            normalized_answer=norm.normalized_answer,
            normalized_unit=norm.normalized_unit,
            reported_confidence=norm.reported_confidence,
            parse_ok=norm.parse_ok,
            is_refusal=norm.is_refusal,
            is_correct=is_correct,
            failure_type=failure_type,
            matched_distractor_cause=matched_cause,
            ground_truth=case.ground_truth,
            answer_type=case.answer_type,
            latency_ms=elapsed_ms,
            cached=cached_hit,
            usage=usage,
            error=error_msg,
        )

    async def run_evaluation(
        self,
        cases: list[EvalCase],
        models: list[ModelSpec],
        log_path: Path | None = None,
        resume: bool = True,
    ) -> tuple[list[EvalRecord], list[RunSummary]]:
        """Evaluate all (case, model) pairs asynchronously with resumable JSONL logging."""
        existing_records: list[EvalRecord] = []
        completed_keys: set[tuple[str, EvalCondition, str]] = set()

        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            if resume and log_path.exists():
                existing_records = load_completed_records(log_path)
                # Keep only clean (non-error) records as completed so interrupted errors retry.
                clean_records = [r for r in existing_records if r.error is None]
                completed_keys = {
                    (r.task_id, r.condition, r.model_id) for r in clean_records
                }
                existing_records = clean_records

        semaphores: dict[str, asyncio.Semaphore] = {}
        for spec in models:
            if spec.provider not in semaphores:
                semaphores[spec.provider] = asyncio.Semaphore(max(1, spec.concurrency_limit))

        pending_pairs: list[tuple[EvalCase, ModelSpec]] = []
        for spec in models:
            allowed_conditions = set(spec.conditions)
            for case in cases:
                if case.condition not in allowed_conditions:
                    continue
                key = (case.task_id, case.condition, spec.model_id)
                if key in completed_keys:
                    continue
                pending_pairs.append((case, spec))

        write_lock = asyncio.Lock()
        new_records: list[EvalRecord] = []

        log_handle = (
            log_path.open("a", encoding="utf-8") if log_path is not None else None
        )
        try:
            async def _run_one(case: EvalCase, spec: ModelSpec) -> EvalRecord:
                rec = await self.evaluate_case(
                    case=case,
                    model_spec=spec,
                    semaphore=semaphores[spec.provider],
                )
                async with write_lock:
                    new_records.append(rec)
                    if log_handle is not None:
                        log_handle.write(rec.model_dump_json() + "\n")
                        log_handle.flush()
                return rec

            if pending_pairs:
                await asyncio.gather(*(_run_one(c, m) for c, m in pending_pairs))
        finally:
            if log_handle is not None:
                log_handle.close()

        # Deduplicate keeping latest clean record per (task_id, condition, model_id).
        merged: dict[tuple[str, EvalCondition, str], EvalRecord] = {}
        for rec in existing_records + new_records:
            merged[(rec.task_id, rec.condition, rec.model_id)] = rec

        # Preserve deterministic ordering by model then case order.
        ordered_records: list[EvalRecord] = []
        case_order = {(c.task_id, c.condition): i for i, c in enumerate(cases)}
        model_order = {m.model_id: i for i, m in enumerate(models)}
        ordered_records = sorted(
            merged.values(),
            key=lambda r: (
                model_order.get(r.model_id, 999),
                case_order.get((r.task_id, r.condition), 999999),
            ),
        )

        cases_by_key = {(c.task_id, c.condition): c for c in cases}
        summaries = [
            summarize_model_records(spec.model_id, ordered_records, cases_by_key)
            for spec in models
        ]
        return ordered_records, summaries
