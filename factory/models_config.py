"""Model declaration presets for PrismEval (Section 7 & Section 9)."""

from __future__ import annotations

from factory.eval_schemas import EvalCondition, ModelSpec

KEYLESS_MOCK_MODELS: list[ModelSpec] = [
    ModelSpec(
        model_id="mock/perfect-oracle",
        provider="mock",
        role="Keyless upper-bound baseline (oracle)",
        model_version="deterministic-v1",
        is_mock=True,
        concurrency_limit=16,
    ),
    ModelSpec(
        model_id="mock/random-guesser",
        provider="mock",
        role="Keyless chance baseline",
        model_version="deterministic-v1",
        is_mock=True,
        concurrency_limit=16,
    ),
    ModelSpec(
        model_id="mock/prior-only",
        provider="mock",
        role="Keyless blind/prior-shortcut baseline",
        model_version="deterministic-v1",
        is_mock=True,
        concurrency_limit=16,
    ),
]


DEFAULT_LIVE_MODELS: list[ModelSpec] = [
    ModelSpec(
        model_id="openai/gpt-4o",
        provider="openai",
        role="Evaluated VLM 1",
        concurrency_limit=4,
        conditions=[
            EvalCondition.REAL,
            EvalCondition.BLANK,
            EvalCondition.MISMATCHED,
            EvalCondition.TWIN,
        ],
    ),
    ModelSpec(
        model_id="anthropic/claude-3-7-sonnet-latest",
        provider="anthropic",
        role="Evaluated VLM 2",
        concurrency_limit=4,
        conditions=[
            EvalCondition.REAL,
            EvalCondition.BLANK,
            EvalCondition.MISMATCHED,
            EvalCondition.TWIN,
        ],
    ),
    ModelSpec(
        model_id="gemini/gemini-2.5-flash",
        provider="google",
        role="Evaluated VLM 3 (optional)",
        concurrency_limit=4,
        conditions=[
            EvalCondition.REAL,
            EvalCondition.TWIN,
        ],
    ),
]
