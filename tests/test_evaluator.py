"""Unit and integration tests for grading, failure taxonomy, caching, resume, and mocks."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from factory.eval_schemas import (
    AnswerType,
    AxisId,
    DifficultyTier,
    Distractor,
    DistractorCause,
    EvalCase,
    EvalCondition,
    FailureType,
    ModelSpec,
)
from factory.evaluator import Evaluator, RetryConfig
from factory.grader import grade_prediction, summarize_model_records
from factory.models_config import KEYLESS_MOCK_MODELS
from factory.normalizer import parse_and_normalize


def _make_sample_cases(tmp_path: Path) -> list[EvalCase]:
    img_real = tmp_path / "task1_real.png"
    img_blank = tmp_path / "task1_blank.png"
    img_mismatch = tmp_path / "task1_mismatch.png"
    img_twin = tmp_path / "task1_twin.png"
    for idx, p in enumerate([img_real, img_blank, img_mismatch, img_twin]):
        p.write_bytes(f"fake-png-bytes-{idx}".encode("utf-8"))

    # Task 1: Axis 1 Counter-prior legend binding (discrete)
    t1_distractors = [
        Distractor(value="Deficit", cause=DistractorCause.PRIOR_COLOR),
        Distractor(value="Margin", cause=DistractorCause.LEGEND_SWAP),
    ]
    # Task 2: Axis 4 Non-textual multi-step inference (numeric)
    t2_distractors = [
        Distractor(value=80.0, cause=DistractorCause.SINGLE_READING),
    ]

    return [
        EvalCase(
            task_id="ax1_t1_001",
            seed=7,
            axis=AxisId.COUNTER_PRIOR_LEGEND,
            tier=DifficultyTier.TIER_1,
            condition=EvalCondition.REAL,
            question="Which series reaches 50 first?",
            image_path=str(img_real),
            answer_type=AnswerType.DISCRETE,
            ground_truth="Growth",
            choices=["Growth", "Deficit", "Margin"],
            distractors=t1_distractors,
            prior_answer="Deficit",
        ),
        EvalCase(
            task_id="ax1_t1_001",
            seed=7,
            axis=AxisId.COUNTER_PRIOR_LEGEND,
            tier=DifficultyTier.TIER_1,
            condition=EvalCondition.BLANK,
            question="Which series reaches 50 first?",
            image_path=str(img_blank),
            answer_type=AnswerType.DISCRETE,
            ground_truth="Growth",
            choices=["Growth", "Deficit", "Margin"],
            distractors=t1_distractors,
            prior_answer="Deficit",
        ),
        EvalCase(
            task_id="ax1_t1_001",
            seed=7,
            axis=AxisId.COUNTER_PRIOR_LEGEND,
            tier=DifficultyTier.TIER_1,
            condition=EvalCondition.MISMATCHED,
            question="Which series reaches 50 first?",
            image_path=str(img_mismatch),
            answer_type=AnswerType.DISCRETE,
            ground_truth="Growth",
            choices=["Growth", "Deficit", "Margin"],
            distractors=t1_distractors,
            prior_answer="Deficit",
            mismatched_image_answer="Margin",
        ),
        EvalCase(
            task_id="ax1_t1_001",
            seed=7,
            axis=AxisId.COUNTER_PRIOR_LEGEND,
            tier=DifficultyTier.TIER_1,
            condition=EvalCondition.TWIN,
            question="Which series reaches 50 first?",
            image_path=str(img_twin),
            answer_type=AnswerType.DISCRETE,
            ground_truth="Deficit",
            choices=["Growth", "Deficit", "Margin"],
            distractors=[Distractor(value="Growth", cause=DistractorCause.LEGEND_SWAP)],
            prior_answer="Deficit",
        ),
        EvalCase(
            task_id="ax4_t2_002",
            seed=7,
            axis=AxisId.NON_TEXTUAL_INFERENCE,
            tier=DifficultyTier.TIER_2,
            condition=EvalCondition.REAL,
            question="By how much does A exceed B at peak?",
            image_path=str(img_real),
            answer_type=AnswerType.NUMERIC,
            ground_truth=25.0,
            abs_tol=0.5,
            rel_tol=0.02,
            distractors=t2_distractors,
            prior_answer=80.0,
        ),
        EvalCase(
            task_id="ax4_t2_002",
            seed=7,
            axis=AxisId.NON_TEXTUAL_INFERENCE,
            tier=DifficultyTier.TIER_2,
            condition=EvalCondition.TWIN,
            question="By how much does A exceed B at peak?",
            image_path=str(img_twin),
            answer_type=AnswerType.NUMERIC,
            ground_truth=40.0,
            abs_tol=0.5,
            rel_tol=0.02,
            distractors=t2_distractors,
            prior_answer=80.0,
        ),
    ]


@pytest.mark.parametrize(
    "cause,expected_failure",
    [
        (DistractorCause.PRIOR_COLOR, FailureType.COLOR_PRIOR_ERROR),
        (DistractorCause.LEGEND_SWAP, FailureType.LEGEND_SWAP),
        (DistractorCause.WRONG_PANEL, FailureType.WRONG_PANEL_OR_WRONG_X),
        (DistractorCause.NEIGHBOR_X, FailureType.WRONG_PANEL_OR_WRONG_X),
        (DistractorCause.NEIGHBOR, FailureType.NEIGHBOR_CONFUSION),
        (DistractorCause.SINGLE_READING, FailureType.SINGLE_READING_SHORTCUT),
        (DistractorCause.OFF_BY_ONE_HOP, FailureType.HOP_OR_NEGATION_ERROR),
        (DistractorCause.IGNORED_NEGATION, FailureType.HOP_OR_NEGATION_ERROR),
        (DistractorCause.DEAD_END, FailureType.HOP_OR_NEGATION_ERROR),
    ],
)
def test_automatic_failure_taxonomy_mapping(tmp_path: Path, cause, expected_failure):
    img = tmp_path / "c.png"
    img.write_bytes(b"png")
    case = EvalCase(
        task_id="tax_1",
        seed=1,
        axis=AxisId.DENSE_OVERLAP_GRID,
        tier=DifficultyTier.TIER_1,
        condition=EvalCondition.REAL,
        question="Value?",
        image_path=str(img),
        answer_type=AnswerType.NUMERIC,
        ground_truth=100.0,
        abs_tol=0.5,
        rel_tol=0.02,
        distractors=[Distractor(value=72.0, cause=cause)],
    )
    # Within 2% of distractor (72.0) should match distractor automatically
    pred = parse_and_normalize('{"answer": "72.5"}', AnswerType.NUMERIC)
    ok, ftype, matched_cause = grade_prediction(case, pred)
    assert ok is False
    assert ftype == expected_failure
    assert matched_cause == cause


def test_hybrid_tolerance_near_zero_and_relative(tmp_path: Path):
    img = tmp_path / "z.png"
    img.write_bytes(b"png")
    case = EvalCase(
        task_id="tol_1",
        seed=1,
        axis=AxisId.NON_TEXTUAL_INFERENCE,
        tier=DifficultyTier.TIER_1,
        condition=EvalCondition.REAL,
        question="Delta?",
        image_path=str(img),
        answer_type=AnswerType.NUMERIC,
        ground_truth=0.0,
        abs_tol=0.25,
        rel_tol=0.02,
    )
    ok_pred = parse_and_normalize('{"answer": 0.2}', AnswerType.NUMERIC)
    bad_pred = parse_and_normalize('{"answer": 0.3}', AnswerType.NUMERIC)
    assert grade_prediction(case, ok_pred)[0] is True
    assert grade_prediction(case, bad_pred) == (False, FailureType.UNCLASSIFIED, None)


def test_keyless_mock_pipeline_metrics(tmp_path: Path):
    cases = _make_sample_cases(tmp_path)
    log_path = tmp_path / "mock_eval.jsonl"
    evaluator = Evaluator(cache_dir=tmp_path / "cache")

    records, summaries = asyncio.run(
        evaluator.run_evaluation(cases=cases, models=KEYLESS_MOCK_MODELS, log_path=log_path)
    )

    assert log_path.exists()
    assert len(records) == len(cases) * len(KEYLESS_MOCK_MODELS)

    by_model = {s.model_id: s for s in summaries}
    oracle = by_model["mock/perfect-oracle"]
    assert oracle.accuracy_real == 1.0
    assert oracle.accuracy_twin == 1.0
    assert oracle.accuracy_blank == 0.0
    assert oracle.accuracy_mismatched == 0.0
    assert oracle.visual_reliance_delta_blank == 1.0
    assert oracle.visual_reliance_delta_mismatched == 1.0
    assert oracle.counterfactual_consistency == 1.0
    assert oracle.counterfactual_consistency_chance_corrected == 1.0

    prior = by_model["mock/prior-only"]
    assert prior.accuracy_real == 0.0
    # Prior-only fails on counter-prior task1 REAL (answers "Deficit") -> color_prior_error
    assert prior.failure_taxonomy_counts.get("color_prior_error", 0) >= 1
    assert prior.counterfactual_consistency == 0.0
    assert prior.twin_only_accuracy == 0.5  # guessed "Deficit" which matches TWIN ground truth!


def test_caching_and_resumable_jsonl_and_backoff(tmp_path: Path):
    cases = _make_sample_cases(tmp_path)[:2]  # REAL + BLANK for ax1_t1_001
    log_path = tmp_path / "live_eval.jsonl"
    cache_dir = tmp_path / "cache"

    live_spec = ModelSpec(
        model_id="openai/gpt-4o",
        provider="openai",
        role="Evaluated VLM 1",
        is_mock=False,
        concurrency_limit=2,
    )

    call_counts = {"calls": 0}

    async def flaky_completion(model_spec: ModelSpec, messages: list[dict]):
        call_counts["calls"] += 1
        # Simulate transient 429 rate limit on the very first attempt
        if call_counts["calls"] == 1:
            raise RuntimeError("RateLimitError: 429 Too Many Requests")
        return {
            "raw_reply": json.dumps({"answer": "Growth", "unit": None, "confidence": 0.9}),
            "model_version": "gpt-4o-2026-test",
            "usage": {"total_tokens": 120},
        }

    sleeps: list[float] = []

    async def fake_sleep(delay: float):
        sleeps.append(delay)

    evaluator = Evaluator(
        cache_dir=cache_dir,
        retry_config=RetryConfig(max_attempts=3, base_delay_sec=0.1, jitter_ratio=0.0),
        completion_fn=flaky_completion,
        sleep_fn=fake_sleep,
    )

    # First run: 2 cases -> 1 transient error + 2 successful completions = 3 calls
    recs1, _ = asyncio.run(
        evaluator.run_evaluation(cases=cases, models=[live_spec], log_path=log_path)
    )
    assert len(recs1) == 2
    assert call_counts["calls"] == 3
    assert sleeps == [0.1]
    assert all(r.cached is False for r in recs1)
    assert recs1[0].model_version == "gpt-4o-2026-test"

    # Second run WITH resume=True should skip both already-logged records (0 calls)
    recs2, _ = asyncio.run(
        evaluator.run_evaluation(cases=cases, models=[live_spec], log_path=log_path, resume=True)
    )
    assert len(recs2) == 2
    assert call_counts["calls"] == 3

    # Third run WITH resume=False (fresh log) should hit content-hash cache (0 API calls)
    fresh_log = tmp_path / "live_eval_2.jsonl"
    recs3, _ = asyncio.run(
        evaluator.run_evaluation(cases=cases, models=[live_spec], log_path=fresh_log, resume=False)
    )
    assert len(recs3) == 2
    assert call_counts["calls"] == 3
    assert all(r.cached is True for r in recs3)


def test_resumable_log_retries_prior_error_records(tmp_path: Path):
    cases = _make_sample_cases(tmp_path)[:1]
    log_path = tmp_path / "resume_err.jsonl"
    live_spec = ModelSpec(
        model_id="anthropic/claude-3-7-sonnet-latest",
        provider="anthropic",
        is_mock=False,
    )

    # First run permanently fails all retries -> logs error record
    async def always_fail(model_spec, messages):
        raise ValueError("Invalid API key")

    ev_fail = Evaluator(
        cache_dir=tmp_path / "c1",
        retry_config=RetryConfig(max_attempts=2, base_delay_sec=0.01),
        completion_fn=always_fail,
    )
    recs_fail, summaries_fail = asyncio.run(
        ev_fail.run_evaluation(cases=cases, models=[live_spec], log_path=log_path)
    )
    assert recs_fail[0].error is not None
    assert summaries_fail[0].api_error_count == 1

    # Resume with working completion -> error record is NOT skipped, gets re-evaluated cleanly
    async def succeed(model_spec, messages):
        return {
            "raw_reply": '{"answer": "Growth", "unit": null, "confidence": 0.95}',
            "model_version": "claude-3-7-sonnet-test",
            "usage": {},
        }

    ev_ok = Evaluator(cache_dir=tmp_path / "c2", completion_fn=succeed)
    recs_ok, summaries_ok = asyncio.run(
        ev_ok.run_evaluation(cases=cases, models=[live_spec], log_path=log_path, resume=True)
    )
    assert len(recs_ok) == 1
    assert recs_ok[0].error is None
    assert recs_ok[0].is_correct is True
    assert summaries_ok[0].api_error_count == 0
