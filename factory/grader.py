"""Hybrid tolerance grader, automatic failure taxonomy classifier, and metrics aggregator."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from factory.eval_schemas import (
    CAUSE_TO_FAILURE_TYPE,
    AnswerType,
    Distractor,
    DistractorCause,
    EvalCase,
    EvalCondition,
    EvalRecord,
    FailureType,
    NormalizedPrediction,
    RunSummary,
)
from factory.normalizer import canonicalize_discrete, normalize_discrete_answer, normalize_numeric_answer


def numeric_matches(
    pred: float,
    target: float,
    abs_tol: float = 0.0,
    rel_tol: float = 0.02,
) -> bool:
    """Section 5 hybrid tolerance: |pred - truth| <= max(abs_tol, rel_tol * |truth|)."""
    tol = max(abs_tol, rel_tol * abs(target))
    return abs(pred - target) <= tol


def _value_matches_target(
    norm_answer: float | str,
    target: float | int | str,
    case: EvalCase,
) -> bool:
    """Check whether a normalized prediction matches a target (ground truth or distractor)."""
    if case.answer_type == AnswerType.NUMERIC:
        if not isinstance(norm_answer, (int, float)):
            return False
        target_val, _ = normalize_numeric_answer(
            target, reported_unit=case.unit, expected_unit=case.unit
        )
        if target_val is None:
            return False
        return numeric_matches(
            float(norm_answer),
            float(target_val),
            abs_tol=case.abs_tol,
            rel_tol=case.rel_tol,
        )

    norm_target = normalize_discrete_answer(target, choices=case.choices)
    if norm_target is None:
        norm_target = canonicalize_discrete(target)
    return canonicalize_discrete(norm_answer) == norm_target


def match_distractor(
    norm_answer: float | str,
    case: EvalCase,
) -> Distractor | None:
    """Match an incorrect prediction against precomputed cause-tagged distractors."""
    for distractor in case.distractors:
        if _value_matches_target(norm_answer, distractor.value, case):
            return distractor
    return None


def grade_prediction(
    case: EvalCase,
    prediction: NormalizedPrediction,
) -> tuple[bool, FailureType | None, DistractorCause | None]:
    """Grade a normalized prediction and classify any failure automatically.

    Returns (is_correct, failure_type, matched_distractor_cause).
    """
    # Section 6: refusals are graded incorrect under a single documented rule.
    if prediction.is_refusal:
        return False, FailureType.REFUSAL, None

    if not prediction.parse_ok or prediction.normalized_answer is None:
        return False, FailureType.FORMAT_OR_PARSE_FAILURE, None

    if _value_matches_target(prediction.normalized_answer, case.ground_truth, case):
        return True, None, None

    matched = match_distractor(prediction.normalized_answer, case)
    if matched is not None:
        return False, CAUSE_TO_FAILURE_TYPE[matched.cause], matched.cause

    return False, FailureType.UNCLASSIFIED, None


def _accuracy(records: list[EvalRecord]) -> float | None:
    if not records:
        return None
    return sum(1 for r in records if r.is_correct) / len(records)


def summarize_model_records(
    model_id: str,
    records: list[EvalRecord],
    cases_by_key: dict[tuple[str, EvalCondition], EvalCase] | None = None,
) -> RunSummary:
    """Compute Section 6 & 7 evaluation metrics for one model."""
    model_records = [r for r in records if r.model_id == model_id]
    if not model_records:
        return RunSummary(model_id=model_id, total_records=0)

    by_cond: dict[EvalCondition, list[EvalRecord]] = defaultdict(list)
    for rec in model_records:
        by_cond[rec.condition].append(rec)

    acc_real = _accuracy(by_cond[EvalCondition.REAL])
    acc_blank = _accuracy(by_cond[EvalCondition.BLANK])
    acc_mismatched = _accuracy(by_cond[EvalCondition.MISMATCHED])
    acc_twin = _accuracy(by_cond[EvalCondition.TWIN])

    delta_blank = (
        (acc_real - acc_blank)
        if (acc_real is not None and acc_blank is not None)
        else None
    )
    delta_mismatched = (
        (acc_real - acc_mismatched)
        if (acc_real is not None and acc_mismatched is not None)
        else None
    )

    # Counterfactual consistency over paired (REAL, TWIN) tasks.
    real_by_task = {r.task_id: r for r in by_cond[EvalCondition.REAL]}
    twin_by_task = {r.task_id: r for r in by_cond[EvalCondition.TWIN]}
    paired_ids = sorted(set(real_by_task) & set(twin_by_task))

    cf_consistency: float | None = None
    orig_only_acc: float | None = None
    twin_only_acc: float | None = None
    cf_chance_corrected: float | None = None

    if paired_ids:
        both_ok = sum(
            1
            for tid in paired_ids
            if real_by_task[tid].is_correct and twin_by_task[tid].is_correct
        )
        orig_only_ok = sum(
            1
            for tid in paired_ids
            if real_by_task[tid].is_correct and not twin_by_task[tid].is_correct
        )
        twin_only_ok = sum(
            1
            for tid in paired_ids
            if not real_by_task[tid].is_correct and twin_by_task[tid].is_correct
        )
        n_pairs = len(paired_ids)
        cf_consistency = both_ok / n_pairs
        orig_only_acc = orig_only_ok / n_pairs
        twin_only_acc = twin_only_ok / n_pairs

        # Chance-rate correction for categorical pairs (independent chance p_pair = 1 / K^2).
        if cases_by_key:
            cat_pairs: list[tuple[str, float]] = []
            for tid in paired_ids:
                case = cases_by_key.get((tid, EvalCondition.REAL))
                if (
                    case is not None
                    and case.answer_type == AnswerType.DISCRETE
                    and case.choices
                    and len(case.choices) >= 2
                ):
                    k = len(case.choices)
                    cat_pairs.append((tid, 1.0 / (k * k)))
            if cat_pairs:
                cat_obs = sum(
                    1
                    for tid, _ in cat_pairs
                    if real_by_task[tid].is_correct and twin_by_task[tid].is_correct
                ) / len(cat_pairs)
                avg_chance = sum(ch for _, ch in cat_pairs) / len(cat_pairs)
                if avg_chance < 1.0:
                    cf_chance_corrected = (cat_obs - avg_chance) / (1.0 - avg_chance)

    # Primary accuracy breakdowns on REAL condition (fall back to all records if no REAL).
    primary = by_cond[EvalCondition.REAL] or model_records
    by_axis: dict[int, list[EvalRecord]] = defaultdict(list)
    by_tier: dict[int, list[EvalRecord]] = defaultdict(list)
    by_axis_tier: dict[tuple[int, int], list[EvalRecord]] = defaultdict(list)
    for rec in primary:
        by_axis[rec.axis.value].append(rec)
        by_tier[rec.tier.value].append(rec)
        by_axis_tier[(rec.axis.value, rec.tier.value)].append(rec)

    by_axis_acc = {
        ax: round(sum(1 for r in recs if r.is_correct) / len(recs), 4)
        for ax, recs in sorted(by_axis.items())
    }
    by_tier_acc = {
        tr: round(sum(1 for r in recs if r.is_correct) / len(recs), 4)
        for tr, recs in sorted(by_tier.items())
    }
    by_axis_tier_acc = {
        f"axis_{ax}_tier_{tr}": {
            "n": len(recs),
            "accuracy": round(sum(1 for r in recs if r.is_correct) / len(recs), 4),
        }
        for (ax, tr), recs in sorted(by_axis_tier.items())
    }

    taxonomy_counts = Counter(
        r.failure_type.value for r in model_records if r.failure_type is not None
    )

    # Parse failure rate excludes explicit refusals when parse_ok=True.
    parse_failures = sum(
        1 for r in model_records if r.failure_type == FailureType.FORMAT_OR_PARSE_FAILURE
    )
    refusals = sum(1 for r in model_records if r.is_refusal)
    api_errors = sum(1 for r in model_records if r.error is not None)

    n_total = len(model_records)
    return RunSummary(
        model_id=model_id,
        total_records=n_total,
        accuracy_real=round(acc_real, 4) if acc_real is not None else None,
        accuracy_blank=round(acc_blank, 4) if acc_blank is not None else None,
        accuracy_mismatched=round(acc_mismatched, 4) if acc_mismatched is not None else None,
        accuracy_twin=round(acc_twin, 4) if acc_twin is not None else None,
        visual_reliance_delta_blank=round(delta_blank, 4) if delta_blank is not None else None,
        visual_reliance_delta_mismatched=(
            round(delta_mismatched, 4) if delta_mismatched is not None else None
        ),
        counterfactual_consistency=(
            round(cf_consistency, 4) if cf_consistency is not None else None
        ),
        counterfactual_consistency_chance_corrected=(
            round(cf_chance_corrected, 4) if cf_chance_corrected is not None else None
        ),
        original_only_accuracy=(
            round(orig_only_acc, 4) if orig_only_acc is not None else None
        ),
        twin_only_accuracy=round(twin_only_acc, 4) if twin_only_acc is not None else None,
        parse_failure_rate=round(parse_failures / n_total, 4),
        refusal_rate=round(refusals / n_total, 4),
        failure_taxonomy_counts=dict(sorted(taxonomy_counts.items())),
        by_axis_accuracy=by_axis_acc,
        by_tier_accuracy=by_tier_acc,
        by_axis_tier_accuracy=by_axis_tier_acc,
        api_error_count=api_errors,
    )
