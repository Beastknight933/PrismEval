"""Deterministic spec-route ground truth solver for PrismEval.

Computes exact ground-truth answers, tolerances, prior-shortcut answers,
and cause-tagged distractors directly from SceneGraph + QuerySpec without
calling any LLM or inspecting rendered pixels.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any

import networkx as nx
from pydantic import BaseModel, Field

from factory.scene_graph import (
    AxisId,
    DifficultyTier,
    EvalCondition,
    PanelSpec,
    QueryOperation,
    QuerySpec,
    SceneGraph,
    SeriesSpec,
    build_networkx_graph,
    compute_scene_graph_hash,
)

try:
    from factory.eval_schemas import (
        AnswerType,
        Distractor,
        DistractorCause,
        EvalCase,
    )
    from factory.grader import numeric_matches
    from factory.normalizer import canonicalize_discrete

    HAS_EVAL_SCHEMAS = True
except ImportError:  # Compatibility adapter when eval_schemas.py is absent
    HAS_EVAL_SCHEMAS = False

    class AnswerType(str, Enum):
        """Supported ground-truth answer types."""

        NUMERIC = "numeric"
        DISCRETE = "discrete"

    class DistractorCause(str, Enum):
        """Precomputed wrong-answer causes tagged at generation time."""

        PRIOR_COLOR = "prior_color"
        LEGEND_SWAP = "legend_swap"
        WRONG_PANEL = "wrong_panel"
        NEIGHBOR_X = "neighbor_x"
        NEIGHBOR = "neighbor"
        SINGLE_READING = "single_reading"
        OFF_BY_ONE_HOP = "off_by_one_hop"
        IGNORED_NEGATION = "ignored_negation"
        DEAD_END = "dead_end"

    class Distractor(BaseModel):
        """A precomputed wrong answer tied to a specific perceptual/reasoning cause."""

        value: float | int | str
        cause: DistractorCause
        label: str = ""

    class EvalCase(BaseModel):
        """Compatibility EvalCase matching factory/eval_schemas.py contract."""

        task_id: str
        seed: int
        axis: AxisId
        tier: DifficultyTier
        condition: EvalCondition
        question: str
        image_path: str
        answer_type: AnswerType
        ground_truth: float | int | str
        unit: str | None = None
        abs_tol: float = 0.0
        rel_tol: float = 0.02
        choices: list[str] | dict[str, str] | None = None
        distractors: list[Distractor] = Field(default_factory=list)
        prior_answer: float | int | str | None = None
        mismatched_image_answer: float | int | str | None = None
        scene_graph_hash: str = ""

    def numeric_matches(
        pred: float,
        target: float,
        abs_tol: float = 0.0,
        rel_tol: float = 0.02,
    ) -> bool:
        """Hybrid tolerance check: |pred - truth| <= max(abs_tol, rel_tol * |truth|)."""
        tol = max(abs_tol, rel_tol * abs(target))
        return abs(pred - target) <= tol

    def canonicalize_discrete(value: Any) -> str:
        """Canonicalize a discrete answer string for exact-match comparison."""
        text = str(value).replace("\u2212", "-").strip()
        text = re.sub(r"\s+", " ", text)
        return text.casefold()


class GroundTruthResult(BaseModel):
    """Deterministic output produced by the spec-route ground truth solver."""

    answer_type: AnswerType
    ground_truth: float | int | str
    unit: str | None = None
    abs_tol: float = 0.0
    rel_tol: float = 0.02
    choices: list[str] | dict[str, str] | None = None
    distractors: list[Distractor] = Field(default_factory=list)
    prior_answer: float | int | str | None = None
    scene_graph_hash: str
    reasoning_trace: dict[str, Any] = Field(default_factory=dict)


class TwinContrastResult(BaseModel):
    """Verification result for a (REAL, TWIN) counterfactual SceneGraph pair."""

    is_valid: bool
    answer_changed: bool
    real_hash: str
    twin_hash: str
    real_answer: float | int | str
    twin_answer: float | int | str
    reason: str = ""

    def __bool__(self) -> bool:
        return self.is_valid


def _get_panel(scene: SceneGraph, panel_id: str | None) -> PanelSpec:
    if not scene.panels:
        raise ValueError("SceneGraph contains no panels.")
    if panel_id is None:
        return scene.panels[0]
    for panel in scene.panels:
        if panel.panel_id == panel_id:
            return panel
    raise ValueError(f"Panel '{panel_id}' not found in SceneGraph.")


def _get_series(panel: PanelSpec, series_id: str | None) -> SeriesSpec:
    if not panel.series:
        raise ValueError(f"Panel '{panel.panel_id}' contains no series.")
    if series_id is None:
        return panel.series[0]
    for s in panel.series:
        if s.series_id == series_id or s.label == series_id:
            return s
    raise ValueError(f"Series '{series_id}' not found in panel '{panel.panel_id}'.")


def _x_equal(a: float | int | str, b: float | int | str) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) <= 1e-9
    return str(a) == str(b)


def _lookup_y_at_x(series: SeriesSpec, x_query: float | int | str) -> tuple[int, float]:
    for idx, x_val in enumerate(series.x_values):
        if _x_equal(x_val, x_query):
            return idx, float(series.y_values[idx])
    raise ValueError(
        f"x_query '{x_query}' not found in series '{series.series_id}'."
    )


def _neighbor_x_values(series: SeriesSpec, idx: int) -> list[float]:
    neighbors: list[float] = []
    for n_idx in (idx - 1, idx + 1):
        if 0 <= n_idx < len(series.y_values):
            neighbors.append(float(series.y_values[n_idx]))
    return neighbors


def _compare_val(val: float, threshold: float, comparison: str) -> bool:
    if comparison == "ge":
        return val >= threshold
    if comparison == "gt":
        return val > threshold
    if comparison == "le":
        return val <= threshold
    if comparison == "lt":
        return val < threshold
    if comparison == "eq":
        return abs(val - threshold) <= 1e-9
    raise ValueError(f"Unsupported comparison '{comparison}'.")


def _first_threshold_index(
    series: SeriesSpec, threshold: float, comparison: str
) -> int | None:
    for idx, y_val in enumerate(series.y_values):
        if _compare_val(float(y_val), threshold, comparison):
            return idx
    return None


def _resolve_reference_x(panel: PanelSpec, query: QuerySpec) -> tuple[int, float | int | str]:
    """Resolve reference x coordinate in a panel using reference_agg."""
    if query.x_query is not None:
        ref_series = _get_series(panel, query.reference_series_id or query.target_series_id)
        idx, _ = _lookup_y_at_x(ref_series, query.x_query)
        return idx, ref_series.x_values[idx]

    ref_series = _get_series(panel, query.reference_series_id or query.target_series_id)
    agg = query.reference_agg.lower()
    if agg == "argmax":
        idx = max(range(len(ref_series.y_values)), key=lambda i: ref_series.y_values[i])
        return idx, ref_series.x_values[idx]
    if agg == "argmin":
        idx = min(range(len(ref_series.y_values)), key=lambda i: ref_series.y_values[i])
        return idx, ref_series.x_values[idx]
    if agg in {"first_ge", "first_threshold"}:
        if query.threshold is None:
            raise ValueError("threshold is required for first_ge reference aggregation.")
        idx_opt = _first_threshold_index(ref_series, query.threshold, query.comparison)
        if idx_opt is None:
            raise ValueError(
                f"Series '{ref_series.series_id}' never satisfies {query.comparison} {query.threshold}."
            )
        return idx_opt, ref_series.x_values[idx_opt]
    raise ValueError(f"Unsupported reference_agg '{query.reference_agg}'.")


def _eval_series_numeric(
    series: SeriesSpec,
    query: QuerySpec,
    x_override: float | int | str | None = None,
) -> tuple[float, int | None]:
    """Evaluate single-series numeric operations, returning (value, matched_x_index)."""
    op = query.operation
    x_val = x_override if x_override is not None else query.x_query

    if op in {QueryOperation.VALUE_AT_X, QueryOperation.CROSS_PANEL_LOOKUP}:
        if x_val is None:
            raise ValueError(f"Operation '{op.value}' requires x_query.")
        idx, y_val = _lookup_y_at_x(series, x_val)
        return y_val, idx
    if op == QueryOperation.SUM:
        return float(sum(series.y_values)), None
    if op == QueryOperation.AVERAGE:
        return float(sum(series.y_values) / len(series.y_values)), None
    if op == QueryOperation.MAX:
        idx = max(range(len(series.y_values)), key=lambda i: series.y_values[i])
        return float(series.y_values[idx]), idx
    if op == QueryOperation.MIN:
        idx = min(range(len(series.y_values)), key=lambda i: series.y_values[i])
        return float(series.y_values[idx]), idx
    if op == QueryOperation.COUNT:
        if query.threshold is None:
            raise ValueError("Operation 'count' requires threshold.")
        cnt = sum(
            1
            for y in series.y_values
            if _compare_val(float(y), query.threshold, query.comparison)
        )
        return float(cnt), None
    raise ValueError(f"Unsupported single-series numeric operation '{op.value}'.")


def _values_equal(
    a: float | int | str,
    b: float | int | str,
    answer_type: AnswerType,
    abs_tol: float,
    rel_tol: float,
) -> bool:
    if answer_type == AnswerType.NUMERIC:
        try:
            return numeric_matches(float(a), float(b), abs_tol=abs_tol, rel_tol=rel_tol)
        except (TypeError, ValueError):
            return False
    return canonicalize_discrete(a) == canonicalize_discrete(b)


def _finalize_distractors(
    ground_truth: float | int | str,
    answer_type: AnswerType,
    candidates: list[Distractor],
    abs_tol: float = 0.0,
    rel_tol: float = 0.02,
    preserve_distinct_causes: bool = False,
) -> list[Distractor]:
    """Remove truth-equivalent distractors and deduplicate deterministically.

    By default (`preserve_distinct_causes=False`), deduplicates solely by value.
    When `preserve_distinct_causes=True`, deduplicates by `(value, cause)` so
    semantically distinct failure causes that share a numeric/discrete value are
    each preserved cleanly.
    """
    cleaned: list[Distractor] = []
    seen_numeric: list[tuple[float, DistractorCause]] = []
    seen_discrete: set[tuple[str, DistractorCause | None]] = set()

    for cand in candidates:
        if _values_equal(cand.value, ground_truth, answer_type, abs_tol, rel_tol):
            continue
        if answer_type == AnswerType.NUMERIC:
            try:
                num_val = float(cand.value)
            except (TypeError, ValueError):
                continue
            if any(
                abs(num_val - prev) <= 1e-9
                and (not preserve_distinct_causes or prev_cause == cand.cause)
                for prev, prev_cause in seen_numeric
            ):
                continue
            seen_numeric.append((num_val, cand.cause))
            cleaned.append(
                Distractor(
                    value=round(num_val, 6) if not isinstance(cand.value, int) else cand.value,
                    cause=cand.cause,
                    label=cand.label,
                )
            )
        else:
            canon = canonicalize_discrete(cand.value)
            key: tuple[str, DistractorCause | None] = (
                (canon, cand.cause) if preserve_distinct_causes else (canon, None)
            )
            if not canon or key in seen_discrete:
                continue
            seen_discrete.add(key)
            cleaned.append(cand)

    return cleaned


def _solve_axis1_counter_prior(scene: SceneGraph) -> GroundTruthResult:
    """Axis 1: Resolve series by semantic label/ID, ignoring conventional color priors."""
    q = scene.query
    panel = _get_panel(scene, q.target_panel_id)
    unit = q.unit if q.unit is not None else panel.unit
    scene_hash = compute_scene_graph_hash(scene)

    if q.operation in {
        QueryOperation.FIRST_TO_THRESHOLD,
        QueryOperation.ARGMAX_SERIES,
        QueryOperation.ARGMIN_SERIES,
    }:
        choices = q.choices if q.choices is not None else [s.label for s in panel.series]

        if q.operation == QueryOperation.FIRST_TO_THRESHOLD:
            if q.threshold is None:
                raise ValueError("FIRST_TO_THRESHOLD requires QuerySpec.threshold.")
            best_idx: int | None = None
            winner: SeriesSpec | None = None
            for s in panel.series:
                idx = _first_threshold_index(s, q.threshold, q.comparison)
                if idx is not None and (best_idx is None or idx < best_idx):
                    best_idx = idx
                    winner = s
            if winner is None:
                raise ValueError("No series reaches the requested threshold.")
        elif q.operation == QueryOperation.ARGMAX_SERIES:
            if q.x_query is not None:
                winner = max(panel.series, key=lambda s: _lookup_y_at_x(s, q.x_query)[1])
            else:
                winner = max(panel.series, key=lambda s: max(s.y_values))
        else:
            if q.x_query is not None:
                winner = min(panel.series, key=lambda s: _lookup_y_at_x(s, q.x_query)[1])
            else:
                winner = min(panel.series, key=lambda s: min(s.y_values))

        candidates: list[Distractor] = []
        prior_ans: str | None = None
        if winner.prior_expected_label and winner.prior_expected_label != winner.label:
            prior_ans = winner.prior_expected_label
            candidates.append(
                Distractor(
                    value=winner.prior_expected_label,
                    cause=DistractorCause.PRIOR_COLOR,
                    label="Color-prior assumed series label",
                )
            )
        for s in panel.series:
            if s.series_id != winner.series_id:
                candidates.append(
                    Distractor(
                        value=s.label,
                        cause=DistractorCause.LEGEND_SWAP,
                        label=f"Swapped legend series {s.label}",
                    )
                )

        distractors = _finalize_distractors(
            winner.label, AnswerType.DISCRETE, candidates, q.abs_tol, q.rel_tol
        )
        return GroundTruthResult(
            answer_type=AnswerType.DISCRETE,
            ground_truth=winner.label,
            unit=unit,
            abs_tol=q.abs_tol,
            rel_tol=q.rel_tol,
            choices=choices,
            distractors=distractors,
            prior_answer=prior_ans,
            scene_graph_hash=scene_hash,
            reasoning_trace={"winner_series_id": winner.series_id},
        )

    # Numeric lookup/aggregation on semantically bound series
    target = _get_series(panel, q.target_series_id)
    gt_val, _ = _eval_series_numeric(target, q)

    candidates = []
    prior_val: float | None = None
    for s in panel.series:
        if s.series_id == target.series_id:
            continue
        if s.prior_expected_label and canonicalize_discrete(
            s.prior_expected_label
        ) == canonicalize_discrete(target.label):
            val, _ = _eval_series_numeric(s, q)
            prior_val = val
            candidates.append(
                Distractor(
                    value=val,
                    cause=DistractorCause.PRIOR_COLOR,
                    label=f"Prior color series ({s.color_name or s.label})",
                )
            )

    for s in panel.series:
        if s.series_id == target.series_id:
            continue
        val, _ = _eval_series_numeric(s, q)
        candidates.append(
            Distractor(
                value=val,
                cause=DistractorCause.LEGEND_SWAP,
                label=f"Legend swap ({s.label})",
            )
        )

    distractors = _finalize_distractors(
        gt_val, AnswerType.NUMERIC, candidates, q.abs_tol, q.rel_tol
    )
    return GroundTruthResult(
        answer_type=AnswerType.NUMERIC,
        ground_truth=round(gt_val, 6),
        unit=unit,
        abs_tol=q.abs_tol,
        rel_tol=q.rel_tol,
        choices=q.choices,
        distractors=distractors,
        prior_answer=round(prior_val, 6) if prior_val is not None else None,
        scene_graph_hash=scene_hash,
        reasoning_trace={"target_series_id": target.series_id, "value": gt_val},
    )


def _solve_axis2_multi_panel(scene: SceneGraph) -> GroundTruthResult:
    """Axis 2: Cross-panel lookup and comparison across multiple panels."""
    q = scene.query
    ref_panel = _get_panel(scene, q.reference_panel_id or scene.panels[0].panel_id)
    target_panel = _get_panel(scene, q.target_panel_id or scene.panels[1].panel_id)
    unit = q.unit if q.unit is not None else target_panel.unit
    scene_hash = compute_scene_graph_hash(scene)

    x_idx, x_star = _resolve_reference_x(ref_panel, q)
    target_series = _get_series(target_panel, q.target_series_id)
    t_idx, target_val = _lookup_y_at_x(target_series, x_star)

    ref_series = _get_series(ref_panel, q.reference_series_id or q.target_series_id)
    _, ref_val = _lookup_y_at_x(ref_series, x_star)

    if q.operation in {QueryOperation.CROSS_PANEL_COMPARE, QueryOperation.DIFFERENCE}:
        gt_val = target_val - ref_val
        wrong_panel_vals = [ref_val - target_val, ref_val, target_val]
    elif q.operation == QueryOperation.SUM:
        gt_val = target_val + ref_val
        wrong_panel_vals = [2.0 * ref_val, ref_val, target_val]
    else:
        gt_val = target_val
        wrong_panel_vals = [ref_val]
        # Also include target_series_id evaluated in wrong panel if present
        for s in ref_panel.series:
            if s.series_id == target_series.series_id and s.series_id != ref_series.series_id:
                try:
                    wrong_panel_vals.insert(0, _lookup_y_at_x(s, x_star)[1])
                except ValueError:
                    pass

    candidates: list[Distractor] = [
        Distractor(value=wp, cause=DistractorCause.WRONG_PANEL, label="Wrong panel reading")
        for wp in wrong_panel_vals
    ]

    for n_val in _neighbor_x_values(target_series, t_idx):
        if q.operation in {QueryOperation.CROSS_PANEL_COMPARE, QueryOperation.DIFFERENCE}:
            candidates.append(
                Distractor(
                    value=n_val - ref_val,
                    cause=DistractorCause.NEIGHBOR_X,
                    label="Adjacent x coordinate",
                )
            )
        else:
            candidates.append(
                Distractor(
                    value=n_val,
                    cause=DistractorCause.NEIGHBOR_X,
                    label="Adjacent x coordinate",
                )
            )

    distractors = _finalize_distractors(
        gt_val, AnswerType.NUMERIC, candidates, q.abs_tol, q.rel_tol
    )
    return GroundTruthResult(
        answer_type=AnswerType.NUMERIC,
        ground_truth=round(gt_val, 6),
        unit=unit,
        abs_tol=q.abs_tol,
        rel_tol=q.rel_tol,
        choices=q.choices,
        distractors=distractors,
        scene_graph_hash=scene_hash,
        reasoning_trace={
            "x_star": x_star,
            "ref_panel": ref_panel.panel_id,
            "target_panel": target_panel.panel_id,
            "ref_val": ref_val,
            "target_val": target_val,
        },
    )


def _solve_axis3_dense_grid(scene: SceneGraph) -> GroundTruthResult:
    """Axis 3: Dense overlap or grid localization."""
    q = scene.query
    panel = _get_panel(scene, q.target_panel_id)
    unit = q.unit if q.unit is not None else panel.unit
    scene_hash = compute_scene_graph_hash(scene)

    if q.operation in {QueryOperation.ARGMAX_SERIES, QueryOperation.ARGMIN_SERIES}:
        if q.x_query is None:
            raise ValueError(f"Axis 3 '{q.operation.value}' requires QuerySpec.x_query.")
        scored: list[tuple[float, SeriesSpec]] = []
        for s in panel.series:
            _, y_val = _lookup_y_at_x(s, q.x_query)
            scored.append((y_val, s))
        scored.sort(key=lambda item: item[0], reverse=(q.operation == QueryOperation.ARGMAX_SERIES))
        winner = scored[0][1]
        choices = q.choices if q.choices is not None else [s.label for s in panel.series]
        candidates = [
            Distractor(
                value=s.label,
                cause=DistractorCause.NEIGHBOR,
                label="Neighboring dense series",
            )
            for _, s in scored[1:]
        ]
        distractors = _finalize_distractors(
            winner.label, AnswerType.DISCRETE, candidates, q.abs_tol, q.rel_tol
        )
        return GroundTruthResult(
            answer_type=AnswerType.DISCRETE,
            ground_truth=winner.label,
            unit=unit,
            abs_tol=q.abs_tol,
            rel_tol=q.rel_tol,
            choices=choices,
            distractors=distractors,
            scene_graph_hash=scene_hash,
            reasoning_trace={"x_query": q.x_query, "winner": winner.series_id},
        )

    target = _get_series(panel, q.target_series_id)
    gt_val, x_idx = _eval_series_numeric(target, q)

    candidates: list[Distractor] = []
    if q.x_query is not None:
        # Sort competing series by closeness to gt_val so closest overlapping neighbor wins priority
        neighbor_series: list[tuple[float, float, SeriesSpec]] = []
        for s in panel.series:
            if s.series_id == target.series_id:
                continue
            try:
                _, y_other = _lookup_y_at_x(s, q.x_query)
                neighbor_series.append((abs(y_other - gt_val), y_other, s))
            except ValueError:
                continue
        neighbor_series.sort(key=lambda item: item[0])
        for _, y_other, s in neighbor_series:
            candidates.append(
                Distractor(
                    value=y_other,
                    cause=DistractorCause.NEIGHBOR,
                    label=f"Overlapping neighbor series {s.label}",
                )
            )
        if x_idx is not None:
            for n_val in _neighbor_x_values(target, x_idx):
                candidates.append(
                    Distractor(
                        value=n_val,
                        cause=DistractorCause.NEIGHBOR_X,
                        label="Adjacent x coordinate",
                    )
                )
    else:
        for s in panel.series:
            if s.series_id == target.series_id:
                continue
            val, _ = _eval_series_numeric(s, q)
            candidates.append(
                Distractor(
                    value=val,
                    cause=DistractorCause.NEIGHBOR,
                    label=f"Neighbor series {s.label}",
                )
            )

    distractors = _finalize_distractors(
        gt_val, AnswerType.NUMERIC, candidates, q.abs_tol, q.rel_tol
    )
    return GroundTruthResult(
        answer_type=AnswerType.NUMERIC,
        ground_truth=round(gt_val, 6),
        unit=unit,
        abs_tol=q.abs_tol,
        rel_tol=q.rel_tol,
        choices=q.choices,
        distractors=distractors,
        scene_graph_hash=scene_hash,
        reasoning_trace={"target_series_id": target.series_id, "value": gt_val},
    )


def _solve_axis4_non_textual(scene: SceneGraph) -> GroundTruthResult:
    """Axis 4: Non-textual multi-step inference (no direct value labels)."""
    q = scene.query
    panel = _get_panel(scene, q.target_panel_id)
    unit = q.unit if q.unit is not None else panel.unit
    scene_hash = compute_scene_graph_hash(scene)

    op = q.operation
    primary = _get_series(panel, q.target_series_id)
    secondary = (
        _get_series(panel, q.secondary_series_id)
        if q.secondary_series_id is not None
        else (panel.series[1] if len(panel.series) > 1 else None)
    )

    single_readings: list[float] = []
    neighbor_vals: list[float] = []

    if op == QueryOperation.DIFFERENCE:
        if secondary is None:
            raise ValueError("Axis 4 DIFFERENCE requires two series or secondary_series_id.")
        if q.x_query is not None:
            idx_a, val_a = _lookup_y_at_x(primary, q.x_query)
            _, val_b = _lookup_y_at_x(secondary, q.x_query)
            gt_val = val_a - val_b
            single_readings.extend([val_a, val_b])
            neighbor_vals.extend(_neighbor_x_values(primary, idx_a))
        else:
            max_a = float(max(primary.y_values))
            max_b = float(max(secondary.y_values))
            gt_val = max_a - max_b
            single_readings.extend([max_a, max_b])
    elif op == QueryOperation.PEAK_DIFFERENCE:
        peak_idx = max(range(len(primary.y_values)), key=lambda i: primary.y_values[i])
        peak_a = float(primary.y_values[peak_idx])
        if secondary is not None:
            x_peak = primary.x_values[peak_idx]
            _, val_b_at_peak = _lookup_y_at_x(secondary, x_peak)
            gt_val = peak_a - val_b_at_peak
            single_readings.extend([peak_a, val_b_at_peak])
        else:
            min_a = float(min(primary.y_values))
            gt_val = peak_a - min_a
            single_readings.extend([peak_a, min_a])
    elif op in {QueryOperation.SUM, QueryOperation.AVERAGE}:
        if q.x_query is not None:
            selected = (
                [primary, secondary]
                if q.secondary_series_id is not None and secondary is not None
                else ([primary] if q.target_series_id is not None else panel.series)
            )
            vals = [_lookup_y_at_x(s, q.x_query)[1] for s in selected if s is not None]
            gt_val = sum(vals) if op == QueryOperation.SUM else (sum(vals) / len(vals))
            single_readings.extend(vals)
        else:
            vals = [float(y) for y in primary.y_values]
            gt_val = sum(vals) if op == QueryOperation.SUM else (sum(vals) / len(vals))
            single_readings.extend([max(vals), min(vals)])
    elif op in {QueryOperation.COUNT, QueryOperation.MAX, QueryOperation.MIN, QueryOperation.VALUE_AT_X}:
        gt_val, x_idx = _eval_series_numeric(primary, q)
        if secondary is not None:
            sec_val, _ = _eval_series_numeric(secondary, q)
            single_readings.append(sec_val)
        if x_idx is not None:
            neighbor_vals.extend(_neighbor_x_values(primary, x_idx))
        elif op == QueryOperation.COUNT:
            neighbor_vals.extend([max(0.0, gt_val - 1.0), gt_val + 1.0])
    else:
        raise ValueError(f"Unsupported Axis 4 operation '{op.value}'.")

    candidates: list[Distractor] = [
        Distractor(value=sr, cause=DistractorCause.SINGLE_READING, label="Single reading shortcut")
        for sr in single_readings
    ]
    for nv in neighbor_vals:
        candidates.append(
            Distractor(value=nv, cause=DistractorCause.NEIGHBOR, label="Neighboring reading")
        )

    distractors = _finalize_distractors(
        gt_val, AnswerType.NUMERIC, candidates, q.abs_tol, q.rel_tol
    )
    return GroundTruthResult(
        answer_type=AnswerType.NUMERIC,
        ground_truth=round(gt_val, 6),
        unit=unit,
        abs_tol=q.abs_tol,
        rel_tol=q.rel_tol,
        choices=q.choices,
        distractors=distractors,
        scene_graph_hash=scene_hash,
        reasoning_trace={"operation": op.value, "single_readings": single_readings},
    )


def _nodes_at_exact_hops(g: nx.DiGraph, start: str, hops: int) -> list[str]:
    if start not in g:
        return []
    frontier: set[str] = {start}
    for _ in range(hops):
        nxt: set[str] = set()
        for u in frontier:
            nxt.update(g.successors(u))
        frontier = nxt
    return sorted(frontier)


def _sink_nodes_reachable(g: nx.DiGraph, start: str) -> list[str]:
    if start not in g:
        return []
    reachable = nx.descendants(g, start)
    return sorted(n for n in reachable if g.out_degree(n) == 0)


def _follow_conditional_path(
    g: nx.DiGraph,
    start: str,
    max_hops: int | None,
    rule: str,
    preferred_label: str | None = None,
) -> tuple[str, list[str]]:
    """Deterministically step along active edges using weight/label rule."""
    if start not in g:
        raise ValueError(f"Start node '{start}' not in active graph.")
    curr = start
    path = [curr]
    visited = {curr}
    limit = max_hops if max_hops is not None else len(g.nodes)
    for _ in range(limit):
        out_edges = list(g.out_edges(curr, data=True))
        if not out_edges:
            break
        if preferred_label is not None:
            labeled = [e for e in out_edges if e[2].get("label") == preferred_label]
            if labeled:
                out_edges = labeled
        unvisited = [e for e in out_edges if e[1] not in visited]
        pool = unvisited if unvisited else out_edges
        if rule == "max_weight":
            chosen = max(pool, key=lambda e: (float(e[2].get("weight", 1.0)), e[1]))
        else:
            chosen = min(pool, key=lambda e: (float(e[2].get("weight", 1.0)), e[1]))
        curr = chosen[1]
        path.append(curr)
        visited.add(curr)
        if g.nodes[curr].get("is_terminal") and max_hops is None:
            break
    return curr, path


def _solve_axis5_directed_graph(scene: SceneGraph) -> GroundTruthResult:
    """Axis 5: Directed graph traversal respecting active/forbidden/negated edges."""
    assert scene.graph is not None
    q = scene.query
    if q.start_node_id is None:
        raise ValueError("Axis 5 requires QuerySpec.start_node_id.")

    scene_hash = compute_scene_graph_hash(scene)
    g_valid = build_networkx_graph(
        scene.graph,
        include_inactive=False,
        include_forbidden=False,
        apply_negation=q.apply_negation,
    )
    g_no_neg = build_networkx_graph(
        scene.graph,
        include_inactive=False,
        include_forbidden=True,
        apply_negation=False,
    )

    op = q.operation
    start = q.start_node_id
    target = q.target_node_id
    candidates: list[Distractor] = []

    if op == QueryOperation.REACHABLE_AFTER_K_HOPS:
        if q.exact_hops is None:
            raise ValueError("REACHABLE_AFTER_K_HOPS requires QuerySpec.exact_hops.")
        reached = _nodes_at_exact_hops(g_valid, start, q.exact_hops)
        if not reached:
            raise ValueError(
                f"No nodes reachable from '{start}' in exactly {q.exact_hops} hops."
            )
        gt_str = reached[0] if len(reached) == 1 else ", ".join(reached)

        # Off-by-one-hop distractors
        for alt_k in (q.exact_hops - 1, q.exact_hops + 1):
            if alt_k >= 0:
                alt_nodes = _nodes_at_exact_hops(g_valid, start, alt_k)
                for nid in alt_nodes:
                    candidates.append(
                        Distractor(
                            value=nid,
                            cause=DistractorCause.OFF_BY_ONE_HOP,
                            label=f"Reached in {alt_k} hops",
                        )
                    )
        # Ignored negation / forbidden edges distractor
        neg_nodes = _nodes_at_exact_hops(g_no_neg, start, q.exact_hops)
        for nid in neg_nodes:
            candidates.append(
                Distractor(
                    value=nid,
                    cause=DistractorCause.IGNORED_NEGATION,
                    label="Traversed forbidden/negated edge",
                )
            )
        # Dead-end distractor
        for sink in _sink_nodes_reachable(g_valid, start):
            candidates.append(
                Distractor(
                    value=sink,
                    cause=DistractorCause.DEAD_END,
                    label="Dead-end sink node",
                )
            )

        choices = q.choices if q.choices is not None else [n.node_id for n in scene.graph.nodes]
        distractors = _finalize_distractors(
            gt_str,
            AnswerType.DISCRETE,
            candidates,
            q.abs_tol,
            q.rel_tol,
            preserve_distinct_causes=True,
        )
        return GroundTruthResult(
            answer_type=AnswerType.DISCRETE,
            ground_truth=gt_str,
            unit=q.unit,
            abs_tol=q.abs_tol,
            rel_tol=q.rel_tol,
            choices=choices,
            distractors=distractors,
            scene_graph_hash=scene_hash,
            reasoning_trace={"reached": reached, "hops": q.exact_hops},
        )

    if op == QueryOperation.CONDITIONAL_PATH_TARGET:
        rule = str(q.conditions.get("rule", "min_weight"))
        pref_label = q.conditions.get("edge_label")
        end_node, path = _follow_conditional_path(
            g_valid, start, q.exact_hops, rule=rule, preferred_label=pref_label
        )
        if len(path) >= 2:
            candidates.append(
                Distractor(
                    value=path[-2],
                    cause=DistractorCause.OFF_BY_ONE_HOP,
                    label="Stopped one hop early",
                )
            )
        for nxt in sorted(g_valid.successors(end_node)) if end_node in g_valid else []:
            candidates.append(
                Distractor(
                    value=nxt,
                    cause=DistractorCause.OFF_BY_ONE_HOP,
                    label="Went one hop further",
                )
            )
        if start in g_no_neg:
            neg_end, _ = _follow_conditional_path(
                g_no_neg, start, q.exact_hops, rule=rule, preferred_label=pref_label
            )
            candidates.append(
                Distractor(
                    value=neg_end,
                    cause=DistractorCause.IGNORED_NEGATION,
                    label="Ignored negation/forbidden edge",
                )
            )
        for sink in _sink_nodes_reachable(g_valid, start):
            candidates.append(
                Distractor(
                    value=sink,
                    cause=DistractorCause.DEAD_END,
                    label="Dead-end sink node",
                )
            )
        choices = q.choices if q.choices is not None else [n.node_id for n in scene.graph.nodes]
        distractors = _finalize_distractors(
            end_node,
            AnswerType.DISCRETE,
            candidates,
            q.abs_tol,
            q.rel_tol,
            preserve_distinct_causes=True,
        )
        return GroundTruthResult(
            answer_type=AnswerType.DISCRETE,
            ground_truth=end_node,
            unit=q.unit,
            abs_tol=q.abs_tol,
            rel_tol=q.rel_tol,
            choices=choices,
            distractors=distractors,
            scene_graph_hash=scene_hash,
            reasoning_trace={"path": path},
        )

    if op == QueryOperation.CAN_REACH:
        if target is None:
            raise ValueError("CAN_REACH requires QuerySpec.target_node_id.")
        reachable = start in g_valid and target in g_valid and nx.has_path(g_valid, start, target)
        gt_ans = "yes" if reachable else "no"
        neg_reachable = (
            start in g_no_neg and target in g_no_neg and nx.has_path(g_no_neg, start, target)
        )
        candidates.append(
            Distractor(
                value="yes" if neg_reachable else "no",
                cause=DistractorCause.IGNORED_NEGATION,
                label="Reachability ignoring forbidden/negated edges",
            )
        )
        choices = q.choices if q.choices is not None else ["yes", "no"]
        distractors = _finalize_distractors(
            gt_ans,
            AnswerType.DISCRETE,
            candidates,
            q.abs_tol,
            q.rel_tol,
            preserve_distinct_causes=True,
        )
        return GroundTruthResult(
            answer_type=AnswerType.DISCRETE,
            ground_truth=gt_ans,
            unit=q.unit,
            abs_tol=q.abs_tol,
            rel_tol=q.rel_tol,
            choices=choices,
            distractors=distractors,
            scene_graph_hash=scene_hash,
            reasoning_trace={"reachable": reachable, "neg_reachable": neg_reachable},
        )

    if op in {QueryOperation.SHORTEST_PATH_HOPS, QueryOperation.SHORTEST_PATH_WEIGHT}:
        if target is None:
            raise ValueError(f"{op.value} requires QuerySpec.target_node_id.")
        if start not in g_valid or target not in g_valid or not nx.has_path(g_valid, start, target):
            raise ValueError(f"No valid directed path from '{start}' to '{target}'.")

        if op == QueryOperation.SHORTEST_PATH_HOPS:
            gt_num = float(nx.shortest_path_length(g_valid, start, target))
            if gt_num >= 1.0:
                candidates.append(
                    Distractor(
                        value=int(gt_num - 1),
                        cause=DistractorCause.OFF_BY_ONE_HOP,
                        label="Off by -1 hop",
                    )
                )
            candidates.append(
                Distractor(
                    value=int(gt_num + 1),
                    cause=DistractorCause.OFF_BY_ONE_HOP,
                    label="Off by +1 hop",
                )
            )
            if start in g_no_neg and target in g_no_neg and nx.has_path(g_no_neg, start, target):
                neg_len = float(nx.shortest_path_length(g_no_neg, start, target))
                candidates.append(
                    Distractor(
                        value=int(neg_len),
                        cause=DistractorCause.IGNORED_NEGATION,
                        label="Shortest path ignoring negation",
                    )
                )
            for sink in _sink_nodes_reachable(g_valid, start):
                candidates.append(
                    Distractor(
                        value=int(nx.shortest_path_length(g_valid, start, sink)),
                        cause=DistractorCause.DEAD_END,
                        label=f"Path to dead end {sink}",
                    )
                )
            gt_out: int | float = int(gt_num)
        else:
            gt_num = float(nx.dijkstra_path_length(g_valid, start, target, weight="weight"))
            if start in g_no_neg and target in g_no_neg and nx.has_path(g_no_neg, start, target):
                neg_w = float(nx.dijkstra_path_length(g_no_neg, start, target, weight="weight"))
                candidates.append(
                    Distractor(
                        value=neg_w,
                        cause=DistractorCause.IGNORED_NEGATION,
                        label="Weighted path ignoring negation",
                    )
                )
            # Alternative simple path or dead-end path weight
            for sink in _sink_nodes_reachable(g_valid, start):
                candidates.append(
                    Distractor(
                        value=float(nx.dijkstra_path_length(g_valid, start, sink, weight="weight")),
                        cause=DistractorCause.DEAD_END,
                        label=f"Dead-end weight to {sink}",
                    )
                )
            gt_out = round(gt_num, 6)

        distractors = _finalize_distractors(
            gt_out,
            AnswerType.NUMERIC,
            candidates,
            q.abs_tol,
            q.rel_tol,
            preserve_distinct_causes=True,
        )
        return GroundTruthResult(
            answer_type=AnswerType.NUMERIC,
            ground_truth=gt_out,
            unit=q.unit,
            abs_tol=q.abs_tol,
            rel_tol=q.rel_tol,
            choices=q.choices,
            distractors=distractors,
            scene_graph_hash=scene_hash,
            reasoning_trace={"start": start, "target": target, "value": gt_out},
        )

    raise ValueError(f"Unsupported Axis 5 operation '{op.value}'.")


def solve_scene_ground_truth(scene: SceneGraph) -> GroundTruthResult:
    """Solve deterministic ground truth and cause-tagged distractors from SceneGraph."""
    if scene.axis == AxisId.COUNTER_PRIOR_LEGEND:
        return _solve_axis1_counter_prior(scene)
    if scene.axis == AxisId.MULTI_PANEL_CROSS_REF:
        return _solve_axis2_multi_panel(scene)
    if scene.axis == AxisId.DENSE_OVERLAP_GRID:
        return _solve_axis3_dense_grid(scene)
    if scene.axis == AxisId.NON_TEXTUAL_INFERENCE:
        return _solve_axis4_non_textual(scene)
    if scene.axis == AxisId.DIRECTED_GRAPH_TRACING:
        return _solve_axis5_directed_graph(scene)
    raise ValueError(f"Unsupported axis '{scene.axis}'.")


def build_eval_case_from_scene(
    scene: SceneGraph,
    question: str,
    image_path: str,
    mismatched_image_answer: float | int | str | None = None,
    gt_result: GroundTruthResult | None = None,
) -> EvalCase:
    """Build an EvalCase from a SceneGraph and its deterministic GroundTruthResult."""
    gt = gt_result if gt_result is not None else solve_scene_ground_truth(scene)
    return EvalCase(
        task_id=scene.task_id,
        seed=scene.seed,
        axis=scene.axis,
        tier=scene.tier,
        condition=scene.condition,
        question=question,
        image_path=image_path,
        answer_type=gt.answer_type,
        ground_truth=gt.ground_truth,
        unit=gt.unit,
        abs_tol=gt.abs_tol,
        rel_tol=gt.rel_tol,
        choices=gt.choices,
        distractors=gt.distractors,
        prior_answer=gt.prior_answer,
        mismatched_image_answer=mismatched_image_answer,
        scene_graph_hash=gt.scene_graph_hash,
    )


def verify_twin_contrast(
    real_scene: SceneGraph,
    twin_scene: SceneGraph,
    require_answer_change: bool = True,
    raise_on_error: bool = False,
) -> TwinContrastResult:
    """Verify counterfactual twin linkage, hash integrity, and answer contrast."""
    real_hash = compute_scene_graph_hash(real_scene)
    twin_hash = compute_scene_graph_hash(twin_scene)
    real_gt = solve_scene_ground_truth(real_scene)
    twin_gt = solve_scene_ground_truth(twin_scene)

    answer_changed = not _values_equal(
        real_gt.ground_truth,
        twin_gt.ground_truth,
        real_gt.answer_type,
        real_gt.abs_tol,
        real_gt.rel_tol,
    )

    reason = ""
    is_valid = True
    if twin_scene.condition != EvalCondition.TWIN:
        is_valid = False
        reason = f"Expected twin condition 'twin', got '{twin_scene.condition.value}'."
    elif twin_scene.twin_of_hash != real_hash:
        is_valid = False
        reason = (
            f"Twin hash mismatch: twin_of_hash='{twin_scene.twin_of_hash}' "
            f"does not match real_hash='{real_hash}'."
        )
    elif real_scene.axis != twin_scene.axis:
        is_valid = False
        reason = f"Axis mismatch between real ({real_scene.axis}) and twin ({twin_scene.axis})."
    elif real_hash == twin_hash:
        is_valid = False
        reason = "Twin scene content hash is identical to real scene."
    elif require_answer_change and not answer_changed:
        is_valid = False
        reason = (
            f"Counterfactual answer did not change (both equal '{real_gt.ground_truth}')."
        )

    result = TwinContrastResult(
        is_valid=is_valid,
        answer_changed=answer_changed,
        real_hash=real_hash,
        twin_hash=twin_hash,
        real_answer=real_gt.ground_truth,
        twin_answer=twin_gt.ground_truth,
        reason=reason,
    )
    if raise_on_error and not is_valid:
        raise ValueError(reason)
    return result
