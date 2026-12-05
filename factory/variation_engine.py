"""Task 2: Deterministic Task Variation Engine for PrismEval.

Generates parameterized base task specifications across the five visual-reasoning
axes (`AxisId` 1..5) and three difficulty tiers (`DifficultyTier` 1..3), defaulting
to 12 base cases per (Axis, Tier) cell (180 base tasks total).

Strict isolation boundaries:
- Uses only existing frozen enums from `factory.eval_schemas`.
- Independent of rendering (Task 3), pixel oracle (Task 4), and counterfactual
  mutation / anti-shortcut expansion (Task 5).
- Delegates SceneGraph construction and ground-truth solving through the narrow
  `Task1Port` adapter (`PROVISIONAL — TASK 1 INTEGRATION REQUIRED` by default).
- Never reports generated cases as benchmark-valid until Task 1 verifies ground truth.
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field, field_validator

from factory.eval_schemas import (
    AnswerType,
    AxisId,
    DifficultyTier,
    DistractorCause,
    EvalCase,
    EvalCondition,
)
from factory.task1_adapter import (
    PROVISIONAL_BANNER,
    VERIFIED_BANNER,
    GroundTruthResolution,
    Task1Port,
    get_default_task1_adapter,
    require_verified_resolution,
)

DEFAULT_BASE_SEED = 20261204
DEFAULT_CASES_PER_CELL = 12

ALL_AXES: tuple[AxisId, ...] = (
    AxisId.COUNTER_PRIOR_LEGEND,
    AxisId.MULTI_PANEL_CROSS_REF,
    AxisId.DENSE_OVERLAP_GRID,
    AxisId.NON_TEXTUAL_INFERENCE,
    AxisId.DIRECTED_GRAPH_TRACING,
)

ALL_TIERS: tuple[DifficultyTier, ...] = (
    DifficultyTier.TIER_1,
    DifficultyTier.TIER_2,
    DifficultyTier.TIER_3,
)

# Colorblind-aware high-contrast palette for deterministic structured specs.
_NEUTRAL_PALETTE: tuple[str, ...] = (
    "#1F77B4",  # blue
    "#FF7F0E",  # orange
    "#9467BD",  # purple
    "#8C564B",  # brown
    "#17BECF",  # cyan
    "#BCBD22",  # olive
)

# Semantic color pairs deliberately inverted for Axis 1 (COUNTER_PRIOR_LEGEND).
_COUNTER_PRIOR_PAIRS: tuple[tuple[str, str, str, str], ...] = (
    # (positive_label, negative_label, positive_counter_hex, negative_counter_hex)
    ("Growth", "Deficit", "#D62728", "#2CA02C"),
    ("Surplus", "Loss", "#D62728", "#2CA02C"),
    ("Gain", "Risk", "#E6550D", "#31A354"),
    ("Profit", "Debt", "#CB181D", "#238B45"),
)


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _derive_case_seed(base_seed: int, axis: AxisId, tier: DifficultyTier, index: int) -> int:
    """Derive a deterministic 63-bit integer seed for one (axis, tier, index) cell."""
    material = f"{base_seed}:{axis.value}:{tier.value}:{index}".encode("utf-8")
    digest = hashlib.sha256(material).hexdigest()
    return int(digest[:15], 16)


def _make_task_id(axis: AxisId, tier: DifficultyTier, index: int) -> str:
    return f"ax{axis.value}_t{tier.value}_{index:03d}"


class VariationEngineConfig(BaseModel):
    """Validated configuration for Task 2 base-case suite generation."""

    base_seed: int = DEFAULT_BASE_SEED
    cases_per_cell: int = Field(default=DEFAULT_CASES_PER_CELL, ge=1, le=500)
    axes: tuple[AxisId, ...] = ALL_AXES
    tiers: tuple[DifficultyTier, ...] = ALL_TIERS

    @field_validator("base_seed", mode="before")
    @classmethod
    def _validate_seed(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("base_seed must be a non-negative integer.")
        return value

    @field_validator("axes")
    @classmethod
    def _validate_axes(cls, value: tuple[AxisId, ...]) -> tuple[AxisId, ...]:
        if not value:
            raise ValueError("axes must contain at least one AxisId.")
        if len(set(value)) != len(value):
            raise ValueError("axes must not contain duplicate AxisId entries.")
        return value

    @field_validator("tiers")
    @classmethod
    def _validate_tiers(cls, value: tuple[DifficultyTier, ...]) -> tuple[DifficultyTier, ...]:
        if not value:
            raise ValueError("tiers must contain at least one DifficultyTier.")
        if len(set(value)) != len(value):
            raise ValueError("tiers must not contain duplicate DifficultyTier entries.")
        return value


class ProvisionalTaskSpec(BaseModel):
    """Structured base-case specification produced by Task 2 prior to rendering.

    Ground truth remains unverified (`benchmark_valid=False`) until Task 1 solves
    and verifies it.
    """

    task_id: str
    axis: AxisId
    tier: DifficultyTier
    case_index: int
    seed: int
    question: str
    answer_type: AnswerType
    unit: str | None = None
    abs_tol: float = 0.0
    rel_tol: float = 0.02
    choices: list[str] | dict[str, str] | None = None
    expected_distractor_causes: list[DistractorCause] = Field(default_factory=list)
    structured_spec: dict[str, Any]
    render_metadata: dict[str, Any]
    spec_hash: str
    integration_status: str = PROVISIONAL_BANNER
    verification_status: Literal["unverified_provisional", "verified_task1"] = (
        "unverified_provisional"
    )
    benchmark_valid: bool = False
    scene_graph: Any = Field(default=None, exclude=True)
    ground_truth_resolution: GroundTruthResolution | None = None

    def to_eval_case(self, image_path: str) -> EvalCase:
        """Convert to `EvalCase` ONLY after Task 1 verifies ground truth."""
        if self.ground_truth_resolution is None:
            raise ValueError("Cannot convert to EvalCase: no Task 1 resolution attached.")
        resolved = require_verified_resolution(self.ground_truth_resolution)
        return EvalCase(
            task_id=self.task_id,
            seed=self.seed,
            axis=self.axis,
            tier=self.tier,
            condition=EvalCondition.REAL,
            question=self.question,
            image_path=image_path,
            answer_type=resolved.answer_type,
            ground_truth=resolved.ground_truth,  # type: ignore[arg-type]
            unit=resolved.unit,
            abs_tol=resolved.abs_tol,
            rel_tol=resolved.rel_tol,
            choices=resolved.choices,
            distractors=resolved.distractors,
            prior_answer=resolved.prior_answer,
            scene_graph_hash=resolved.scene_graph_hash or self.spec_hash,
        )


class GeneratedTaskSuite(BaseModel):
    """Container for a deterministic Task 2 generation run."""

    config: VariationEngineConfig
    total_cases: int
    counts_by_axis: dict[int, int]
    counts_by_tier: dict[int, int]
    counts_by_axis_tier: dict[str, int]
    integration_status: str = PROVISIONAL_BANNER
    provisional: bool = True
    benchmark_valid: bool = False
    tasks: list[ProvisionalTaskSpec]


# ---------------------------------------------------------------------------
# Axis 1: COUNTER_PRIOR_LEGEND
# ---------------------------------------------------------------------------
def _generate_counter_prior_legend(
    task_id: str,
    tier: DifficultyTier,
    index: int,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    n_series = {1: 3, 2: 4, 3: 5}[tier.value]
    n_points = {1: 4, 2: 6, 3: 8}[tier.value]
    x_labels = [f"Q{i + 1}" for i in range(n_points)]

    pos_lbl, neg_lbl, pos_hex, neg_hex = _COUNTER_PRIOR_PAIRS[
        (index - 1 + tier.value) % len(_COUNTER_PRIOR_PAIRS)
    ]
    extra_pool = ["Margin", "Baseline", "Reserve", "Index", "Yield"]
    rng.shuffle(extra_pool)
    labels = [pos_lbl, neg_lbl] + extra_pool[: n_series - 2]

    palette_list = list(_NEUTRAL_PALETTE)
    rng.shuffle(palette_list)
    colors = [pos_hex, neg_hex] + palette_list[: n_series - 2]

    threshold = round(rng.choice([45.0, 50.0, 55.0, 60.0]), 1)
    series_specs: list[dict[str, Any]] = []
    for s_idx, (lbl, color) in enumerate(zip(labels, colors)):
        start_val = rng.uniform(12.0, 32.0)
        vals: list[float] = []
        cur = start_val
        for _ in range(n_points):
            step = rng.uniform(4.0, 14.0) if tier != DifficultyTier.TIER_3 else rng.uniform(2.0, 13.0)
            cur = round(cur + step, 1)
            vals.append(cur)
        series_specs.append(
            {
                "series_id": f"s{s_idx + 1}",
                "label": lbl,
                "semantic_role": (
                    "positive" if s_idx == 0 else ("negative" if s_idx == 1 else "neutral")
                ),
                "prior_expected_label": (
                    neg_lbl if s_idx == 0 else (pos_lbl if s_idx == 1 else None)
                ),
                "color_name": (
                    "red" if s_idx == 0 else ("green" if s_idx == 1 else "")
                ),
                "color_hex": color,
                "linestyle": ["solid", "dashed", "dotted"][s_idx % 3] if tier.value >= 2 else "solid",
                "x_values": x_labels,
                "y_values": vals,
            }
        )

    # Guarantee at least one series cleanly crosses threshold for FIRST_TO_THRESHOLD.
    if max(max(s["y_values"]) for s in series_specs) < threshold + 4.0:
        lead_idx = index % 2
        series_specs[lead_idx]["y_values"][-2] = round(threshold + 6.0, 1)
        series_specs[lead_idx]["y_values"][-1] = round(threshold + 12.0, 1)

    legend_order = list(range(n_series))
    rng.shuffle(legend_order)

    # Rotate question focus cleanly while staying purely structural.
    template_kind = (index - 1) % 2
    if template_kind == 0:
        question = f"Which series reaches {threshold:g} first?"
        query_params = {"op": "first_to_reach_threshold", "threshold": threshold}
    else:
        target_x = x_labels[-1]
        question = f"Which series has the highest value at {target_x}?"
        query_params = {"op": "argmax_at_x", "target_x": target_x}

    return {
        "question": question,
        "answer_type": AnswerType.DISCRETE,
        "unit": None,
        "abs_tol": 0.0,
        "rel_tol": 0.02,
        "choices": labels,
        "expected_distractor_causes": [
            DistractorCause.PRIOR_COLOR,
            DistractorCause.LEGEND_SWAP,
        ],
        "structured_spec": {
            "axis": AxisId.COUNTER_PRIOR_LEGEND.value,
            "tier": tier.value,
            "chart_kind": "line",
            "panels": [
                {
                    "panel_id": "main",
                    "title": f"Series Comparison ({task_id})",
                    "x_label": "Period",
                    "y_label": "Score",
                    "show_value_labels": False,
                    "legend_order": legend_order,
                    "series": series_specs,
                }
            ],
            "query_params": query_params,
        },
        "render_metadata": {
            "axis_name": AxisId.COUNTER_PRIOR_LEGEND.name,
            "n_series": n_series,
            "n_points": n_points,
            "counter_prior_bindings": {
                pos_lbl: pos_hex,
                neg_lbl: neg_hex,
            },
            "legend_order": legend_order,
            "show_value_labels": False,
        },
    }


# ---------------------------------------------------------------------------
# Axis 2: MULTI_PANEL_CROSS_REF
# ---------------------------------------------------------------------------
def _generate_multi_panel_cross_ref(
    task_id: str,
    tier: DifficultyTier,
    index: int,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    n_panels = {1: 2, 2: 3, 3: 4}[tier.value]
    n_x = {1: 4, 2: 5, 3: 6}[tier.value]
    x_labels = [f"T{i + 1}" for i in range(n_x)]
    series_names = ["Alpha", "Beta", "Gamma"][: (2 if tier == DifficultyTier.TIER_1 else 3)]

    panels: list[dict[str, Any]] = []
    for p_idx in range(n_panels):
        panel_id = f"Panel {chr(ord('A') + p_idx)}"
        p_series: list[dict[str, Any]] = []
        for s_idx, s_name in enumerate(series_names):
            y_vals = [round(rng.uniform(15.0, 95.0), 1) for _ in range(n_x)]
            p_series.append(
                {
                    "series_id": f"{panel_id}_{s_name}",
                    "label": s_name,
                    "color_hex": _NEUTRAL_PALETTE[(s_idx + p_idx) % len(_NEUTRAL_PALETTE)],
                    "x_values": x_labels,
                    "y_values": y_vals,
                }
            )
        panels.append(
            {
                "panel_id": panel_id,
                "title": f"{panel_id} Metrics",
                "chart_kind": "bar" if (p_idx + index) % 2 == 0 else "line",
                "x_label": "Step",
                "y_label": "Units",
                "show_value_labels": False,
                "series": p_series,
            }
        )

    ref_panel_idx = 0
    target_panel_idx = rng.randint(1, n_panels - 1)
    ref_x_idx = rng.randint(0, n_x - 1)
    ref_series = rng.choice(series_names)
    target_series = rng.choice(series_names)

    ref_panel_id = panels[ref_panel_idx]["panel_id"]
    target_panel_id = panels[target_panel_idx]["panel_id"]
    target_x = x_labels[ref_x_idx]

    question = (
        f"Find the step where {ref_series} peaks in {ref_panel_id}, then read "
        f"{target_series} in {target_panel_id} at that same step."
    )

    return {
        "question": question,
        "answer_type": AnswerType.NUMERIC,
        "unit": "units",
        "abs_tol": 1.0,
        "rel_tol": 0.02,
        "choices": None,
        "expected_distractor_causes": [
            DistractorCause.WRONG_PANEL,
            DistractorCause.NEIGHBOR_X,
        ],
        "structured_spec": {
            "axis": AxisId.MULTI_PANEL_CROSS_REF.value,
            "tier": tier.value,
            "panels": panels,
            "query_params": {
                "op": "cross_panel_peak_lookup",
                "reference_panel": ref_panel_id,
                "reference_series": ref_series,
                "target_panel": target_panel_id,
                "target_series": target_series,
                "hint_step": target_x,
            },
        },
        "render_metadata": {
            "axis_name": AxisId.MULTI_PANEL_CROSS_REF.name,
            "n_panels": n_panels,
            "n_x": n_x,
            "panel_ids": [p["panel_id"] for p in panels],
            "reference_panel": ref_panel_id,
            "target_panel": target_panel_id,
            "show_value_labels": False,
        },
    }


# ---------------------------------------------------------------------------
# Axis 3: DENSE_OVERLAP_GRID
# ---------------------------------------------------------------------------
def _generate_dense_overlap_grid(
    task_id: str,
    tier: DifficultyTier,
    index: int,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    n_series = {1: 4, 2: 6, 3: 8}[tier.value]
    n_x = {1: 12, 2: 20, 3: 30}[tier.value]
    x_values = list(range(1, n_x + 1))

    target_series_idx = rng.randint(0, n_series - 1)
    target_x_idx = rng.randint(2, n_x - 3)
    target_x = x_values[target_x_idx]

    series_specs: list[dict[str, Any]] = []
    for s_idx in range(n_series):
        base = rng.uniform(30.0, 70.0)
        amp = rng.uniform(8.0, 22.0)
        y_vals = [
            round(
                max(5.0, min(98.0, base + amp * ((i + s_idx) % 5 - 2) * 0.35 + rng.uniform(-4.0, 4.0))),
                2,
            )
            for i in range(n_x)
        ]
        # Introduce controlled proximity around target_x to test dense grid discrimination.
        if s_idx != target_series_idx and s_idx % 2 == 0:
            y_vals[target_x_idx] = round(y_vals[target_x_idx] + rng.uniform(-1.5, 1.5), 2)
        series_specs.append(
            {
                "series_id": f"S{s_idx + 1}",
                "label": f"Channel {s_idx + 1}",
                "color_hex": _NEUTRAL_PALETTE[s_idx % len(_NEUTRAL_PALETTE)],
                "linestyle": ["solid", "dashed", "dotted"][s_idx % 3],
                "marker": ["o", "s", "^", "d"][s_idx % 4],
                "x_values": x_values,
                "y_values": y_vals,
            }
        )

    target_label = series_specs[target_series_idx]["label"]
    question = f"What is the value of {target_label} at x = {target_x}?"

    return {
        "question": question,
        "answer_type": AnswerType.NUMERIC,
        "unit": None,
        "abs_tol": 1.5,
        "rel_tol": 0.02,
        "choices": None,
        "expected_distractor_causes": [
            DistractorCause.NEIGHBOR,
            DistractorCause.NEIGHBOR_X,
        ],
        "structured_spec": {
            "axis": AxisId.DENSE_OVERLAP_GRID.value,
            "tier": tier.value,
            "chart_kind": "line",
            "panels": [
                {
                    "panel_id": "dense_grid",
                    "title": f"Dense Telemetry ({task_id})",
                    "x_label": "Index",
                    "y_label": "Amplitude",
                    "show_grid": True,
                    "grid_density": tier.value,
                    "show_value_labels": False,
                    "series": series_specs,
                }
            ],
            "query_params": {
                "op": "point_lookup",
                "target_series": target_label,
                "target_x": target_x,
                "neighbor_x_candidates": [target_x - 1, target_x + 1],
            },
        },
        "render_metadata": {
            "axis_name": AxisId.DENSE_OVERLAP_GRID.name,
            "n_series": n_series,
            "n_x": n_x,
            "grid_density": tier.value,
            "target_series": target_label,
            "target_x": target_x,
            "show_grid": True,
            "show_value_labels": False,
        },
    }


# ---------------------------------------------------------------------------
# Axis 4: NON_TEXTUAL_INFERENCE
# ---------------------------------------------------------------------------
def _generate_non_textual_inference(
    task_id: str,
    tier: DifficultyTier,
    index: int,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    n_categories = {1: 4, 2: 6, 3: 8}[tier.value]
    n_series = {1: 2, 2: 2, 3: 3}[tier.value]
    categories = [f"C{i + 1}" for i in range(n_categories)]
    series_labels = ["Series A", "Series B", "Series C"][:n_series]

    series_specs: list[dict[str, Any]] = []
    for s_idx, s_lbl in enumerate(series_labels):
        vals = [round(rng.uniform(10.0, 90.0), 1) for _ in range(n_categories)]
        series_specs.append(
            {
                "series_id": f"s{s_idx + 1}",
                "label": s_lbl,
                "color_hex": _NEUTRAL_PALETTE[s_idx % len(_NEUTRAL_PALETTE)],
                "x_values": categories,
                "y_values": vals,
            }
        )

    target_x = categories[rng.randrange(n_categories)]
    thresh = 50.0
    op_choices = {
        1: ("peak_difference", "By how much does Series A exceed Series B at Series A's peak?"),
        2: ("average_at_x", f"What is the average of Series A and Series B at {target_x}?"),
        3: ("count_ge_threshold", f"Across all categories, how many Series A values are at least {thresh:g}?"),
    }
    op_name, question = op_choices[tier.value]

    return {
        "question": question,
        "answer_type": AnswerType.NUMERIC,
        "unit": None,
        "abs_tol": 1.0 if tier.value != 3 else 0.0,
        "rel_tol": 0.02,
        "choices": None,
        "expected_distractor_causes": [DistractorCause.SINGLE_READING],
        "structured_spec": {
            "axis": AxisId.NON_TEXTUAL_INFERENCE.value,
            "tier": tier.value,
            "chart_kind": "bar" if index % 2 == 1 else "line",
            "panels": [
                {
                    "panel_id": "inference_panel",
                    "title": f"Comparative Signal ({task_id})",
                    "x_label": "Category",
                    "y_label": "Magnitude",
                    "show_value_labels": False,
                    "series": series_specs,
                }
            ],
            "query_params": {
                "op": op_name,
                "target_x": target_x,
                "threshold": thresh,
                "inference_steps": tier.value + 1,
            },
        },
        "render_metadata": {
            "axis_name": AxisId.NON_TEXTUAL_INFERENCE.name,
            "n_categories": n_categories,
            "n_series": n_series,
            "inference_steps": tier.value + 1,
            "show_value_labels": False,
        },
    }


# ---------------------------------------------------------------------------
# Axis 5: DIRECTED_GRAPH_TRACING
# ---------------------------------------------------------------------------
def _generate_directed_graph_tracing(
    task_id: str,
    tier: DifficultyTier,
    index: int,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    n_nodes = {1: 5, 2: 8, 3: 11}[tier.value]
    target_hops = {1: 2, 2: 3, 3: 4}[tier.value]
    n_negated = {1: 1, 2: 2, 3: 3}[tier.value]

    node_ids = [f"N{i}" for i in range(n_nodes)]
    nodes: list[dict[str, Any]] = []
    for i, nid in enumerate(node_ids):
        layer = min(target_hops, i * (target_hops + 1) // n_nodes)
        nodes.append(
            {
                "node_id": nid,
                "label": nid,
                "layer": layer,
                "is_start": i == 0,
                "is_dead_end": i == n_nodes - 1,
            }
        )

    # Deterministic layered DAG backbone + dead-end and negated branches.
    edges: list[dict[str, Any]] = []
    used_pairs: set[tuple[str, str]] = set()

    # Main backbone guaranteeing at least one valid path of length >= target_hops.
    backbone = node_ids[: target_hops + 1]
    for a, b in zip(backbone[:-1], backbone[1:]):
        used_pairs.add((a, b))
        edges.append(
            {
                "source": a,
                "target": b,
                "weight": rng.randint(1, 9),
                "condition_label": "PASS",
                "is_negated": False,
                "style": "solid",
            }
        )

    # Extra branches including negated edges and dead ends.
    negated_added = 0
    for src_idx in range(n_nodes - 1):
        for dst_idx in range(src_idx + 1, min(n_nodes, src_idx + 4)):
            pair = (node_ids[src_idx], node_ids[dst_idx])
            if pair in used_pairs:
                continue
            if rng.random() < 0.55 or dst_idx == n_nodes - 1:
                used_pairs.add(pair)
                is_neg = negated_added < n_negated and dst_idx != n_nodes - 1
                if is_neg:
                    negated_added += 1
                edges.append(
                    {
                        "source": pair[0],
                        "target": pair[1],
                        "weight": rng.randint(1, 9),
                        "condition_label": "NOT_BLOCKED" if is_neg else "ALT",
                        "is_negated": is_neg,
                        "style": "dashed" if is_neg else "solid",
                    }
                )

    candidate_choices = node_ids[1:]
    question = (
        f"Starting at {node_ids[0]}, trace valid minimum-weight directed edges for up to "
        f"{target_hops} hops avoiding forbidden/negated markers. Which node is reached?"
    )

    return {
        "question": question,
        "answer_type": AnswerType.DISCRETE,
        "unit": None,
        "abs_tol": 0.0,
        "rel_tol": 0.02,
        "choices": candidate_choices,
        "expected_distractor_causes": [
            DistractorCause.OFF_BY_ONE_HOP,
            DistractorCause.IGNORED_NEGATION,
            DistractorCause.DEAD_END,
        ],
        "structured_spec": {
            "axis": AxisId.DIRECTED_GRAPH_TRACING.value,
            "tier": tier.value,
            "start_node": node_ids[0],
            "target_hops": target_hops,
            "nodes": nodes,
            "edges": edges,
            "query_params": {
                "op": "conditional_path_target",
                "rule": "min_weight",
                "start_node": node_ids[0],
                "target_hops": target_hops,
            },
        },
        "render_metadata": {
            "axis_name": AxisId.DIRECTED_GRAPH_TRACING.name,
            "n_nodes": n_nodes,
            "n_edges": len(edges),
            "target_hops": target_hops,
            "negated_edge_count": sum(1 for e in edges if e["is_negated"]),
            "dead_end_nodes": [n["node_id"] for n in nodes if n["is_dead_end"]],
        },
    }


_AXIS_BUILDERS: dict[
    AxisId, Callable[[str, DifficultyTier, int, int], dict[str, Any]]
] = {
    AxisId.COUNTER_PRIOR_LEGEND: _generate_counter_prior_legend,
    AxisId.MULTI_PANEL_CROSS_REF: _generate_multi_panel_cross_ref,
    AxisId.DENSE_OVERLAP_GRID: _generate_dense_overlap_grid,
    AxisId.NON_TEXTUAL_INFERENCE: _generate_non_textual_inference,
    AxisId.DIRECTED_GRAPH_TRACING: _generate_directed_graph_tracing,
}


class VariationEngine:
    """Task 2 deterministic variation engine across 5 axes × 3 tiers."""

    def __init__(self, task1_adapter: Task1Port | None = None) -> None:
        self.task1_adapter: Task1Port = task1_adapter or get_default_task1_adapter()

    def generate_case(
        self,
        axis: AxisId,
        tier: DifficultyTier,
        index: int,
        base_seed: int = DEFAULT_BASE_SEED,
    ) -> ProvisionalTaskSpec:
        """Generate a single deterministic base task specification."""
        if not isinstance(axis, AxisId):
            axis = AxisId(axis)
        if not isinstance(tier, DifficultyTier):
            tier = DifficultyTier(tier)
        if index < 1:
            raise ValueError(f"Case index must be >= 1, got {index}.")
        if isinstance(base_seed, bool) or base_seed < 0:
            raise ValueError(f"base_seed must be a non-negative integer, got {base_seed!r}.")

        task_id = _make_task_id(axis, tier, index)
        case_seed = _derive_case_seed(base_seed, axis, tier, index)
        payload = _AXIS_BUILDERS[axis](task_id, tier, index, case_seed)

        hash_material = _canonical_json(
            {
                "task_id": task_id,
                "axis": axis.value,
                "tier": tier.value,
                "seed": case_seed,
                "question": payload["question"],
                "answer_type": payload["answer_type"].value,
                "structured_spec": payload["structured_spec"],
            }
        ).encode("utf-8")
        spec_hash = hashlib.sha256(hash_material).hexdigest()

        spec = ProvisionalTaskSpec(
            task_id=task_id,
            axis=axis,
            tier=tier,
            case_index=index,
            seed=case_seed,
            question=payload["question"],
            answer_type=payload["answer_type"],
            unit=payload["unit"],
            abs_tol=payload["abs_tol"],
            rel_tol=payload["rel_tol"],
            choices=payload["choices"],
            expected_distractor_causes=payload["expected_distractor_causes"],
            structured_spec=payload["structured_spec"],
            render_metadata=payload["render_metadata"],
            spec_hash=spec_hash,
        )

        scene_graph = self.task1_adapter.build_scene_graph(spec)
        resolution = self.task1_adapter.solve_ground_truth(scene_graph, spec)
        spec.scene_graph = scene_graph
        spec.ground_truth_resolution = resolution
        spec.integration_status = resolution.status
        if resolution.verified and resolution.benchmark_valid and resolution.ground_truth is not None:
            spec.verification_status = "verified_task1"
            spec.benchmark_valid = True
        else:
            spec.verification_status = "unverified_provisional"
            spec.benchmark_valid = False
        return spec

    def generate_suite(
        self,
        config: VariationEngineConfig | None = None,
    ) -> GeneratedTaskSuite:
        """Generate the full configured matrix (default: 5 axes × 3 tiers × 12 = 180)."""
        cfg = config or VariationEngineConfig()
        tasks: list[ProvisionalTaskSpec] = []
        counts_by_axis: dict[int, int] = {ax.value: 0 for ax in cfg.axes}
        counts_by_tier: dict[int, int] = {tr.value: 0 for tr in cfg.tiers}
        counts_by_axis_tier: dict[str, int] = {}

        for axis in cfg.axes:
            for tier in cfg.tiers:
                cell_key = f"axis_{axis.value}_tier_{tier.value}"
                counts_by_axis_tier[cell_key] = 0
                for idx in range(1, cfg.cases_per_cell + 1):
                    spec = self.generate_case(
                        axis=axis,
                        tier=tier,
                        index=idx,
                        base_seed=cfg.base_seed,
                    )
                    tasks.append(spec)
                    counts_by_axis[axis.value] += 1
                    counts_by_tier[tier.value] += 1
                    counts_by_axis_tier[cell_key] += 1

        all_verified = bool(tasks) and all(t.benchmark_valid for t in tasks)
        is_prov = self.task1_adapter.is_provisional or not all_verified
        return GeneratedTaskSuite(
            config=cfg,
            total_cases=len(tasks),
            counts_by_axis=counts_by_axis,
            counts_by_tier=counts_by_tier,
            counts_by_axis_tier=counts_by_axis_tier,
            integration_status=(
                VERIFIED_BANNER if not is_prov else PROVISIONAL_BANNER
            ),
            provisional=is_prov,
            benchmark_valid=all_verified,
            tasks=tasks,
        )
