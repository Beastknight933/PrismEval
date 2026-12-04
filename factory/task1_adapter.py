"""Task 1 Integration Adapter bridging Tasks 2–7 with `factory.scene_graph` and `factory.ground_truth`.

Provides:
- `Task1Port` protocol shared across VariationEngine (Task 2) and CounterfactualMutator (Task 5).
- `RealTask1Adapter`: integrates teammate's canonical `SceneGraph`, `compute_scene_graph_hash`,
  `solve_scene_ground_truth`, and `verify_twin_contrast` into the pipeline.
- `ProvisionalTask1Adapter`: preserved explicitly for isolation testing and fallback verification.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from factory.eval_schemas import (
    AnswerType,
    AxisId,
    DifficultyTier,
    Distractor,
    EvalCondition,
)
from factory.ground_truth import (
    GroundTruthResult,
    TwinContrastResult,
    solve_scene_ground_truth,
    verify_twin_contrast,
)
from factory.scene_graph import (
    ChartType,
    DirectedGraphSpec,
    GraphEdgeSpec,
    GraphNodeSpec,
    PanelSpec,
    QueryOperation,
    QuerySpec,
    SceneGraph,
    SeriesSpec,
    compute_scene_graph_hash,
)

if TYPE_CHECKING:
    from factory.variation_engine import ProvisionalTaskSpec


PROVISIONAL_BANNER = "PROVISIONAL — TASK 1 INTEGRATION REQUIRED"
VERIFIED_BANNER = "VERIFIED_TASK1"


class UnverifiedGroundTruthError(RuntimeError):
    """Raised when benchmark-valid output is requested before Task 1 verifies ground truth."""


class ProvisionalSceneEnvelope(BaseModel):
    """Opaque handoff envelope used only when `ProvisionalTask1Adapter` is selected."""

    status: str = PROVISIONAL_BANNER
    is_provisional: bool = True
    task_id: str
    axis: AxisId
    tier: DifficultyTier
    seed: int
    spec_hash: str
    structured_spec: dict[str, Any] = Field(default_factory=dict)
    render_metadata: dict[str, Any] = Field(default_factory=dict)


class GroundTruthResolution(BaseModel):
    """Result returned by Task 1 adapter when resolving a task specification."""

    status: str = PROVISIONAL_BANNER
    verified: bool = False
    benchmark_valid: bool = False
    answer_type: AnswerType
    ground_truth: float | int | str | None = None
    unit: str | None = None
    abs_tol: float = 0.0
    rel_tol: float = 0.02
    choices: list[str] | dict[str, str] | None = None
    distractors: list[Distractor] = Field(default_factory=list)
    prior_answer: float | int | str | None = None
    scene_graph_hash: str = ""
    reasoning_trace: dict[str, Any] = Field(default_factory=dict)
    verification_note: str = ""


@runtime_checkable
class Task1Port(Protocol):
    """Integration port between Task 2/5 and Task 1."""

    @property
    def is_provisional(self) -> bool:
        """Whether this adapter is a provisional placeholder awaiting Task 1."""

    def build_scene_graph(
        self,
        spec: ProvisionalTaskSpec,
        condition: EvalCondition = EvalCondition.REAL,
        twin_of_hash: str | None = None,
    ) -> Any:
        """Construct Task 1 SceneGraph (or provisional envelope) from a Task 2 spec."""

    def solve_ground_truth(
        self,
        scene_graph: Any,
        spec: ProvisionalTaskSpec,
    ) -> GroundTruthResolution:
        """Solve spec-route ground truth & distractors via Task 1."""


class ProvisionalTask1Adapter:
    """Provisional adapter kept for explicit boundary testing without Task 1 truth."""

    @property
    def is_provisional(self) -> bool:
        return True

    def build_scene_graph(
        self,
        spec: ProvisionalTaskSpec,
        condition: EvalCondition = EvalCondition.REAL,
        twin_of_hash: str | None = None,
    ) -> ProvisionalSceneEnvelope:
        return ProvisionalSceneEnvelope(
            task_id=spec.task_id,
            axis=spec.axis,
            tier=spec.tier,
            seed=spec.seed,
            spec_hash=spec.spec_hash,
            structured_spec=spec.structured_spec,
            render_metadata=spec.render_metadata,
        )

    def solve_ground_truth(
        self,
        scene_graph: Any,
        spec: ProvisionalTaskSpec,
    ) -> GroundTruthResolution:
        return GroundTruthResolution(
            status=PROVISIONAL_BANNER,
            verified=False,
            benchmark_valid=False,
            answer_type=spec.answer_type,
            ground_truth=None,
            unit=spec.unit,
            abs_tol=spec.abs_tol,
            rel_tol=spec.rel_tol,
            choices=spec.choices,
            distractors=[],
            prior_answer=None,
            scene_graph_hash=spec.spec_hash,
            verification_note=(
                "Ground truth not solved or verified: provisional adapter selected."
            ),
        )


def _to_chart_type(kind: str) -> ChartType:
    mapping = {
        "line": ChartType.LINE,
        "bar": ChartType.BAR,
        "scatter": ChartType.SCATTER,
        "heatmap": ChartType.HEATMAP,
        "grid": ChartType.GRID,
    }
    if kind not in mapping:
        raise ValueError(f"Unsupported chart_kind {kind!r} for Task 1 SceneGraph.")
    return mapping[kind]


def _build_panels(spec: ProvisionalTaskSpec) -> list[PanelSpec]:
    s = spec.structured_spec
    default_kind = str(s.get("chart_kind", "line"))
    panels_out: list[PanelSpec] = []
    for p in s.get("panels", []):
        p_kind = _to_chart_type(str(p.get("chart_kind", default_kind)))
        series_out: list[SeriesSpec] = []
        for sr in p.get("series", []):
            series_out.append(
                SeriesSpec(
                    series_id=str(sr["series_id"]),
                    label=str(sr["label"]),
                    x_values=list(sr["x_values"]),
                    y_values=[float(y) for y in sr["y_values"]],
                    color_name=str(sr.get("color_name", "")),
                    color_hex=str(sr.get("color_hex", "")),
                    prior_expected_label=sr.get("prior_expected_label"),
                    linestyle=str(sr.get("linestyle", "solid")),
                    marker=sr.get("marker"),
                    metadata={
                        k: v
                        for k, v in sr.items()
                        if k
                        not in {
                            "series_id",
                            "label",
                            "x_values",
                            "y_values",
                            "color_name",
                            "color_hex",
                            "prior_expected_label",
                            "linestyle",
                            "marker",
                        }
                    },
                )
            )
        panels_out.append(
            PanelSpec(
                panel_id=str(p["panel_id"]),
                title=str(p.get("title", "")),
                chart_type=p_kind,
                x_label=str(p.get("x_label", "")),
                y_label=str(p.get("y_label", "")),
                unit=spec.unit,
                show_data_labels=bool(p.get("show_value_labels", False)),
                series=series_out,
                metadata={
                    k: v
                    for k, v in p.items()
                    if k
                    not in {
                        "panel_id",
                        "title",
                        "chart_kind",
                        "x_label",
                        "y_label",
                        "show_value_labels",
                        "series",
                    }
                },
            )
        )
    return panels_out


def _resolve_series_id(
    structured_spec: dict[str, Any],
    panel_id: str,
    series_key: str,
) -> str:
    """Resolve either `series_id` or `label` to canonical `series_id` in `panel_id`."""
    for p in structured_spec.get("panels", []):
        if str(p.get("panel_id")) == panel_id:
            for sr in p.get("series", []):
                if str(sr.get("series_id")) == series_key or str(sr.get("label")) == series_key:
                    return str(sr["series_id"])
    return series_key


def _build_query_spec(spec: ProvisionalTaskSpec) -> QuerySpec:
    s = spec.structured_spec
    qp = s.get("query_params", {})
    op_name = str(qp.get("op", ""))

    if spec.axis == AxisId.COUNTER_PRIOR_LEGEND:
        if op_name == "first_to_reach_threshold":
            return QuerySpec(
                operation=QueryOperation.FIRST_TO_THRESHOLD,
                expected_answer_type=spec.answer_type.value,
                target_panel_id="main",
                threshold=float(qp["threshold"]),
                comparison="ge",
                unit=spec.unit,
                abs_tol=spec.abs_tol,
                rel_tol=spec.rel_tol,
                choices=spec.choices,
            )
        if op_name == "argmax_at_x":
            return QuerySpec(
                operation=QueryOperation.ARGMAX_SERIES,
                expected_answer_type=spec.answer_type.value,
                target_panel_id="main",
                x_query=qp["target_x"],
                unit=spec.unit,
                abs_tol=spec.abs_tol,
                rel_tol=spec.rel_tol,
                choices=spec.choices,
            )

    if spec.axis == AxisId.MULTI_PANEL_CROSS_REF:
        ref_panel_id = str(qp["reference_panel"])
        target_panel_id = str(qp["target_panel"])
        return QuerySpec(
            operation=QueryOperation.CROSS_PANEL_LOOKUP,
            expected_answer_type=spec.answer_type.value,
            reference_panel_id=ref_panel_id,
            reference_series_id=_resolve_series_id(s, ref_panel_id, str(qp["reference_series"])),
            reference_agg="argmax",
            target_panel_id=target_panel_id,
            target_series_id=_resolve_series_id(s, target_panel_id, str(qp["target_series"])),
            unit=spec.unit,
            abs_tol=spec.abs_tol,
            rel_tol=spec.rel_tol,
            choices=spec.choices,
        )

    if spec.axis == AxisId.DENSE_OVERLAP_GRID:
        return QuerySpec(
            operation=QueryOperation.VALUE_AT_X,
            expected_answer_type=spec.answer_type.value,
            target_panel_id="dense_grid",
            target_series_id=_resolve_series_id(s, "dense_grid", str(qp["target_series"])),
            x_query=qp["target_x"],
            unit=spec.unit,
            abs_tol=spec.abs_tol,
            rel_tol=spec.rel_tol,
            choices=spec.choices,
        )

    if spec.axis == AxisId.NON_TEXTUAL_INFERENCE:
        if op_name == "peak_difference":
            return QuerySpec(
                operation=QueryOperation.PEAK_DIFFERENCE,
                expected_answer_type=spec.answer_type.value,
                target_panel_id="inference_panel",
                target_series_id="s1",
                secondary_series_id="s2",
                unit=spec.unit,
                abs_tol=spec.abs_tol,
                rel_tol=spec.rel_tol,
                choices=spec.choices,
            )
        if op_name == "average_at_x":
            return QuerySpec(
                operation=QueryOperation.AVERAGE,
                expected_answer_type=spec.answer_type.value,
                target_panel_id="inference_panel",
                target_series_id="s1",
                secondary_series_id="s2",
                x_query=qp["target_x"],
                unit=spec.unit,
                abs_tol=spec.abs_tol,
                rel_tol=spec.rel_tol,
                choices=spec.choices,
            )
        if op_name == "count_ge_threshold":
            return QuerySpec(
                operation=QueryOperation.COUNT,
                expected_answer_type=spec.answer_type.value,
                target_panel_id="inference_panel",
                target_series_id="s1",
                secondary_series_id="s2",
                threshold=float(qp["threshold"]),
                comparison="ge",
                unit=spec.unit,
                abs_tol=spec.abs_tol,
                rel_tol=spec.rel_tol,
                choices=spec.choices,
            )

    if spec.axis == AxisId.DIRECTED_GRAPH_TRACING:
        if op_name == "conditional_path_target":
            return QuerySpec(
                operation=QueryOperation.CONDITIONAL_PATH_TARGET,
                expected_answer_type=spec.answer_type.value,
                start_node_id=str(qp["start_node"]),
                exact_hops=int(qp["target_hops"]),
                apply_negation=True,
                unit=spec.unit,
                abs_tol=spec.abs_tol,
                rel_tol=spec.rel_tol,
                choices=spec.choices,
                conditions={"rule": str(qp.get("rule", "min_weight"))},
            )
        return QuerySpec(
            operation=QueryOperation.REACHABLE_AFTER_K_HOPS,
            expected_answer_type=spec.answer_type.value,
            start_node_id=str(qp["start_node"]),
            exact_hops=int(qp["target_hops"]),
            apply_negation=True,
            unit=spec.unit,
            abs_tol=spec.abs_tol,
            rel_tol=spec.rel_tol,
            choices=spec.choices,
        )

    raise ValueError(
        f"Unsupported (axis={spec.axis.name}, op={op_name!r}) mapping for Task 1 SceneGraph."
    )


class RealTask1Adapter:
    """Verified Task 1 adapter using `factory.scene_graph` and `factory.ground_truth`."""

    @property
    def is_provisional(self) -> bool:
        return False

    def build_scene_graph(
        self,
        spec: ProvisionalTaskSpec,
        condition: EvalCondition = EvalCondition.REAL,
        twin_of_hash: str | None = None,
    ) -> SceneGraph:
        """Convert Task 2 spec into a validated canonical Task 1 `SceneGraph`."""
        s = spec.structured_spec
        query = _build_query_spec(spec)

        if spec.axis == AxisId.DIRECTED_GRAPH_TRACING:
            nodes = [
                GraphNodeSpec(
                    node_id=str(n["node_id"]),
                    label=str(n["label"]),
                    pos=(float(n.get("layer", 0)), float(idx)),
                    is_terminal=bool(n.get("is_dead_end", False)),
                    tag="start" if n.get("is_start") else ("dead_end" if n.get("is_dead_end") else ""),
                    metadata={"layer": int(n.get("layer", 0)), "is_start": bool(n.get("is_start", False))},
                )
                for idx, n in enumerate(s["nodes"])
            ]
            edges = [
                GraphEdgeSpec(
                    edge_id=f"e{idx}",
                    source=str(e["source"]),
                    target=str(e["target"]),
                    weight=float(e.get("weight", 1.0)),
                    label=str(e.get("condition_label", "")),
                    color_name="red" if bool(e.get("is_negated", False)) else "blue",
                    style=str(e.get("style", "dashed" if e.get("is_negated") else "solid")),
                    is_active=True,
                    is_forbidden=bool(e.get("is_negated", False)),
                )
                for idx, e in enumerate(s["edges"])
            ]
            graph = DirectedGraphSpec(
                nodes=nodes,
                edges=edges,
                excluded_color_names=["red"],
            )
            return SceneGraph(
                task_id=spec.task_id,
                seed=spec.seed,
                axis=spec.axis,
                tier=spec.tier,
                condition=condition,
                twin_of_hash=twin_of_hash,
                panels=[],
                graph=graph,
                query=query,
                visual_config={"dpi": 100, "width_px": 1200, "height_px": 800},
                metadata={"render_metadata": spec.render_metadata},
            )

        panels = _build_panels(spec)
        return SceneGraph(
            task_id=spec.task_id,
            seed=spec.seed,
            axis=spec.axis,
            tier=spec.tier,
            condition=condition,
            twin_of_hash=twin_of_hash,
            panels=panels,
            graph=None,
            query=query,
            visual_config={"dpi": 100, "width_px": 1200, "height_px": 800},
            metadata={"render_metadata": spec.render_metadata},
        )

    def solve_ground_truth(
        self,
        scene_graph: Any,
        spec: ProvisionalTaskSpec,
    ) -> GroundTruthResolution:
        """Compute deterministic ground truth via `factory.ground_truth.solve_scene_ground_truth`."""
        if not isinstance(scene_graph, SceneGraph):
            raise TypeError(f"Expected Task 1 SceneGraph, got {type(scene_graph).__name__}.")
        gt: GroundTruthResult = solve_scene_ground_truth(scene_graph)
        return GroundTruthResolution(
            status=VERIFIED_BANNER,
            verified=True,
            benchmark_valid=True,
            answer_type=gt.answer_type,
            ground_truth=gt.ground_truth,
            unit=gt.unit,
            abs_tol=gt.abs_tol,
            rel_tol=gt.rel_tol,
            choices=gt.choices,
            distractors=gt.distractors,
            prior_answer=gt.prior_answer,
            scene_graph_hash=gt.scene_graph_hash,
            reasoning_trace=gt.reasoning_trace,
            verification_note="Solved and verified via factory.ground_truth.solve_scene_ground_truth.",
        )

    def verify_twin(
        self,
        real_scene: SceneGraph,
        twin_scene: SceneGraph,
        require_answer_change: bool = True,
    ) -> TwinContrastResult:
        """Verify counterfactual twin linkage and answer contrast via Task 1."""
        return verify_twin_contrast(
            real_scene=real_scene,
            twin_scene=twin_scene,
            require_answer_change=require_answer_change,
            raise_on_error=False,
        )

    def solve_mismatched_answer(
        self,
        real_scene: SceneGraph,
        donor_scene: SceneGraph,
    ) -> float | int | str | None:
        """Attempt to evaluate `real_scene.query` against `donor_scene` when structurally compatible."""
        try:
            hybrid = SceneGraph(
                task_id=donor_scene.task_id,
                seed=donor_scene.seed,
                axis=real_scene.axis,
                tier=donor_scene.tier,
                condition=EvalCondition.MISMATCHED,
                panels=donor_scene.panels,
                graph=donor_scene.graph,
                query=real_scene.query,
            )
            return solve_scene_ground_truth(hybrid).ground_truth
        except Exception:
            return None


def get_default_task1_adapter() -> Task1Port:
    """Return the verified Task 1 adapter backed by `factory.scene_graph` & `factory.ground_truth`."""
    return RealTask1Adapter()


def compute_canonical_scene_hash(scene: SceneGraph) -> str:
    """Delegate directly to Task 1's canonical SceneGraph hashing."""
    return compute_scene_graph_hash(scene)


def require_verified_resolution(resolution: GroundTruthResolution) -> GroundTruthResolution:
    """Guard ensuring unverified specs are never treated as benchmark-valid."""
    if not resolution.verified or not resolution.benchmark_valid or resolution.ground_truth is None:
        raise UnverifiedGroundTruthError(
            f"{PROVISIONAL_BANNER}: cannot treat unverified case as benchmark-valid "
            f"(status={resolution.status!r}, verified={resolution.verified})."
        )
    return resolution
