"""Deterministic, JSON-serializable Pydantic v2 Scene Graph for PrismEval.

Defines the structured visual-semantic scene representation shared across
task generation, rendering, and deterministic spec-route ground truth solving
for all five PrismEval variation axes.
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from pathlib import Path
from typing import Any

import networkx as nx
from pydantic import BaseModel, Field, model_validator

try:
    from factory.eval_schemas import AxisId, DifficultyTier, EvalCondition

    HAS_EVAL_SCHEMAS = True
except ImportError:  # Compatibility adapter when eval_schemas.py is absent
    HAS_EVAL_SCHEMAS = False

    class AxisId(int, Enum):
        """Five orthogonal visual-reasoning variation axes."""

        COUNTER_PRIOR_LEGEND = 1
        MULTI_PANEL_CROSS_REF = 2
        DENSE_OVERLAP_GRID = 3
        NON_TEXTUAL_INFERENCE = 4
        DIRECTED_GRAPH_TRACING = 5

    class DifficultyTier(int, Enum):
        """Three parameterized difficulty tiers."""

        TIER_1 = 1
        TIER_2 = 2
        TIER_3 = 3

    class EvalCondition(str, Enum):
        """Evaluation image condition for anti-shortcut and counterfactual checks."""

        REAL = "real"
        BLANK = "blank"
        MISMATCHED = "mismatched"
        TWIN = "twin"


class ChartType(str, Enum):
    """Supported visual chart/panel types."""

    LINE = "line"
    BAR = "bar"
    SCATTER = "scatter"
    HEATMAP = "heatmap"
    GRID = "grid"


class QueryOperation(str, Enum):
    """Supported deterministic query operations across all five axes."""

    VALUE_AT_X = "value_at_x"
    FIRST_TO_THRESHOLD = "first_to_threshold"
    ARGMAX_SERIES = "argmax_series"
    ARGMIN_SERIES = "argmin_series"
    SUM = "sum"
    DIFFERENCE = "difference"
    AVERAGE = "average"
    COUNT = "count"
    MAX = "max"
    MIN = "min"
    PEAK_DIFFERENCE = "peak_difference"
    CROSS_PANEL_LOOKUP = "cross_panel_lookup"
    CROSS_PANEL_COMPARE = "cross_panel_compare"
    REACHABLE_AFTER_K_HOPS = "reachable_after_k_hops"
    CAN_REACH = "can_reach"
    SHORTEST_PATH_HOPS = "shortest_path_hops"
    SHORTEST_PATH_WEIGHT = "shortest_path_weight"
    CONDITIONAL_PATH_TARGET = "conditional_path_target"


class SeriesSpec(BaseModel):
    """Single data series within a chart or grid panel."""

    series_id: str
    label: str
    x_values: list[float | int | str]
    y_values: list[float]
    color_name: str = ""
    color_hex: str = ""
    prior_expected_label: str | None = None
    linestyle: str = "solid"
    marker: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_xy_alignment(self) -> SeriesSpec:
        if not self.series_id.strip():
            raise ValueError("SeriesSpec.series_id must be a non-empty string.")
        if not self.label.strip():
            raise ValueError("SeriesSpec.label must be a non-empty string.")
        if not self.x_values:
            raise ValueError(
                f"Series '{self.series_id}' must contain at least one data point."
            )
        if len(self.x_values) != len(self.y_values):
            raise ValueError(
                f"Series '{self.series_id}' has mismatched x_values ({len(self.x_values)}) "
                f"and y_values ({len(self.y_values)}) lengths."
            )
        return self


class PanelSpec(BaseModel):
    """Single chart or grid panel inside a scene."""

    panel_id: str
    title: str = ""
    chart_type: ChartType = ChartType.LINE
    x_label: str = ""
    y_label: str = ""
    unit: str | None = None
    show_data_labels: bool = False
    series: list[SeriesSpec] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_panel(self) -> PanelSpec:
        if not self.panel_id.strip():
            raise ValueError("PanelSpec.panel_id must be a non-empty string.")
        seen_ids: set[str] = set()
        for s in self.series:
            if s.series_id in seen_ids:
                raise ValueError(
                    f"Duplicate series_id '{s.series_id}' in panel '{self.panel_id}'."
                )
            seen_ids.add(s.series_id)
        return self


class GraphNodeSpec(BaseModel):
    """Node in a directed graph for Axis 5 tracing tasks."""

    node_id: str
    label: str
    pos: tuple[float, float] = (0.0, 0.0)
    is_terminal: bool = False
    tag: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_node(self) -> GraphNodeSpec:
        if not self.node_id.strip():
            raise ValueError("GraphNodeSpec.node_id must be a non-empty string.")
        return self


class GraphEdgeSpec(BaseModel):
    """Directed edge in a graph for Axis 5 tracing tasks."""

    edge_id: str
    source: str
    target: str
    weight: float = 1.0
    label: str = ""
    color_name: str = ""
    style: str = "solid"
    is_active: bool = True
    is_forbidden: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_edge(self) -> GraphEdgeSpec:
        if not self.edge_id.strip():
            raise ValueError("GraphEdgeSpec.edge_id must be a non-empty string.")
        if not self.source.strip() or not self.target.strip():
            raise ValueError(
                f"Edge '{self.edge_id}' must specify non-empty source and target node IDs."
            )
        return self


class DirectedGraphSpec(BaseModel):
    """Directed graph structure and exclusion/negation rules for Axis 5."""

    nodes: list[GraphNodeSpec]
    edges: list[GraphEdgeSpec] = Field(default_factory=list)
    excluded_color_names: list[str] = Field(default_factory=list)
    excluded_styles: list[str] = Field(default_factory=list)
    excluded_edge_ids: list[str] = Field(default_factory=list)
    excluded_node_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_graph(self) -> DirectedGraphSpec:
        if not self.nodes:
            raise ValueError("DirectedGraphSpec must contain at least one node.")

        node_ids: set[str] = set()
        for node in self.nodes:
            if node.node_id in node_ids:
                raise ValueError(f"Duplicate graph node_id '{node.node_id}'.")
            node_ids.add(node.node_id)

        edge_ids: set[str] = set()
        for edge in self.edges:
            if edge.edge_id in edge_ids:
                raise ValueError(f"Duplicate graph edge_id '{edge.edge_id}'.")
            edge_ids.add(edge.edge_id)
            if edge.source not in node_ids:
                raise ValueError(
                    f"Edge '{edge.edge_id}' references unknown source node '{edge.source}'."
                )
            if edge.target not in node_ids:
                raise ValueError(
                    f"Edge '{edge.edge_id}' references unknown target node '{edge.target}'."
                )

        for nid in self.excluded_node_ids:
            if nid not in node_ids:
                raise ValueError(f"excluded_node_ids references unknown node '{nid}'.")
        for eid in self.excluded_edge_ids:
            if eid not in edge_ids:
                raise ValueError(f"excluded_edge_ids references unknown edge '{eid}'.")
        return self


class QuerySpec(BaseModel):
    """Structured specification of the reasoning query over a SceneGraph."""

    operation: QueryOperation
    expected_answer_type: str | None = None
    target_panel_id: str | None = None
    reference_panel_id: str | None = None
    target_series_id: str | None = None
    secondary_series_id: str | None = None
    reference_series_id: str | None = None
    x_query: float | int | str | None = None
    threshold: float | None = None
    comparison: str = "ge"
    reference_agg: str = "argmax"
    start_node_id: str | None = None
    target_node_id: str | None = None
    target_edge_id: str | None = None
    exact_hops: int | None = None
    apply_negation: bool = True
    unit: str | None = None
    abs_tol: float = 0.0
    rel_tol: float = 0.02
    choices: list[str] | dict[str, str] | None = None
    conditions: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_query(self) -> QuerySpec:
        if self.expected_answer_type is not None and self.expected_answer_type not in {
            "numeric",
            "discrete",
        }:
            raise ValueError(
                "QuerySpec.expected_answer_type must be 'numeric', 'discrete', or None."
            )
        if self.comparison not in {"ge", "gt", "le", "lt", "eq"}:
            raise ValueError(
                f"Invalid comparison '{self.comparison}'. Expected one of ge, gt, le, lt, eq."
            )
        if self.exact_hops is not None and self.exact_hops < 0:
            raise ValueError("QuerySpec.exact_hops must be non-negative.")
        if self.abs_tol < 0 or self.rel_tol < 0:
            raise ValueError("Tolerances abs_tol and rel_tol must be non-negative.")
        return self


class SceneGraph(BaseModel):
    """Root deterministic scene representation shared by renderer and ground truth."""

    schema_version: str = "1.0"
    task_id: str
    seed: int
    axis: AxisId
    tier: DifficultyTier
    condition: EvalCondition = EvalCondition.REAL
    twin_of_hash: str | None = None
    panels: list[PanelSpec] = Field(default_factory=list)
    graph: DirectedGraphSpec | None = None
    query: QuerySpec
    visual_config: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_scene(self) -> SceneGraph:
        if not self.task_id.strip():
            raise ValueError("SceneGraph.task_id must be a non-empty string.")

        if self.axis in {
            AxisId.COUNTER_PRIOR_LEGEND,
            AxisId.MULTI_PANEL_CROSS_REF,
            AxisId.DENSE_OVERLAP_GRID,
            AxisId.NON_TEXTUAL_INFERENCE,
        }:
            if not self.panels:
                raise ValueError(
                    f"Axis {self.axis.name} requires at least one panel in SceneGraph.panels."
                )
        if self.axis == AxisId.MULTI_PANEL_CROSS_REF and len(self.panels) < 2:
            raise ValueError(
                "Axis MULTI_PANEL_CROSS_REF requires at least two panels."
            )
        if self.axis == AxisId.DIRECTED_GRAPH_TRACING and self.graph is None:
            raise ValueError(
                "Axis DIRECTED_GRAPH_TRACING requires SceneGraph.graph to be populated."
            )

        panel_map: dict[str, PanelSpec] = {}
        for panel in self.panels:
            if panel.panel_id in panel_map:
                raise ValueError(f"Duplicate panel_id '{panel.panel_id}' in SceneGraph.")
            panel_map[panel.panel_id] = panel

        q = self.query
        if q.target_panel_id is not None and q.target_panel_id not in panel_map:
            raise ValueError(
                f"QuerySpec.target_panel_id '{q.target_panel_id}' not found in panels."
            )
        if q.reference_panel_id is not None and q.reference_panel_id not in panel_map:
            raise ValueError(
                f"QuerySpec.reference_panel_id '{q.reference_panel_id}' not found in panels."
            )

        target_panel = (
            panel_map[q.target_panel_id]
            if q.target_panel_id is not None
            else (self.panels[0] if self.panels else None)
        )
        ref_panel = (
            panel_map[q.reference_panel_id]
            if q.reference_panel_id is not None
            else target_panel
        )

        if target_panel is not None:
            target_series_ids = {s.series_id for s in target_panel.series}
            if q.target_series_id is not None and q.target_series_id not in target_series_ids:
                raise ValueError(
                    f"QuerySpec.target_series_id '{q.target_series_id}' not found in "
                    f"panel '{target_panel.panel_id}'."
                )
            if (
                q.secondary_series_id is not None
                and q.secondary_series_id not in target_series_ids
            ):
                raise ValueError(
                    f"QuerySpec.secondary_series_id '{q.secondary_series_id}' not found in "
                    f"panel '{target_panel.panel_id}'."
                )
        elif q.target_series_id is not None or q.secondary_series_id is not None:
            raise ValueError(
                "QuerySpec specifies series IDs but SceneGraph contains no panels."
            )

        if q.reference_series_id is not None:
            if ref_panel is None:
                raise ValueError(
                    "QuerySpec.reference_series_id specified but no reference panel exists."
                )
            ref_series_ids = {s.series_id for s in ref_panel.series}
            if q.reference_series_id not in ref_series_ids:
                raise ValueError(
                    f"QuerySpec.reference_series_id '{q.reference_series_id}' not found in "
                    f"panel '{ref_panel.panel_id}'."
                )

        if self.graph is not None:
            node_ids = {n.node_id for n in self.graph.nodes}
            edge_ids = {e.edge_id for e in self.graph.edges}
            if q.start_node_id is not None and q.start_node_id not in node_ids:
                raise ValueError(
                    f"QuerySpec.start_node_id '{q.start_node_id}' not found in graph nodes."
                )
            if q.target_node_id is not None and q.target_node_id not in node_ids:
                raise ValueError(
                    f"QuerySpec.target_node_id '{q.target_node_id}' not found in graph nodes."
                )
            if q.target_edge_id is not None and q.target_edge_id not in edge_ids:
                raise ValueError(
                    f"QuerySpec.target_edge_id '{q.target_edge_id}' not found in graph edges."
                )
        elif any(
            v is not None
            for v in (q.start_node_id, q.target_node_id, q.target_edge_id)
        ):
            raise ValueError(
                "QuerySpec references graph nodes/edges but SceneGraph.graph is None."
            )

        return self

    def to_dict(self, exclude_twin_hash: bool = False) -> dict[str, Any]:
        """Convert this SceneGraph to a JSON-compatible dictionary."""
        return scene_graph_to_dict(self, exclude_twin_hash=exclude_twin_hash)

    def to_json(self) -> str:
        """Serialize this SceneGraph to a deterministic JSON string."""
        return scene_graph_to_json(self)

    @classmethod
    def from_json(cls, raw_json: str) -> SceneGraph:
        """Deserialize a SceneGraph from a JSON string."""
        return scene_graph_from_json(raw_json)

    def compute_hash(self) -> str:
        """Compute deterministic SHA-256 hash of canonical scene content."""
        return compute_scene_graph_hash(self)


def scene_graph_to_dict(
    scene: SceneGraph,
    exclude_twin_hash: bool = False,
) -> dict[str, Any]:
    """Convert a SceneGraph into a JSON-compatible dictionary without mutating it."""
    exclude = {"twin_of_hash"} if exclude_twin_hash else set()
    return scene.model_dump(mode="json", exclude=exclude)


def scene_graph_to_json(scene: SceneGraph) -> str:
    """Serialize a SceneGraph to canonical JSON with sorted keys."""
    payload = scene_graph_to_dict(scene, exclude_twin_hash=False)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def scene_graph_from_json(raw_json: str) -> SceneGraph:
    """Deserialize and validate a SceneGraph from JSON text."""
    return SceneGraph.model_validate_json(raw_json)


def save_scene_graph(scene: SceneGraph, path: Path | str) -> None:
    """Save a SceneGraph as canonical JSON to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(scene_graph_to_json(scene), encoding="utf-8")


def load_scene_graph(path: Path | str) -> SceneGraph:
    """Load and validate a SceneGraph from a JSON file on disk."""
    in_path = Path(path)
    return scene_graph_from_json(in_path.read_text(encoding="utf-8"))


def compute_scene_graph_hash(scene: SceneGraph) -> str:
    """Compute a deterministic SHA-256 hash over canonical SceneGraph data.

    Excludes `twin_of_hash` so counterfactual twin linkage metadata does not
    alter the scene's own content hash.
    """
    payload = scene_graph_to_dict(scene, exclude_twin_hash=True)
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_networkx_graph(
    graph_spec: DirectedGraphSpec,
    include_inactive: bool = False,
    include_forbidden: bool = False,
    apply_negation: bool = True,
) -> nx.DiGraph:
    """Construct a deterministic NetworkX DiGraph from a DirectedGraphSpec.

    Preserves node and edge metadata while filtering inactive and forbidden/negated
    elements according to the provided flags.
    """
    g = nx.DiGraph()
    excluded_nodes = set(graph_spec.excluded_node_ids) if apply_negation else set()
    excluded_edges = set(graph_spec.excluded_edge_ids) if apply_negation else set()
    excluded_colors = (
        {c.casefold() for c in graph_spec.excluded_color_names}
        if apply_negation
        else set()
    )
    excluded_styles = (
        {s.casefold() for s in graph_spec.excluded_styles}
        if apply_negation
        else set()
    )

    for node in graph_spec.nodes:
        if node.node_id in excluded_nodes:
            continue
        attrs = dict(node.metadata)
        attrs.update(
            {
                "label": node.label,
                "pos": node.pos,
                "is_terminal": node.is_terminal,
                "tag": node.tag,
            }
        )
        g.add_node(node.node_id, **attrs)

    for edge in graph_spec.edges:
        if not include_inactive and not edge.is_active:
            continue
        if not include_forbidden and edge.is_forbidden:
            continue
        if edge.source in excluded_nodes or edge.target in excluded_nodes:
            continue
        if apply_negation:
            if edge.edge_id in excluded_edges:
                continue
            if edge.color_name and edge.color_name.casefold() in excluded_colors:
                continue
            if edge.style and edge.style.casefold() in excluded_styles:
                continue

        attrs = dict(edge.metadata)
        attrs.update(
            {
                "edge_id": edge.edge_id,
                "weight": edge.weight,
                "label": edge.label,
                "color_name": edge.color_name,
                "style": edge.style,
                "is_active": edge.is_active,
                "is_forbidden": edge.is_forbidden,
            }
        )
        g.add_edge(edge.source, edge.target, **attrs)

    return g
