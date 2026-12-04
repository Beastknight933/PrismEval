"""Unit tests for factory.scene_graph models, validation, hashing, serialization, and NetworkX."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from factory.scene_graph import (
    AxisId,
    ChartType,
    DifficultyTier,
    DirectedGraphSpec,
    EvalCondition,
    GraphEdgeSpec,
    GraphNodeSpec,
    PanelSpec,
    QueryOperation,
    QuerySpec,
    SceneGraph,
    SeriesSpec,
    build_networkx_graph,
    compute_scene_graph_hash,
    load_scene_graph,
    save_scene_graph,
    scene_graph_from_json,
    scene_graph_to_dict,
    scene_graph_to_json,
)


def _make_chart_scene(
    axis: AxisId = AxisId.COUNTER_PRIOR_LEGEND,
    visual_config: dict | None = None,
    twin_of_hash: str | None = None,
) -> SceneGraph:
    return SceneGraph(
        task_id="ax1_001",
        seed=42,
        axis=axis,
        tier=DifficultyTier.TIER_1,
        condition=EvalCondition.TWIN if twin_of_hash else EvalCondition.REAL,
        twin_of_hash=twin_of_hash,
        panels=[
            PanelSpec(
                panel_id="p1",
                title="Main Chart",
                chart_type=ChartType.LINE,
                unit="USD",
                series=[
                    SeriesSpec(
                        series_id="s1",
                        label="Growth",
                        color_name="red",
                        color_hex="#D62728",
                        prior_expected_label="Deficit",
                        x_values=[1, 2, 3],
                        y_values=[10.0, 25.0, 40.0],
                    ),
                    SeriesSpec(
                        series_id="s2",
                        label="Deficit",
                        color_name="green",
                        color_hex="#2CA02C",
                        prior_expected_label="Growth",
                        x_values=[1, 2, 3],
                        y_values=[5.0, 15.0, 20.0],
                    ),
                ],
            )
        ],
        query=QuerySpec(
            operation=QueryOperation.VALUE_AT_X,
            target_panel_id="p1",
            target_series_id="s1",
            x_query=2,
        ),
        visual_config=visual_config if visual_config is not None else {"dpi": 150, "palette": "cb"},
    )


def _make_graph_scene() -> SceneGraph:
    return SceneGraph(
        task_id="ax5_001",
        seed=9,
        axis=AxisId.DIRECTED_GRAPH_TRACING,
        tier=DifficultyTier.TIER_2,
        graph=DirectedGraphSpec(
            nodes=[
                GraphNodeSpec(node_id="N0", label="Start", pos=(0.0, 0.0)),
                GraphNodeSpec(node_id="N1", label="Mid", pos=(1.0, 0.5), tag="relay"),
                GraphNodeSpec(node_id="N2", label="End", pos=(2.0, 0.0), is_terminal=True),
                GraphNodeSpec(node_id="N3", label="Blocked", pos=(1.0, -0.5)),
            ],
            edges=[
                GraphEdgeSpec(
                    edge_id="e1",
                    source="N0",
                    target="N1",
                    weight=2.0,
                    color_name="blue",
                    style="solid",
                    is_active=True,
                ),
                GraphEdgeSpec(
                    edge_id="e2",
                    source="N1",
                    target="N2",
                    weight=3.0,
                    color_name="blue",
                    style="solid",
                    is_active=True,
                ),
                GraphEdgeSpec(
                    edge_id="e3",
                    source="N0",
                    target="N2",
                    weight=1.0,
                    color_name="red",
                    style="dashed",
                    is_active=True,
                    is_forbidden=True,
                ),
                GraphEdgeSpec(
                    edge_id="e4",
                    source="N0",
                    target="N3",
                    weight=1.0,
                    is_active=False,
                ),
            ],
            excluded_color_names=["red"],
        ),
        query=QuerySpec(
            operation=QueryOperation.REACHABLE_AFTER_K_HOPS,
            start_node_id="N0",
            target_node_id="N2",
            exact_hops=2,
        ),
    )


def test_valid_scene_construction():
    chart = _make_chart_scene()
    graph_scene = _make_graph_scene()
    assert chart.axis == AxisId.COUNTER_PRIOR_LEGEND
    assert len(chart.panels) == 1
    assert graph_scene.axis == AxisId.DIRECTED_GRAPH_TRACING
    assert graph_scene.graph is not None


def test_axis_validation_rules():
    # Axis 1 requires at least one panel
    with pytest.raises(ValidationError, match="requires at least one panel"):
        SceneGraph(
            task_id="bad_ax1",
            seed=1,
            axis=AxisId.COUNTER_PRIOR_LEGEND,
            tier=DifficultyTier.TIER_1,
            panels=[],
            query=QuerySpec(operation=QueryOperation.VALUE_AT_X, x_query=1),
        )

    # Axis 2 requires at least two panels
    with pytest.raises(ValidationError, match="requires at least two panels"):
        _make_chart_scene(axis=AxisId.MULTI_PANEL_CROSS_REF)

    # Axis 5 requires a directed graph
    with pytest.raises(ValidationError, match="requires SceneGraph.graph"):
        SceneGraph(
            task_id="bad_ax5",
            seed=1,
            axis=AxisId.DIRECTED_GRAPH_TRACING,
            tier=DifficultyTier.TIER_1,
            graph=None,
            query=QuerySpec(operation=QueryOperation.CAN_REACH),
        )


def test_duplicate_ids_rejected():
    # Duplicate series_id inside panel
    with pytest.raises(ValidationError, match="Duplicate series_id"):
        PanelSpec(
            panel_id="p1",
            series=[
                SeriesSpec(series_id="dup", label="A", x_values=[1], y_values=[2.0]),
                SeriesSpec(series_id="dup", label="B", x_values=[1], y_values=[3.0]),
            ],
        )

    # Duplicate panel_id
    p = PanelSpec(
        panel_id="p1",
        series=[SeriesSpec(series_id="s1", label="A", x_values=[1], y_values=[2.0])],
    )
    with pytest.raises(ValidationError, match="Duplicate panel_id"):
        SceneGraph(
            task_id="dup_panel",
            seed=1,
            axis=AxisId.MULTI_PANEL_CROSS_REF,
            tier=DifficultyTier.TIER_1,
            panels=[p, p],
            query=QuerySpec(operation=QueryOperation.VALUE_AT_X, target_panel_id="p1", target_series_id="s1"),
        )

    # Duplicate node_id and edge_id
    with pytest.raises(ValidationError, match="Duplicate graph node_id"):
        DirectedGraphSpec(
            nodes=[
                GraphNodeSpec(node_id="N0", label="A"),
                GraphNodeSpec(node_id="N0", label="B"),
            ]
        )
    with pytest.raises(ValidationError, match="Duplicate graph edge_id"):
        DirectedGraphSpec(
            nodes=[
                GraphNodeSpec(node_id="N0", label="A"),
                GraphNodeSpec(node_id="N1", label="B"),
            ],
            edges=[
                GraphEdgeSpec(edge_id="e1", source="N0", target="N1"),
                GraphEdgeSpec(edge_id="e1", source="N1", target="N0"),
            ],
        )


def test_invalid_edge_endpoints_and_mismatched_xy():
    with pytest.raises(ValidationError, match="unknown target node"):
        DirectedGraphSpec(
            nodes=[GraphNodeSpec(node_id="N0", label="Start")],
            edges=[GraphEdgeSpec(edge_id="e1", source="N0", target="MISSING")],
        )

    with pytest.raises(ValidationError, match="mismatched x_values"):
        SeriesSpec(series_id="s1", label="A", x_values=[1, 2, 3], y_values=[1.0, 2.0])


def test_invalid_query_targets_rejected():
    with pytest.raises(ValidationError, match="target_panel_id"):
        SceneGraph(
            task_id="bad_q_panel",
            seed=1,
            axis=AxisId.COUNTER_PRIOR_LEGEND,
            tier=DifficultyTier.TIER_1,
            panels=_make_chart_scene().panels,
            query=QuerySpec(operation=QueryOperation.VALUE_AT_X, target_panel_id="missing_p"),
        )

    with pytest.raises(ValidationError, match="target_series_id"):
        SceneGraph(
            task_id="bad_q_series",
            seed=1,
            axis=AxisId.COUNTER_PRIOR_LEGEND,
            tier=DifficultyTier.TIER_1,
            panels=_make_chart_scene().panels,
            query=QuerySpec(
                operation=QueryOperation.VALUE_AT_X,
                target_panel_id="p1",
                target_series_id="missing_s",
            ),
        )

    graph_base = _make_graph_scene()
    with pytest.raises(ValidationError, match="start_node_id"):
        SceneGraph(
            task_id="bad_q_node",
            seed=1,
            axis=AxisId.DIRECTED_GRAPH_TRACING,
            tier=DifficultyTier.TIER_1,
            graph=graph_base.graph,
            query=QuerySpec(
                operation=QueryOperation.CAN_REACH,
                start_node_id="MISSING_NODE",
                target_node_id="N2",
            ),
        )


def test_json_serialization_and_save_load_roundtrip(tmp_path: Path):
    scene = _make_chart_scene()
    as_dict = scene_graph_to_dict(scene)
    assert as_dict["task_id"] == "ax1_001"

    raw = scene_graph_to_json(scene)
    restored = scene_graph_from_json(raw)
    assert restored == scene
    assert restored.compute_hash() == scene.compute_hash()

    out_file = tmp_path / "scene.json"
    save_scene_graph(scene, out_file)
    loaded = load_scene_graph(out_file)
    assert loaded == scene


def test_hash_stability_dict_order_and_twin_exclusion():
    s1 = _make_chart_scene(visual_config={"a": 1, "b": {"x": 10, "y": 20}})
    s2 = _make_chart_scene(visual_config={"b": {"y": 20, "x": 10}, "a": 1})

    h1 = compute_scene_graph_hash(s1)
    h2 = compute_scene_graph_hash(s2)
    assert len(h1) == 64
    assert h1 == h2
    assert h1 == s1.compute_hash()

    # twin_of_hash must not alter the scene's own hash when condition is identical
    s3 = _make_chart_scene(
        visual_config={"a": 1, "b": {"x": 10, "y": 20}},
        twin_of_hash=None,
    )
    s3_with_twin_ref = s3.model_copy(update={"twin_of_hash": "abc123"})
    assert compute_scene_graph_hash(s3) == compute_scene_graph_hash(s3_with_twin_ref)
    assert s3.twin_of_hash is None  # verify original was not mutated


def test_networkx_graph_construction_and_filtering():
    scene = _make_graph_scene()
    assert scene.graph is not None

    # Default: excludes forbidden (e3) and inactive (e4)
    g_valid = build_networkx_graph(scene.graph)
    assert g_valid.is_directed()
    assert set(g_valid.nodes) == {"N0", "N1", "N2", "N3"}
    assert g_valid.nodes["N1"]["tag"] == "relay"
    assert g_valid.has_edge("N0", "N1")
    assert g_valid.has_edge("N1", "N2")
    assert g_valid["N0"]["N1"]["weight"] == 2.0
    assert not g_valid.has_edge("N0", "N2")
    assert not g_valid.has_edge("N0", "N3")

    # Include forbidden / disable negation
    g_with_forbidden = build_networkx_graph(
        scene.graph, include_forbidden=True, apply_negation=False
    )
    assert g_with_forbidden.has_edge("N0", "N2")
    assert not g_with_forbidden.has_edge("N0", "N3")

    # Include inactive
    g_all = build_networkx_graph(
        scene.graph, include_inactive=True, include_forbidden=True, apply_negation=False
    )
    assert g_all.has_edge("N0", "N3")
