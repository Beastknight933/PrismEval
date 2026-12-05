"""Unit and integration tests for factory.ground_truth across all five axes."""

from __future__ import annotations

import pytest

from factory.ground_truth import (
    AnswerType,
    Distractor,
    DistractorCause,
    EvalCase,
    GroundTruthResult,
    _finalize_distractors,
    build_eval_case_from_scene,
    solve_scene_ground_truth,
    verify_twin_contrast,
)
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
)


def _axis1_scene(condition: EvalCondition = EvalCondition.REAL, twin_of_hash: str | None = None) -> SceneGraph:
    # Counter-prior: Growth is colored red (expected Deficit), Deficit is colored green (expected Growth)
    y_growth = [20.0, 55.0, 70.0] if condition == EvalCondition.REAL else [10.0, 25.0, 35.0]
    y_deficit = [15.0, 30.0, 45.0] if condition == EvalCondition.REAL else [25.0, 60.0, 80.0]
    return SceneGraph(
        task_id="ax1_t1_001",
        seed=7,
        axis=AxisId.COUNTER_PRIOR_LEGEND,
        tier=DifficultyTier.TIER_1,
        condition=condition,
        twin_of_hash=twin_of_hash,
        panels=[
            PanelSpec(
                panel_id="main",
                chart_type=ChartType.LINE,
                unit="%",
                series=[
                    SeriesSpec(
                        series_id="s_growth",
                        label="Growth",
                        color_name="red",
                        color_hex="#D62728",
                        prior_expected_label="Deficit",
                        x_values=[1, 2, 3],
                        y_values=y_growth,
                    ),
                    SeriesSpec(
                        series_id="s_deficit",
                        label="Deficit",
                        color_name="green",
                        color_hex="#2CA02C",
                        prior_expected_label="Growth",
                        x_values=[1, 2, 3],
                        y_values=y_deficit,
                    ),
                ],
            )
        ],
        query=QuerySpec(
            operation=QueryOperation.FIRST_TO_THRESHOLD,
            target_panel_id="main",
            threshold=50.0,
        ),
    )


def test_axis1_semantic_legend_resolution_and_prior_color():
    # Discrete FIRST_TO_THRESHOLD
    scene = _axis1_scene()
    res = solve_scene_ground_truth(scene)
    assert res.answer_type == AnswerType.DISCRETE
    assert res.ground_truth == "Growth"
    assert res.prior_answer == "Deficit"
    causes = [d.cause for d in res.distractors]
    assert DistractorCause.PRIOR_COLOR in causes

    # Numeric VALUE_AT_X ignoring color conventions
    num_scene = SceneGraph(
        task_id="ax1_num",
        seed=7,
        axis=AxisId.COUNTER_PRIOR_LEGEND,
        tier=DifficultyTier.TIER_2,
        panels=scene.panels,
        query=QuerySpec(
            operation=QueryOperation.VALUE_AT_X,
            target_panel_id="main",
            target_series_id="s_growth",
            x_query=2,
        ),
    )
    num_res = solve_scene_ground_truth(num_scene)
    assert num_res.answer_type == AnswerType.NUMERIC
    assert num_res.ground_truth == 55.0
    assert num_res.prior_answer == 30.0
    assert [d.cause for d in num_res.distractors] == [DistractorCause.PRIOR_COLOR]


def test_axis2_multi_panel_cross_reference():
    scene = SceneGraph(
        task_id="ax2_t2_001",
        seed=11,
        axis=AxisId.MULTI_PANEL_CROSS_REF,
        tier=DifficultyTier.TIER_2,
        panels=[
            PanelSpec(
                panel_id="panel_a",
                title="CPU Load",
                chart_type=ChartType.BAR,
                unit="%",
                series=[
                    SeriesSpec(
                        series_id="cpu",
                        label="CPU",
                        x_values=["Mon", "Tue", "Wed"],
                        y_values=[40.0, 92.0, 55.0],
                    )
                ],
            ),
            PanelSpec(
                panel_id="panel_b",
                title="Latency",
                chart_type=ChartType.LINE,
                unit="ms",
                series=[
                    SeriesSpec(
                        series_id="latency",
                        label="Latency",
                        x_values=["Mon", "Tue", "Wed"],
                        y_values=[18.0, 64.0, 22.0],
                    )
                ],
            ),
        ],
        query=QuerySpec(
            operation=QueryOperation.CROSS_PANEL_LOOKUP,
            reference_panel_id="panel_a",
            reference_series_id="cpu",
            reference_agg="argmax",
            target_panel_id="panel_b",
            target_series_id="latency",
        ),
    )
    res = solve_scene_ground_truth(scene)
    assert res.ground_truth == 64.0
    assert res.unit == "ms"
    causes = {d.cause for d in res.distractors}
    assert DistractorCause.WRONG_PANEL in causes
    assert DistractorCause.NEIGHBOR_X in causes
    wrong_vals = {d.value for d in res.distractors if d.cause == DistractorCause.WRONG_PANEL}
    assert 92.0 in wrong_vals


def test_axis3_dense_overlap_grid_localization():
    scene = SceneGraph(
        task_id="ax3_t2_001",
        seed=21,
        axis=AxisId.DENSE_OVERLAP_GRID,
        tier=DifficultyTier.TIER_2,
        panels=[
            PanelSpec(
                panel_id="dense",
                chart_type=ChartType.LINE,
                unit="units",
                series=[
                    SeriesSpec(
                        series_id="s_a",
                        label="Alpha",
                        x_values=[1, 2, 3],
                        y_values=[30.0, 50.0, 70.0],
                    ),
                    SeriesSpec(
                        series_id="s_b",
                        label="Beta",
                        x_values=[1, 2, 3],
                        y_values=[31.0, 52.0, 65.0],
                    ),
                    SeriesSpec(
                        series_id="s_c",
                        label="Gamma",
                        x_values=[1, 2, 3],
                        y_values=[10.0, 12.0, 14.0],
                    ),
                ],
            )
        ],
        query=QuerySpec(
            operation=QueryOperation.VALUE_AT_X,
            target_panel_id="dense",
            target_series_id="s_a",
            x_query=2,
        ),
    )
    res = solve_scene_ground_truth(scene)
    assert res.ground_truth == 50.0
    causes = [d.cause for d in res.distractors]
    assert DistractorCause.NEIGHBOR in causes
    assert DistractorCause.NEIGHBOR_X in causes
    # Closest overlapping series at x=2 is Beta (52.0) before Gamma (12.0)
    neighbor_vals = [d.value for d in res.distractors if d.cause == DistractorCause.NEIGHBOR]
    assert neighbor_vals[0] == 52.0


def test_axis4_non_textual_multi_step_inference():
    panel = PanelSpec(
        panel_id="inf",
        chart_type=ChartType.LINE,
        show_data_labels=False,
        series=[
            SeriesSpec(series_id="A", label="A", x_values=[1, 2, 3], y_values=[20.0, 80.0, 40.0]),
            SeriesSpec(series_id="B", label="B", x_values=[1, 2, 3], y_values=[10.0, 55.0, 30.0]),
        ],
    )
    # Peak difference: A peaks at x=2 (80), B at x=2 is 55 -> 25.0
    diff_scene = SceneGraph(
        task_id="ax4_diff",
        seed=5,
        axis=AxisId.NON_TEXTUAL_INFERENCE,
        tier=DifficultyTier.TIER_2,
        panels=[panel],
        query=QuerySpec(
            operation=QueryOperation.PEAK_DIFFERENCE,
            target_panel_id="inf",
            target_series_id="A",
            secondary_series_id="B",
        ),
    )
    res = solve_scene_ground_truth(diff_scene)
    assert res.ground_truth == 25.0
    single_vals = {
        d.value for d in res.distractors if d.cause == DistractorCause.SINGLE_READING
    }
    assert {80.0, 55.0}.issubset(single_vals)

    # Average at x=2 across A and B -> (80 + 55) / 2 = 67.5
    avg_scene = SceneGraph(
        task_id="ax4_avg",
        seed=5,
        axis=AxisId.NON_TEXTUAL_INFERENCE,
        tier=DifficultyTier.TIER_1,
        panels=[panel],
        query=QuerySpec(
            operation=QueryOperation.AVERAGE,
            target_panel_id="inf",
            target_series_id="A",
            secondary_series_id="B",
            x_query=2,
        ),
    )
    assert solve_scene_ground_truth(avg_scene).ground_truth == 67.5

    # Count points in A >= 40 -> 2
    cnt_scene = SceneGraph(
        task_id="ax4_cnt",
        seed=5,
        axis=AxisId.NON_TEXTUAL_INFERENCE,
        tier=DifficultyTier.TIER_1,
        panels=[panel],
        query=QuerySpec(
            operation=QueryOperation.COUNT,
            target_panel_id="inf",
            target_series_id="A",
            threshold=40.0,
            comparison="ge",
        ),
    )
    assert solve_scene_ground_truth(cnt_scene).ground_truth == 2.0


def test_axis5_directed_graph_tracing_and_distractors():
    graph = DirectedGraphSpec(
        nodes=[
            GraphNodeSpec(node_id="S", label="Start"),
            GraphNodeSpec(node_id="A", label="A"),
            GraphNodeSpec(node_id="B", label="B"),
            GraphNodeSpec(node_id="T", label="Target", is_terminal=True),
            GraphNodeSpec(node_id="D", label="DeadEnd", is_terminal=True),
        ],
        edges=[
            GraphEdgeSpec(edge_id="e1", source="S", target="A", weight=2.0),
            GraphEdgeSpec(edge_id="e2", source="A", target="B", weight=2.0),
            GraphEdgeSpec(edge_id="e3", source="B", target="T", weight=2.0),
            # Forbidden shortcut S -> T (only 1 hop)
            GraphEdgeSpec(
                edge_id="e_forb",
                source="S",
                target="T",
                weight=1.0,
                color_name="red",
                is_forbidden=True,
            ),
            # Dead-end branch S -> D
            GraphEdgeSpec(edge_id="e_dead", source="S", target="D", weight=1.0),
            # Inactive edge A -> T
            GraphEdgeSpec(edge_id="e_inact", source="A", target="T", is_active=False),
        ],
        excluded_color_names=["red"],
    )

    # Shortest hops from S to T respecting forbidden/inactive edges is 3 (S->A->B->T)
    hop_scene = SceneGraph(
        task_id="ax5_hops",
        seed=3,
        axis=AxisId.DIRECTED_GRAPH_TRACING,
        tier=DifficultyTier.TIER_2,
        graph=graph,
        query=QuerySpec(
            operation=QueryOperation.SHORTEST_PATH_HOPS,
            start_node_id="S",
            target_node_id="T",
            abs_tol=0.0,
            rel_tol=0.0,
        ),
    )
    hop_res = solve_scene_ground_truth(hop_scene)
    assert hop_res.ground_truth == 3
    causes = {d.cause for d in hop_res.distractors}
    assert DistractorCause.OFF_BY_ONE_HOP in causes
    assert DistractorCause.IGNORED_NEGATION in causes
    assert DistractorCause.DEAD_END in causes
    ignored = [d.value for d in hop_res.distractors if d.cause == DistractorCause.IGNORED_NEGATION]
    assert ignored == [1]

    # Exact 2-hop reachability from S -> {"B"} (not D which is 1 hop, not T via forbidden edge)
    k_hop_scene = SceneGraph(
        task_id="ax5_khop",
        seed=3,
        axis=AxisId.DIRECTED_GRAPH_TRACING,
        tier=DifficultyTier.TIER_3,
        graph=graph,
        query=QuerySpec(
            operation=QueryOperation.REACHABLE_AFTER_K_HOPS,
            start_node_id="S",
            exact_hops=2,
        ),
    )
    k_res = solve_scene_ground_truth(k_hop_scene)
    assert k_res.ground_truth == "B"
    k_causes = {d.cause for d in k_res.distractors}
    assert DistractorCause.OFF_BY_ONE_HOP in k_causes
    assert DistractorCause.DEAD_END in k_causes


def test_distractor_deduplication_and_truth_removal():
    cands = [
        Distractor(value=100.5, cause=DistractorCause.NEIGHBOR),  # within 2% of 100.0 -> removed
        Distractor(value=50.0, cause=DistractorCause.WRONG_PANEL),
        Distractor(value=50.0, cause=DistractorCause.NEIGHBOR_X),  # duplicate -> dropped
        Distractor(value=75.0, cause=DistractorCause.NEIGHBOR_X),
    ]
    cleaned = _finalize_distractors(
        ground_truth=100.0,
        answer_type=AnswerType.NUMERIC,
        candidates=cands,
        abs_tol=0.0,
        rel_tol=0.02,
    )
    assert [(d.value, d.cause) for d in cleaned] == [
        (50.0, DistractorCause.WRONG_PANEL),
        (75.0, DistractorCause.NEIGHBOR_X),
    ]


def test_determinism_evalcase_integration_and_twin_verification():
    real_scene = _axis1_scene(condition=EvalCondition.REAL)
    res1 = solve_scene_ground_truth(real_scene)
    res2 = solve_scene_ground_truth(real_scene)
    assert res1 == res2

    eval_case = build_eval_case_from_scene(
        scene=real_scene,
        question="Which series reaches 50 first?",
        image_path="outputs/ax1_real.png",
    )
    assert isinstance(eval_case, EvalCase)
    assert eval_case.task_id == "ax1_t1_001"
    assert eval_case.ground_truth == "Growth"
    assert eval_case.scene_graph_hash == real_scene.compute_hash()
    assert eval_case.prior_answer == "Deficit"

    # Valid twin changes answer from Growth -> Deficit
    twin_scene = _axis1_scene(
        condition=EvalCondition.TWIN,
        twin_of_hash=real_scene.compute_hash(),
    )
    contrast = verify_twin_contrast(real_scene, twin_scene, require_answer_change=True)
    assert contrast.is_valid is True
    assert contrast.answer_changed is True
    assert contrast.real_answer == "Growth"
    assert contrast.twin_answer == "Deficit"

    # Wrong twin_of_hash fails verification
    bad_hash_twin = twin_scene.model_copy(update={"twin_of_hash": "deadbeef"})
    bad_res = verify_twin_contrast(real_scene, bad_hash_twin, require_answer_change=True)
    assert bad_res.is_valid is False
    with pytest.raises(ValueError, match="Twin hash mismatch"):
        verify_twin_contrast(real_scene, bad_hash_twin, raise_on_error=True)

    # Unchanged answer fails when require_answer_change=True, passes when False
    same_ans_twin = SceneGraph(
        task_id=real_scene.task_id,
        seed=real_scene.seed,
        axis=real_scene.axis,
        tier=real_scene.tier,
        condition=EvalCondition.TWIN,
        twin_of_hash=real_scene.compute_hash(),
        panels=[
            PanelSpec(
                panel_id="main",
                chart_type=ChartType.LINE,
                unit="%",
                series=[
                    SeriesSpec(
                        series_id="s_growth",
                        label="Growth",
                        color_name="blue",
                        color_hex="#1F77B4",
                        prior_expected_label="Deficit",
                        x_values=[1, 2, 3],
                        y_values=[20.0, 55.0, 70.0],
                    ),
                    SeriesSpec(
                        series_id="s_deficit",
                        label="Deficit",
                        color_name="orange",
                        color_hex="#FF7F0E",
                        prior_expected_label="Growth",
                        x_values=[1, 2, 3],
                        y_values=[15.0, 30.0, 45.0],
                    ),
                ],
            )
        ],
        query=real_scene.query,
    )
    assert verify_twin_contrast(real_scene, same_ans_twin, require_answer_change=True).is_valid is False
    assert verify_twin_contrast(real_scene, same_ans_twin, require_answer_change=False).is_valid is True


def test_duplicate_valued_distractors_preserve_distinct_causes_and_grading():
    from factory.eval_schemas import FailureType, NormalizedPrediction
    from factory.grader import grade_prediction

    # Numeric duplicate value across distinct causes vs repeated identical (value, cause)
    num_cands = [
        Distractor(value=1, cause=DistractorCause.IGNORED_NEGATION, label="Shortcut"),
        Distractor(value=1, cause=DistractorCause.DEAD_END, label="Dead end 1"),
        Distractor(value=1, cause=DistractorCause.DEAD_END, label="Dead end 2 (same cause dup)"),
        Distractor(value=3, cause=DistractorCause.DEAD_END, label="Truth equivalent"),
    ]
    cleaned_num = _finalize_distractors(
        ground_truth=3,
        answer_type=AnswerType.NUMERIC,
        candidates=num_cands,
        abs_tol=0.0,
        rel_tol=0.0,
        preserve_distinct_causes=True,
    )
    assert [(d.value, d.cause) for d in cleaned_num] == [
        (1, DistractorCause.IGNORED_NEGATION),
        (1, DistractorCause.DEAD_END),
    ]

    # Discrete duplicate value across distinct causes vs repeated identical (value, cause)
    disc_cands = [
        Distractor(value="D", cause=DistractorCause.OFF_BY_ONE_HOP),
        Distractor(value="D", cause=DistractorCause.DEAD_END),
        Distractor(value="d", cause=DistractorCause.DEAD_END),  # same canonical discrete + cause -> dropped
        Distractor(value="B", cause=DistractorCause.IGNORED_NEGATION),  # truth equivalent -> dropped
    ]
    cleaned_disc = _finalize_distractors(
        ground_truth="B",
        answer_type=AnswerType.DISCRETE,
        candidates=disc_cands,
        abs_tol=0.0,
        rel_tol=0.0,
        preserve_distinct_causes=True,
    )
    assert [(d.value, d.cause) for d in cleaned_disc] == [
        ("D", DistractorCause.OFF_BY_ONE_HOP),
        ("D", DistractorCause.DEAD_END),
    ]

    # Axis 5 SHORTEST_PATH_WEIGHT with colliding forbidden and dead-end weights preserves both causes
    graph = DirectedGraphSpec(
        nodes=[
            GraphNodeSpec(node_id="S", label="Start"),
            GraphNodeSpec(node_id="A", label="A"),
            GraphNodeSpec(node_id="T", label="Target", is_terminal=True),
            GraphNodeSpec(node_id="D1", label="DeadEnd1", is_terminal=True),
            GraphNodeSpec(node_id="D2", label="DeadEnd2", is_terminal=True),
        ],
        edges=[
            GraphEdgeSpec(edge_id="e1", source="S", target="A", weight=3.0),
            GraphEdgeSpec(edge_id="e2", source="A", target="T", weight=4.0),
            GraphEdgeSpec(
                edge_id="e_forb",
                source="S",
                target="T",
                weight=2.0,
                color_name="red",
                is_forbidden=True,
            ),
            GraphEdgeSpec(edge_id="e_d1", source="S", target="D1", weight=2.0),
            GraphEdgeSpec(edge_id="e_d2", source="S", target="D2", weight=2.0),
        ],
        excluded_color_names=["red"],
    )
    w_scene = SceneGraph(
        task_id="ax5_weight_dup",
        seed=9,
        axis=AxisId.DIRECTED_GRAPH_TRACING,
        tier=DifficultyTier.TIER_2,
        graph=graph,
        query=QuerySpec(
            operation=QueryOperation.SHORTEST_PATH_WEIGHT,
            start_node_id="S",
            target_node_id="T",
            abs_tol=0.0,
            rel_tol=0.0,
        ),
    )
    w_res = solve_scene_ground_truth(w_scene)
    assert w_res.ground_truth == 7.0
    assert [(d.value, d.cause) for d in w_res.distractors] == [
        (2.0, DistractorCause.IGNORED_NEGATION),
        (2.0, DistractorCause.DEAD_END),
    ]

    # Grader deterministically classifies a colliding distractor value without errors
    ec = build_eval_case_from_scene(w_scene, question="Min weight?", image_path="img.png")
    ok, ftype, matched_cause = grade_prediction(
        ec,
        NormalizedPrediction(
            raw_reply='{"answer": 2.0, "confidence": 0.9}',
            parse_ok=True,
            normalized_answer=2.0,
            confidence=0.9,
        ),
    )
    assert ok is False
    assert ftype == FailureType.HOP_OR_NEGATION_ERROR
    assert matched_cause == DistractorCause.IGNORED_NEGATION
