"""Comprehensive tests for Task 2 (Variation Engine) and Task 1 Adapter boundary."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from pydantic import ValidationError

from factory.eval_schemas import (
    AnswerType,
    AxisId,
    DifficultyTier,
    Distractor,
    DistractorCause,
    EvalCase,
    EvalCondition,
)
from factory.task1_adapter import (
    PROVISIONAL_BANNER,
    VERIFIED_BANNER,
    GroundTruthResolution,
    ProvisionalSceneEnvelope,
    ProvisionalTask1Adapter,
    Task1Port,
    UnverifiedGroundTruthError,
)
from factory.variation_engine import (
    ALL_AXES,
    ALL_TIERS,
    ProvisionalTaskSpec,
    VariationEngine,
    VariationEngineConfig,
)


def test_default_suite_counts_all_5_axes_and_3_tiers():
    engine = VariationEngine()
    suite = engine.generate_suite()

    assert suite.total_cases == 180
    assert len(suite.tasks) == 180
    assert suite.provisional is False
    assert suite.benchmark_valid is True
    assert suite.integration_status == VERIFIED_BANNER

    assert set(suite.counts_by_axis.keys()) == {1, 2, 3, 4, 5}
    assert all(count == 36 for count in suite.counts_by_axis.values())

    assert set(suite.counts_by_tier.keys()) == {1, 2, 3}
    assert all(count == 60 for count in suite.counts_by_tier.values())

    assert len(suite.counts_by_axis_tier) == 15
    assert all(count == 12 for count in suite.counts_by_axis_tier.values())

    task_ids = [t.task_id for t in suite.tasks]
    spec_hashes = [t.spec_hash for t in suite.tasks]
    assert len(set(task_ids)) == 180
    assert len(set(spec_hashes)) == 180


@pytest.mark.parametrize("axis", ALL_AXES)
@pytest.mark.parametrize("tier", ALL_TIERS)
def test_every_axis_tier_cell_preserves_required_metadata(axis: AxisId, tier: DifficultyTier):
    engine = VariationEngine()
    cfg = VariationEngineConfig(axes=(axis,), tiers=(tier,), cases_per_cell=3)
    suite = engine.generate_suite(cfg)

    assert suite.total_cases == 3
    for idx, task in enumerate(suite.tasks, start=1):
        assert task.task_id == f"ax{axis.value}_t{tier.value}_{idx:03d}"
        assert task.axis == axis
        assert task.tier == tier
        assert isinstance(task.seed, int) and task.seed >= 0
        assert task.question.strip()
        assert task.answer_type in {AnswerType.NUMERIC, AnswerType.DISCRETE}
        assert task.structured_spec
        assert task.render_metadata
        assert task.render_metadata.get("axis_name") == axis.name
        assert task.expected_distractor_causes
        assert len(task.spec_hash) == 64

        if task.answer_type == AnswerType.DISCRETE:
            assert task.choices is not None and len(task.choices) >= 2
        else:
            assert task.rel_tol > 0.0

        # Non-textual inference must explicitly suppress direct value labels.
        if axis == AxisId.NON_TEXTUAL_INFERENCE:
            assert task.render_metadata.get("show_value_labels") is False
            assert task.structured_spec["panels"][0]["show_value_labels"] is False


def test_deterministic_reproducibility_and_seed_sensitivity():
    engine = VariationEngine()
    suite_a = engine.generate_suite(VariationEngineConfig(base_seed=12345))
    suite_b = engine.generate_suite(VariationEngineConfig(base_seed=12345))
    suite_c = engine.generate_suite(VariationEngineConfig(base_seed=99999))

    assert suite_a.model_dump_json() == suite_b.model_dump_json()
    assert suite_a.model_dump_json() != suite_c.model_dump_json()

    # Single-case generation matches suite output identically.
    single = engine.generate_case(
        axis=AxisId.DIRECTED_GRAPH_TRACING,
        tier=DifficultyTier.TIER_2,
        index=7,
        base_seed=12345,
    )
    match = next(
        t for t in suite_a.tasks if t.task_id == "ax5_t2_007"
    )
    assert single.model_dump_json() == match.model_dump_json()


def test_tier_monotonic_complexity_across_all_axes():
    engine = VariationEngine()
    suite = engine.generate_suite(VariationEngineConfig(cases_per_cell=2))
    by_cell = {(t.axis, t.tier): t for t in suite.tasks if t.case_index == 1}

    # Axis 1: series & points scale with tier
    assert (
        by_cell[(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_1)].render_metadata["n_series"]
        < by_cell[(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_2)].render_metadata["n_series"]
        < by_cell[(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_3)].render_metadata["n_series"]
    )
    # Axis 2: panels scale with tier
    assert (
        by_cell[(AxisId.MULTI_PANEL_CROSS_REF, DifficultyTier.TIER_1)].render_metadata["n_panels"]
        < by_cell[(AxisId.MULTI_PANEL_CROSS_REF, DifficultyTier.TIER_2)].render_metadata["n_panels"]
        < by_cell[(AxisId.MULTI_PANEL_CROSS_REF, DifficultyTier.TIER_3)].render_metadata["n_panels"]
    )
    # Axis 3: series & x density scale with tier
    assert (
        by_cell[(AxisId.DENSE_OVERLAP_GRID, DifficultyTier.TIER_1)].render_metadata["n_x"]
        < by_cell[(AxisId.DENSE_OVERLAP_GRID, DifficultyTier.TIER_2)].render_metadata["n_x"]
        < by_cell[(AxisId.DENSE_OVERLAP_GRID, DifficultyTier.TIER_3)].render_metadata["n_x"]
    )
    # Axis 4: categories & inference steps scale with tier
    assert (
        by_cell[(AxisId.NON_TEXTUAL_INFERENCE, DifficultyTier.TIER_1)].render_metadata["inference_steps"]
        < by_cell[(AxisId.NON_TEXTUAL_INFERENCE, DifficultyTier.TIER_2)].render_metadata["inference_steps"]
        < by_cell[(AxisId.NON_TEXTUAL_INFERENCE, DifficultyTier.TIER_3)].render_metadata["inference_steps"]
    )
    # Axis 5: nodes & target hops scale with tier
    assert (
        by_cell[(AxisId.DIRECTED_GRAPH_TRACING, DifficultyTier.TIER_1)].render_metadata["n_nodes"]
        < by_cell[(AxisId.DIRECTED_GRAPH_TRACING, DifficultyTier.TIER_2)].render_metadata["n_nodes"]
        < by_cell[(AxisId.DIRECTED_GRAPH_TRACING, DifficultyTier.TIER_3)].render_metadata["n_nodes"]
    )
    assert (
        by_cell[(AxisId.DIRECTED_GRAPH_TRACING, DifficultyTier.TIER_1)].render_metadata["target_hops"]
        < by_cell[(AxisId.DIRECTED_GRAPH_TRACING, DifficultyTier.TIER_2)].render_metadata["target_hops"]
        < by_cell[(AxisId.DIRECTED_GRAPH_TRACING, DifficultyTier.TIER_3)].render_metadata["target_hops"]
    )


def test_provisional_task1_adapter_blocks_benchmark_valid_claim():
    adapter = ProvisionalTask1Adapter()
    assert isinstance(adapter, Task1Port)
    assert adapter.is_provisional is True

    engine = VariationEngine(task1_adapter=adapter)
    spec = engine.generate_case(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_1, 1)

    assert isinstance(spec.scene_graph, ProvisionalSceneEnvelope)
    assert spec.scene_graph.is_provisional is True
    assert spec.verification_status == "unverified_provisional"
    assert spec.benchmark_valid is False
    assert spec.ground_truth_resolution is not None
    assert spec.ground_truth_resolution.verified is False
    assert spec.ground_truth_resolution.ground_truth is None

    with pytest.raises(UnverifiedGroundTruthError, match=PROVISIONAL_BANNER):
        spec.to_eval_case("outputs/images/ax1_t1_001_real.png")


def test_verified_task1_port_injection_produces_valid_eval_case():
    class VerifiedStubTask1Adapter:
        @property
        def is_provisional(self) -> bool:
            return False

        def build_scene_graph(self, spec: ProvisionalTaskSpec) -> dict:
            return {"task_id": spec.task_id, "spec_hash": spec.spec_hash}

        def solve_ground_truth(
            self, scene_graph: dict, spec: ProvisionalTaskSpec
        ) -> GroundTruthResolution:
            truth = spec.choices[0] if spec.choices else 42.0
            return GroundTruthResolution(
                status="VERIFIED_TASK1",
                verified=True,
                benchmark_valid=True,
                answer_type=spec.answer_type,
                ground_truth=truth,
                unit=spec.unit,
                abs_tol=spec.abs_tol,
                rel_tol=spec.rel_tol,
                choices=spec.choices,
                distractors=[
                    Distractor(
                        value=spec.choices[1] if spec.choices else 10.0,
                        cause=spec.expected_distractor_causes[0],
                    )
                ],
                prior_answer=spec.choices[1] if spec.choices else 10.0,
                scene_graph_hash=scene_graph["spec_hash"],
            )

    engine = VariationEngine(task1_adapter=VerifiedStubTask1Adapter())
    suite = engine.generate_suite(
        VariationEngineConfig(
            axes=(AxisId.COUNTER_PRIOR_LEGEND,),
            tiers=(DifficultyTier.TIER_1,),
            cases_per_cell=2,
        )
    )
    assert suite.provisional is False
    assert suite.benchmark_valid is True

    case = suite.tasks[0].to_eval_case("outputs/images/ax1_t1_001_real.png")
    assert isinstance(case, EvalCase)
    assert case.condition == EvalCondition.REAL
    assert case.task_id == "ax1_t1_001"
    assert case.scene_graph_hash == suite.tasks[0].spec_hash


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cases_per_cell": 0},
        {"cases_per_cell": -3},
        {"cases_per_cell": 501},
        {"axes": ()},
        {"tiers": ()},
        {"axes": (AxisId.COUNTER_PRIOR_LEGEND, AxisId.COUNTER_PRIOR_LEGEND)},
        {"tiers": (DifficultyTier.TIER_1, DifficultyTier.TIER_1)},
        {"base_seed": -1},
        {"base_seed": True},
        {"axes": (99,)},
        {"tiers": (4,)},
    ],
)
def test_invalid_configurations_rejected(kwargs):
    with pytest.raises(ValidationError):
        VariationEngineConfig(**kwargs)


def test_generate_case_rejects_invalid_inputs():
    engine = VariationEngine()
    with pytest.raises(ValueError):
        engine.generate_case(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_1, index=0)
    with pytest.raises(ValueError):
        engine.generate_case(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_1, index=1, base_seed=-5)
    with pytest.raises(ValueError):
        engine.generate_case(99, DifficultyTier.TIER_1, index=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        engine.generate_case(AxisId.COUNTER_PRIOR_LEGEND, 99, index=1)  # type: ignore[arg-type]


def test_task2_modules_remain_isolated_from_renderer_oracle_and_evaluator():
    forbidden_base = (
        "matplotlib",
        "PIL",
        "litellm",
        "streamlit",
        "factory.evaluator",
        "factory.grader",
        "factory.normalizer",
        "factory.renderer",
        "factory.pixel_oracle",
        "factory.anti_shortcut",
    )
    root = Path(__file__).resolve().parent.parent
    for mod_path in (root / "factory" / "task1_adapter.py", root / "factory" / "variation_engine.py"):
        forbidden_prefixes = (
            forbidden_base
            if mod_path.name == "task1_adapter.py"
            else forbidden_base + ("factory.scene_graph", "factory.ground_truth")
        )
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        for name in imported:
            assert not name.startswith(forbidden_prefixes), (
                f"{mod_path.name} must stay isolated from {name}"
            )
