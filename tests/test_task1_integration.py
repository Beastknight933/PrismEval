"""End-to-end Task 1 integration & regression tests across Tasks 2–6."""

from __future__ import annotations

import asyncio
from argparse import Namespace
from pathlib import Path

import pytest

from factory.eval_schemas import AxisId, DifficultyTier, EvalCase, EvalCondition, EvalRecord
from factory.ground_truth import verify_twin_contrast
from factory.models_config import KEYLESS_MOCK_MODELS
from factory.mutator import CounterfactualMutator, ValidationStatus
from factory.oracle import OracleOutcome, PixelOracle
from factory.renderer import ProceduralRenderer
from factory.scene_graph import SceneGraph
from factory.task1_adapter import (
    PROVISIONAL_BANNER,
    VERIFIED_BANNER,
    ProvisionalTask1Adapter,
    RealTask1Adapter,
    UnverifiedGroundTruthError,
    compute_canonical_scene_hash,
)
from factory.task6_adapter import export_verified_cases_for_task6, run_verified_task6_pipeline
from factory.variation_engine import ALL_AXES, ALL_TIERS, VariationEngine
from prismeval.cli import run_inspect, run_report

_CLEAN_PAIR_INDICES: dict[tuple[AxisId, DifficultyTier], tuple[int, int]] = {
    (AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_1): (4, 5),
    (AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_2): (2, 4),
    (AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_3): (2, 6),
    (AxisId.MULTI_PANEL_CROSS_REF, DifficultyTier.TIER_1): (2, 3),
    (AxisId.MULTI_PANEL_CROSS_REF, DifficultyTier.TIER_2): (1, 4),
    (AxisId.MULTI_PANEL_CROSS_REF, DifficultyTier.TIER_3): (1, 2),
    (AxisId.DENSE_OVERLAP_GRID, DifficultyTier.TIER_1): (1, 3),
    (AxisId.DENSE_OVERLAP_GRID, DifficultyTier.TIER_2): (2, 4),
    (AxisId.DENSE_OVERLAP_GRID, DifficultyTier.TIER_3): (3, 7),
    (AxisId.NON_TEXTUAL_INFERENCE, DifficultyTier.TIER_1): (1, 2),
    (AxisId.NON_TEXTUAL_INFERENCE, DifficultyTier.TIER_2): (1, 2),
    (AxisId.NON_TEXTUAL_INFERENCE, DifficultyTier.TIER_3): (1, 3),
    (AxisId.DIRECTED_GRAPH_TRACING, DifficultyTier.TIER_1): (1, 2),
    (AxisId.DIRECTED_GRAPH_TRACING, DifficultyTier.TIER_2): (1, 2),
    (AxisId.DIRECTED_GRAPH_TRACING, DifficultyTier.TIER_3): (1, 2),
}


@pytest.mark.parametrize("axis", ALL_AXES)
@pytest.mark.parametrize("tier", ALL_TIERS)
def test_real_task1_adapter_solves_all_five_axes_and_three_tiers(
    axis: AxisId, tier: DifficultyTier
):
    engine = VariationEngine()
    assert isinstance(engine.task1_adapter, RealTask1Adapter)
    assert engine.task1_adapter.is_provisional is False

    spec = engine.generate_case(axis=axis, tier=tier, index=1)
    assert spec.benchmark_valid is True
    assert spec.verification_status == "verified_task1"
    assert spec.integration_status == VERIFIED_BANNER
    assert isinstance(spec.scene_graph, SceneGraph)

    res = spec.ground_truth_resolution
    assert res is not None
    assert res.verified is True
    assert res.benchmark_valid is True
    assert res.ground_truth is not None
    assert res.scene_graph_hash == compute_canonical_scene_hash(spec.scene_graph)


@pytest.mark.parametrize("axis", ALL_AXES)
@pytest.mark.parametrize("tier", ALL_TIERS)
def test_full_pipeline_real_twin_controls_for_every_axis_and_tier(
    tmp_path: Path, axis: AxisId, tier: DifficultyTier
):
    engine = VariationEngine()
    renderer = ProceduralRenderer()
    oracle = PixelOracle()
    mutator = CounterfactualMutator(renderer=renderer, oracle=oracle)

    i1, i2 = _CLEAN_PAIR_INDICES[(axis, tier)]
    specs = [
        engine.generate_case(axis=axis, tier=tier, index=i1),
        engine.generate_case(axis=axis, tier=tier, index=i2),
    ]
    manifest = renderer.render_suite(specs, tmp_path / "real", repo_root=tmp_path)
    batch = mutator.process_batch(
        specs=specs,
        real_entries=manifest.entries,
        controls_dir=tmp_path / "controls",
        twins_dir=tmp_path / "twins",
        repo_root=tmp_path,
    )

    assert batch.benchmark_valid is True
    assert batch.provisional is False
    assert batch.integration_status == VERIFIED_BANNER
    assert batch.real_oracle_passed == 2
    assert batch.twin_count == 2
    assert batch.blank_count == 2
    assert batch.mismatched_count == 2
    assert batch.total_emitted_cases == 8
    assert batch.control_rate == 0.5
    assert batch.twin_coverage_rate == 1.0

    by_cond = {(c.task_id, c.condition): c for c in batch.emitted_cases}
    for sp in specs:
        real_rec = by_cond[(sp.task_id, EvalCondition.REAL)]
        twin_rec = by_cond[(sp.task_id, EvalCondition.TWIN)]
        assert real_rec.spec is not None and isinstance(real_rec.spec.scene_graph, SceneGraph)
        assert twin_rec.spec is not None and isinstance(twin_rec.spec.scene_graph, SceneGraph)
        contrast = verify_twin_contrast(
            real_scene=real_rec.spec.scene_graph,
            twin_scene=twin_rec.spec.scene_graph,
            require_answer_change=True,
        )
        assert contrast.is_valid is True
        assert contrast.answer_changed is True


def test_task1_to_task6_mock_eval_report_cli_and_provisional_guard(tmp_path: Path, capsys):
    # Explicit ProvisionalTask1Adapter still blocks benchmark_valid=True and Task 6 export.
    prov_engine = VariationEngine(task1_adapter=ProvisionalTask1Adapter())
    prov_specs = [
        prov_engine.generate_case(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_1, 4),
        prov_engine.generate_case(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_1, 5),
    ]
    renderer = ProceduralRenderer()
    prov_mf = renderer.render_suite(prov_specs, tmp_path / "prov_real", repo_root=tmp_path)
    prov_batch = CounterfactualMutator(
        renderer=renderer, task1_adapter=ProvisionalTask1Adapter()
    ).process_batch(
        prov_specs,
        prov_mf.entries,
        controls_dir=tmp_path / "prov_ctrl",
        twins_dir=tmp_path / "prov_twin",
        repo_root=tmp_path,
    )
    assert prov_batch.provisional is True
    assert prov_batch.benchmark_valid is False
    assert PROVISIONAL_BANNER in prov_batch.integration_status
    with pytest.raises(UnverifiedGroundTruthError):
        export_verified_cases_for_task6(prov_batch, tmp_path / "blocked.jsonl")

    # Verified Task 1 -> Task 6 pipeline with keyless mock evaluation and reporter/CLI.
    engine = VariationEngine()
    specs = [
        engine.generate_case(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_1, 4),
        engine.generate_case(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_1, 5),
        engine.generate_case(AxisId.DIRECTED_GRAPH_TRACING, DifficultyTier.TIER_1, 1),
        engine.generate_case(AxisId.DIRECTED_GRAPH_TRACING, DifficultyTier.TIER_1, 2),
    ]
    mf = renderer.render_suite(specs, tmp_path / "real", repo_root=tmp_path)
    batch = CounterfactualMutator(renderer=renderer).process_batch(
        specs,
        mf.entries,
        controls_dir=tmp_path / "ctrl",
        twins_dir=tmp_path / "twin",
        repo_root=tmp_path,
    )
    assert batch.benchmark_valid is True
    assert batch.total_emitted_cases == 16
    assert all(lr.validation_status == ValidationStatus.TASK1_VERIFIED for lr in batch.lineage)

    eval_cases = [c.to_verified_eval_case() for c in batch.emitted_cases]
    assert all(isinstance(ec, EvalCase) and ec.ground_truth is not None for ec in eval_cases)
    assert any(
        ec.condition == EvalCondition.MISMATCHED and ec.mismatched_image_answer is not None
        for ec in eval_cases
    )

    out_dir = tmp_path / "outputs"
    records, summaries, artifacts = asyncio.run(
        run_verified_task6_pipeline(
            batch=batch,
            output_dir=out_dir,
            models=KEYLESS_MOCK_MODELS,
        )
    )
    assert len(records) == 16 * len(KEYLESS_MOCK_MODELS)
    assert all(isinstance(r, EvalRecord) for r in records)
    assert len(summaries) == len(KEYLESS_MOCK_MODELS)
    perfect = next(s for s in summaries if s.model_id == "mock/perfect-oracle")
    assert perfect.accuracy_real == 1.0
    assert perfect.accuracy_twin == 1.0
    assert artifacts.evaluation_jsonl is not None and artifacts.evaluation_jsonl.is_file()
    assert artifacts.report_paths["markdown"].is_file()

    cli_rep = tmp_path / "cli_rep"
    assert run_report(Namespace(log=artifacts.evaluation_jsonl, output=cli_rep)) == 0
    assert (cli_rep / "report.json").is_file()
    assert (
        run_inspect(
            Namespace(
                log=artifacts.evaluation_jsonl,
                model="mock/perfect-oracle",
                condition="real",
                limit=5,
            )
        )
        == 0
    )
    assert "ax1_t1_004" in capsys.readouterr().out
