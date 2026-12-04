"""Integration tests bridging Tasks 2–5 outputs with Task 6 CLI and Reporter."""

from __future__ import annotations

import asyncio
import json
from argparse import Namespace
from pathlib import Path

import pytest

from factory.eval_schemas import AxisId, DifficultyTier, Distractor, EvalCase, EvalRecord
from factory.models_config import KEYLESS_MOCK_MODELS
from factory.mutator import CounterfactualMutator
from factory.renderer import ProceduralRenderer
from factory.task1_adapter import (
    PROVISIONAL_BANNER,
    GroundTruthResolution,
    ProvisionalTask1Adapter,
    UnverifiedGroundTruthError,
)
from factory.task6_adapter import (
    describe_task2_to_task6_gap,
    export_task5_artifacts,
    export_verified_cases_for_task6,
    run_verified_task6_pipeline,
)
from factory.variation_engine import ProvisionalTaskSpec, VariationEngine
from prismeval.cli import load_cases, run_eval, run_inspect, run_report


def _make_sample_specs(provisional: bool = False):
    adapter = ProvisionalTask1Adapter() if provisional else None
    engine = VariationEngine(task1_adapter=adapter)
    return [
        engine.generate_case(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_1, 4),
        engine.generate_case(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_1, 5),
        engine.generate_case(AxisId.NON_TEXTUAL_INFERENCE, DifficultyTier.TIER_1, 1),
        engine.generate_case(AxisId.NON_TEXTUAL_INFERENCE, DifficultyTier.TIER_1, 2),
    ]


def test_provisional_task2_to_5_batch_blocked_from_task6_eval_jsonl(tmp_path: Path):
    gap = describe_task2_to_task6_gap()
    assert "ProvisionalTask1Adapter" in gap["blocking_gap_when_provisional"]

    specs = _make_sample_specs(provisional=True)
    renderer = ProceduralRenderer()
    manifest = renderer.render_suite(specs, tmp_path / "real", repo_root=tmp_path)
    mutator = CounterfactualMutator(renderer=renderer, task1_adapter=ProvisionalTask1Adapter())
    batch = mutator.process_batch(
        specs,
        manifest.entries,
        controls_dir=tmp_path / "controls",
        twins_dir=tmp_path / "twins",
        repo_root=tmp_path,
    )

    # Lineage & provisional source artifacts export cleanly without losing data.
    artifacts = export_task5_artifacts(batch, tmp_path / "outputs")
    assert artifacts.provisional is True
    assert artifacts.benchmark_valid is False
    assert artifacts.lineage_jsonl.is_file()
    assert artifacts.rejected_lineage_jsonl.is_file()
    assert artifacts.emitted_provisional_jsonl.is_file()
    assert artifacts.mutator_summary_json.is_file()

    # Exporting EvalCase JSONL for Task 6 without verified Task 1 must raise explicitly.
    with pytest.raises(UnverifiedGroundTruthError, match=PROVISIONAL_BANNER):
        export_verified_cases_for_task6(batch, tmp_path / "outputs" / "cases.jsonl")


def test_verified_task2_to_6_end_to_end_cli_and_reporter_integration(
    tmp_path: Path, capsys, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    class VerifiedStubAdapter:
        @property
        def is_provisional(self) -> bool:
            return False

        def build_scene_graph(self, spec: ProvisionalTaskSpec) -> dict:
            return {"task_id": spec.task_id, "spec_hash": spec.spec_hash}

        def solve_ground_truth(
            self, scene_graph: dict, spec: ProvisionalTaskSpec
        ) -> GroundTruthResolution:
            return GroundTruthResolution(
                status="VERIFIED_TASK1",
                verified=True,
                benchmark_valid=True,
                answer_type=spec.answer_type,
                ground_truth=spec.choices[0] if spec.choices else 45.0,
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
                scene_graph_hash=spec.spec_hash,
            )

    specs = _make_sample_specs()
    renderer = ProceduralRenderer()
    manifest = renderer.render_suite(specs, tmp_path / "real", repo_root=tmp_path)
    mutator = CounterfactualMutator(renderer=renderer, task1_adapter=VerifiedStubAdapter())
    batch = mutator.process_batch(
        specs,
        manifest.entries,
        controls_dir=tmp_path / "controls",
        twins_dir=tmp_path / "twins",
        repo_root=tmp_path,
    )
    assert batch.benchmark_valid is True
    assert batch.total_emitted_cases == 16

    out_dir = tmp_path / "outputs"
    records, summaries, artifacts = asyncio.run(
        run_verified_task6_pipeline(
            batch=batch,
            output_dir=out_dir,
            models=KEYLESS_MOCK_MODELS,
        )
    )

    assert artifacts.cases_jsonl is not None and artifacts.cases_jsonl.is_file()
    assert artifacts.evaluation_jsonl is not None and artifacts.evaluation_jsonl.is_file()
    assert artifacts.lineage_joined_jsonl is not None and artifacts.lineage_joined_jsonl.is_file()
    assert len(records) == 16 * len(KEYLESS_MOCK_MODELS)
    assert len(summaries) == len(KEYLESS_MOCK_MODELS)
    assert artifacts.report_paths["json"].is_file()
    assert artifacts.report_paths["markdown"].is_file()
    assert artifacts.report_paths["csv"].is_file()

    # Verify Task 6 CLI commands consume the adapted files seamlessly (run from tmp_path so relative image paths resolve).
    loaded_cases = load_cases(artifacts.cases_jsonl)
    assert len(loaded_cases) == 16
    assert all(isinstance(c, EvalCase) for c in loaded_cases)

    # Verify lineage_joined preserves counterfactual diff & donor metadata.
    joined_lines = [
        json.loads(line)
        for line in artifacts.lineage_joined_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(joined_lines) == len(records)
    assert all(item["lineage"] is not None for item in joined_lines)
    assert all(item["lineage"]["changed_field"] is not None for item in joined_lines)

    # Test Task 6 `run_report` and `run_inspect` against the generated evaluation.jsonl.
    cli_report_dir = tmp_path / "cli_reports"
    assert run_report(Namespace(log=artifacts.evaluation_jsonl, output=cli_report_dir)) == 0
    assert (cli_report_dir / "report.md").is_file()

    assert (
        run_inspect(
            Namespace(
                log=artifacts.evaluation_jsonl,
                model="mock/perfect-oracle",
                condition="real",
                limit=10,
            )
        )
        == 0
    )
    out_text = capsys.readouterr().out
    assert "ax1_t1_004" in out_text
    assert "mock/perfect-oracle" in out_text

    # Also verify `run_eval` end-to-end with mock models on relative paths inside tmp_path.
    cli_eval_log = tmp_path / "cli_eval.jsonl"
    assert (
        run_eval(
            Namespace(
                cases=artifacts.cases_jsonl,
                models="mock",
                log=cli_eval_log,
                cache_dir=tmp_path / "cli_cache",
                no_resume=True,
            )
        )
        == 0
    )
    assert cli_eval_log.is_file()
    parsed_recs = [
        EvalRecord.model_validate_json(line)
        for line in cli_eval_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(parsed_recs) == len(records)
