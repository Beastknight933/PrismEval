"""Narrow compatibility adapter between Tasks 2–5 outputs and Task 6 (CLI, Reporter, Dashboard).

Identifies and bridges the exact interface boundary without altering teammate Task 6 files
or fabricating Task 1 ground-truth answers:
- Tasks 2–5 (`CounterfactualMutator`) emit `MutatorBatchResult` (`EmittedCaseRecord` +
  `CounterfactualLineageRecord` + `rejected_lineage`), which remain provisional
  (`benchmark_valid=False`) until Task 1 verifies `ground_truth`.
- Task 6 (`prismeval.cli`, `factory.reporter`, `dashboard/app.py`) consumes `EvalCase` JSONL
  (for `prismeval eval`) and `EvalRecord` JSONL (`outputs/evaluation.jsonl` for `report`,
  `inspect`, and `dashboard/app.py`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from pydantic import BaseModel, Field

from factory.eval_schemas import EvalCase, EvalRecord, ModelSpec, RunSummary
from factory.evaluator import Evaluator
from factory.models_config import KEYLESS_MOCK_MODELS
from factory.mutator import (
    CounterfactualLineageRecord,
    MutatorBatchResult,
    ValidationStatus,
)
from factory.reporter import write_report
from factory.task1_adapter import PROVISIONAL_BANNER, UnverifiedGroundTruthError


class Task6BridgeArtifacts(BaseModel):
    """Paths written when exporting Task 2–5 data alongside Task 6 artifacts."""

    cases_jsonl: Path | None = None
    evaluation_jsonl: Path | None = None
    lineage_jsonl: Path
    rejected_lineage_jsonl: Path
    emitted_provisional_jsonl: Path
    mutator_summary_json: Path
    lineage_joined_jsonl: Path | None = None
    report_paths: dict[str, Path] = Field(default_factory=dict)
    provisional: bool = True
    benchmark_valid: bool = False
    integration_status: str = PROVISIONAL_BANNER


def describe_task2_to_task6_gap() -> dict[str, str]:
    """Document the exact schema/path boundary between Tasks 2–5 and Task 6."""
    return {
        "tasks_2_to_5_output": "MutatorBatchResult (EmittedCaseRecord + CounterfactualLineageRecord + rejected_lineage)",
        "task6_eval_input": "JSONL of factory.eval_schemas.EvalCase (requires verified ground_truth)",
        "task6_eval_output": "outputs/evaluation.jsonl (JSONL of factory.eval_schemas.EvalRecord)",
        "task6_report_output": "outputs/reports/{report.json, report.md, records.csv}",
        "task6_dashboard_source": "outputs/evaluation.jsonl (read-only Streamlit Inspector)",
        "blocking_gap_when_provisional": (
            "Under ProvisionalTask1Adapter, EmittedCaseRecord has ground_truth=None and "
            "benchmark_valid=False; EvalCase/EvalRecord cannot be populated without Task 1 "
            "or fabricating answers."
        ),
    }


def export_task5_artifacts(
    batch: MutatorBatchResult,
    output_dir: Path,
) -> Task6BridgeArtifacts:
    """Persist all Task 2–5 source records, lineage, and rejections without loss."""
    meta_dir = output_dir / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    emitted_path = meta_dir / "emitted_provisional.jsonl"
    lineage_path = meta_dir / "lineage.jsonl"
    rejected_path = meta_dir / "rejected_lineage.jsonl"
    summary_path = meta_dir / "mutator_summary.json"

    emitted_lines = [c.model_dump_json() for c in batch.emitted_cases]
    emitted_path.write_text(
        "\n".join(emitted_lines) + ("\n" if emitted_lines else ""),
        encoding="utf-8",
    )

    lineage_lines = [lr.model_dump_json() for lr in batch.lineage]
    lineage_path.write_text(
        "\n".join(lineage_lines) + ("\n" if lineage_lines else ""),
        encoding="utf-8",
    )

    rejected_lines = [rr.model_dump_json() for rr in batch.rejected_lineage]
    rejected_path.write_text(
        "\n".join(rejected_lines) + ("\n" if rejected_lines else ""),
        encoding="utf-8",
    )

    summary_payload = batch.model_dump(
        mode="json",
        exclude={"emitted_cases", "lineage", "rejected_lineage"},
    )
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return Task6BridgeArtifacts(
        lineage_jsonl=lineage_path,
        rejected_lineage_jsonl=rejected_path,
        emitted_provisional_jsonl=emitted_path,
        mutator_summary_json=summary_path,
        provisional=batch.provisional,
        benchmark_valid=batch.benchmark_valid,
        integration_status=batch.integration_status,
    )


def export_verified_cases_for_task6(
    batch: MutatorBatchResult,
    cases_path: Path,
    output_dir: Path | None = None,
) -> tuple[list[EvalCase], Task6BridgeArtifacts]:
    """Convert verified Task 2–5 batch into `EvalCase` JSONL for `prismeval eval`.

    Refuses to convert provisional batches (`benchmark_valid=False`) so unverified
    answers are never fabricated or passed off as valid evaluation records.
    """
    if batch.provisional or not batch.benchmark_valid:
        raise UnverifiedGroundTruthError(
            f"{PROVISIONAL_BANNER}: cannot export EvalCase JSONL for Task 6 "
            f"from provisional MutatorBatchResult (benchmark_valid={batch.benchmark_valid})."
        )

    base_out = output_dir or cases_path.parent
    artifacts = export_task5_artifacts(batch, base_out)

    eval_cases = [rec.to_verified_eval_case() for rec in batch.emitted_cases]
    cases_path.parent.mkdir(parents=True, exist_ok=True)
    case_lines = [c.model_dump_json() for c in eval_cases]
    cases_path.write_text(
        "\n".join(case_lines) + ("\n" if case_lines else ""),
        encoding="utf-8",
    )
    artifacts.cases_jsonl = cases_path
    return eval_cases, artifacts


def join_eval_records_with_lineage(
    records: Sequence[EvalRecord],
    lineage: Sequence[CounterfactualLineageRecord],
) -> list[dict[str, Any]]:
    """Join Task 6 `EvalRecord` entries with Task 5 counterfactual lineage by `task_id`."""
    lineage_by_task = {lr.task_id: lr for lr in lineage}
    joined: list[dict[str, Any]] = []
    for rec in records:
        lr = lineage_by_task.get(rec.task_id)
        joined.append(
            {
                "eval_record": rec.model_dump(mode="json"),
                "lineage": lr.model_dump(mode="json") if lr is not None else None,
            }
        )
    return joined


async def run_verified_task6_pipeline(
    batch: MutatorBatchResult,
    output_dir: Path,
    models: Sequence[ModelSpec] = KEYLESS_MOCK_MODELS,
    evaluator: Evaluator | None = None,
) -> tuple[list[EvalRecord], list[RunSummary], Task6BridgeArtifacts]:
    """End-to-end verified bridge from Task 2–5 batch into Task 6 outputs.

    Writes:
    - `output_dir / "cases_manifest.jsonl"` (`EvalCase` JSONL)
    - `output_dir / "evaluation.jsonl"` (`EvalRecord` JSONL expected by Task 6 CLI/Dashboard)
    - `output_dir / "reports/{report.json, report.md, records.csv}"` (via `factory.reporter.write_report`)
    - `output_dir / "metadata/{lineage.jsonl, rejected_lineage.jsonl, lineage_joined.jsonl, ...}"`
    """
    cases_path = output_dir / "cases_manifest.jsonl"
    eval_cases, artifacts = export_verified_cases_for_task6(
        batch=batch,
        cases_path=cases_path,
        output_dir=output_dir,
    )

    ev = evaluator or Evaluator(cache_dir=output_dir / "cache")
    eval_log_path = output_dir / "evaluation.jsonl"
    records, summaries = await ev.run_evaluation(
        cases=eval_cases,
        models=list(models),
        log_path=eval_log_path,
        resume=False,
    )

    report_paths = write_report(
        records=records,
        summaries=summaries,
        output_dir=output_dir / "reports",
    )

    joined = join_eval_records_with_lineage(records, batch.lineage)
    joined_path = output_dir / "metadata" / "lineage_joined.jsonl"
    joined_lines = [json.dumps(item, ensure_ascii=False) for item in joined]
    joined_path.write_text(
        "\n".join(joined_lines) + ("\n" if joined_lines else ""),
        encoding="utf-8",
    )

    artifacts.evaluation_jsonl = eval_log_path
    artifacts.report_paths = report_paths
    artifacts.lineage_joined_jsonl = joined_path
    return records, summaries, artifacts
