import pytest
from argparse import Namespace
from pathlib import Path

from factory.eval_schemas import (
    AnswerType,
    AxisId,
    DifficultyTier,
    EvalCondition,
    EvalRecord,
)
from prismeval.cli import build_parser, run_inspect, run_report


def create_test_log(path: Path) -> None:
    record = EvalRecord(
        task_id="test_task_001",
        seed=42,
        axis=AxisId.COUNTER_PRIOR_LEGEND,
        tier=DifficultyTier.TIER_1,
        condition=EvalCondition.REAL,
        model_id="test-model",
        provider="test",
        model_version="test-v1",
        temperature=0.0,
        prompt_version="v1.0",
        cache_key="test-cache-key",
        raw_reply='{"answer": 42, "unit": null, "confidence": 0.9}',
        parsed_json={"answer": 42, "unit": None, "confidence": 0.9},
        normalized_answer=42,
        normalized_unit=None,
        reported_confidence=0.9,
        parse_ok=True,
        is_refusal=False,
        is_correct=True,
        ground_truth=42,
        answer_type=AnswerType.NUMERIC,
        latency_ms=100,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(record.model_dump_json() + "\n", encoding="utf-8")


def test_cli_parser_accepts_commands():
    parser = build_parser()

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--help"])

    assert exc_info.value.code == 0


def test_report_command_generates_files(tmp_path):
    log_path = tmp_path / "evaluation.jsonl"
    output_path = tmp_path / "reports"
    create_test_log(log_path)

    result = run_report(
        Namespace(log=log_path, output=output_path)
    )

    assert result == 0
    assert (output_path / "report.json").exists()
    assert (output_path / "report.md").exists()
    assert (output_path / "records.csv").exists()


def test_inspect_command_displays_records(tmp_path, capsys):
    log_path = tmp_path / "evaluation.jsonl"
    create_test_log(log_path)

    result = run_inspect(
        Namespace(
            log=log_path,
            model=None,
            condition=None,
            limit=20,
        )
    )

    output = capsys.readouterr().out

    assert result == 0
    assert "test_task_001" in output
    assert "test-model" in output
    assert "PASS" in output


def test_inspect_command_filters_by_condition(tmp_path, capsys):
    log_path = tmp_path / "evaluation.jsonl"
    create_test_log(log_path)

    result = run_inspect(
        Namespace(
            log=log_path,
            model="test-model",
            condition="blank",
            limit=20,
        )
    )

    output = capsys.readouterr().out

    assert result == 0
    assert "No records match" in output
