
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from factory.eval_schemas import EvalCase, EvalCondition
from factory.evaluator import Evaluator, load_completed_records
from factory.grader import summarize_model_records
from factory.models_config import DEFAULT_LIVE_MODELS, KEYLESS_MOCK_MODELS
from factory.reporter import write_report


def load_cases(path: Path) -> list[EvalCase]:
    """Load evaluation cases from a JSONL file."""
    if not path.exists():
        raise FileNotFoundError(f"Cases file not found: {path}")

    cases: list[EvalCase] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                cases.append(EvalCase.model_validate_json(line))
            except Exception as exc:
                raise ValueError(
                    f"Invalid case at line {line_number}: {exc}"
                ) from exc

    if not cases:
        raise ValueError(f"No evaluation cases found in {path}")

    return cases


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prismeval",
        description="PrismEval evaluation, reporting, and inspection CLI.",
    )

    commands = parser.add_subparsers(dest="command", required=True)

    # Evaluation command
    eval_parser = commands.add_parser(
        "eval",
        help="Run an evaluation from a JSONL cases file.",
    )
    eval_parser.add_argument(
        "--cases",
        type=Path,
        required=True,
        help="Path to the evaluation cases JSONL file.",
    )
    eval_parser.add_argument(
        "--models",
        choices=["mock", "live"],
        default="mock",
        help="Use keyless mock models or configured live models.",
    )
    eval_parser.add_argument(
        "--log",
        type=Path,
        default=Path("outputs/evaluation.jsonl"),
        help="Output evaluation JSONL log.",
    )
    eval_parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("outputs/cache"),
        help="Directory for model response cache.",
    )
    eval_parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start a fresh run instead of resuming the existing log.",
    )

    # Report command
    report_parser = commands.add_parser(
        "report",
        help="Generate reports from an existing evaluation log.",
    )
    report_parser.add_argument(
        "--log",
        type=Path,
        default=Path("outputs/evaluation.jsonl"),
        help="Input evaluation JSONL log.",
    )
    report_parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/reports"),
        help="Directory in which reports will be written.",
    )

    # Inspect command
    inspect_parser = commands.add_parser(
        "inspect",
        help="Inspect evaluation records.",
    )
    inspect_parser.add_argument(
        "--log",
        type=Path,
        default=Path("outputs/evaluation.jsonl"),
        help="Input evaluation JSONL log.",
    )
    inspect_parser.add_argument(
        "--model",
        type=str,
        help="Filter records by model ID.",
    )
    inspect_parser.add_argument(
        "--condition",
        choices=[condition.value for condition in EvalCondition],
        help="Filter records by evaluation condition.",
    )
    inspect_parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum number of records to display.",
    )

    return parser


def run_eval(args: argparse.Namespace) -> int:
    cases = load_cases(args.cases)

    models = (
        KEYLESS_MOCK_MODELS
        if args.models == "mock"
        else DEFAULT_LIVE_MODELS
    )

    if args.models == "live":
        print(
            "Running live models. Ensure the required provider API keys "
            "are configured in your environment."
        )

    evaluator = Evaluator(cache_dir=args.cache_dir)

    records, summaries = asyncio.run(
        evaluator.run_evaluation(
            cases=cases,
            models=models,
            log_path=args.log,
            resume=not args.no_resume,
        )
    )

    print(f"\nEvaluation complete.")
    print(f"Cases loaded: {len(cases)}")
    print(f"Models selected: {len(models)}")
    print(f"Records returned: {len(records)}")
    print(f"Evaluation log: {args.log}")

    report_paths = write_report(
        records=records,
        summaries=summaries,
        output_dir=args.log.parent / "reports",
    )

    print("\nReports generated:")
    for name, path in report_paths.items():
        print(f"  {name}: {path}")

    return 0


def run_report(args: argparse.Namespace) -> int:
    records = load_completed_records(args.log)

    if not records:
        print(f"No evaluation records found in {args.log}")
        return 1

    model_ids = sorted({record.model_id for record in records})

    summaries = [
        summarize_model_records(model_id, records)
        for model_id in model_ids
    ]

    paths = write_report(
        records=records,
        summaries=summaries,
        output_dir=args.output,
    )

    print(f"Report generated from {len(records)} records.")

    for name, path in paths.items():
        print(f"  {name}: {path}")

    return 0


def run_inspect(args: argparse.Namespace) -> int:
    if args.limit < 1:
        print("--limit must be at least 1.")
        return 2

    records = load_completed_records(args.log)

    if not records:
        print(f"No evaluation records found in {args.log}")
        return 1

    if args.model:
        records = [
            record for record in records
            if record.model_id == args.model
        ]

    if args.condition:
        records = [
            record for record in records
            if record.condition.value == args.condition
        ]

    if not records:
        print("No records match the supplied filters.")
        return 0

    print(f"\nMatching records: {len(records)}")
    print("-" * 110)

    for record in records[:args.limit]:
        status = "PASS" if record.is_correct else "FAIL"
        failure = (
            record.failure_type.value
            if record.failure_type is not None
            else "-"
        )

        print(
            f"{record.task_id:<16} "
            f"{record.model_id:<32} "
            f"{record.condition.value:<12} "
            f"{status:<6} "
            f"failure={failure}"
        )

        if record.error:
            print(f"  API error: {record.error}")

        if not record.parse_ok:
            print("  Parse failure: response could not be normalized.")

    print("-" * 110)
    print(f"Displayed {min(len(records), args.limit)} of {len(records)} records.")

    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.command == "eval":
            return run_eval(args)

        if args.command == "report":
            return run_report(args)

        if args.command == "inspect":
            return run_inspect(args)

        parser.error("Unknown command")

    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0
