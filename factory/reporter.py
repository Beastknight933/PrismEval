
"""Reporting utilities for PrismEval evaluation runs.

Consumes EvalRecord and RunSummary objects produced by the evaluator/grader.
Does not re-grade predictions or recalculate evaluation metrics.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from factory.eval_schemas import EvalRecord, RunSummary


def _model_to_dict(model: Any) -> dict[str, Any]:
    """Convert a Pydantic model to JSON-compatible data."""
    return model.model_dump(mode="json")


def build_report(
    records: Sequence[EvalRecord],
    summaries: Sequence[RunSummary],
) -> dict[str, Any]:
    """Build a complete report payload from evaluator outputs."""
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "record_count": len(records),
        "model_count": len(summaries),
        "summaries": [_model_to_dict(item) for item in summaries],
        "records": [_model_to_dict(item) for item in records],
    }


def _format_percentage(value: float | None) -> str:
    """Format a fractional metric as a percentage."""
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"


def _format_metric(value: float | None) -> str:
    """Format a fractional metric without converting it to a percentage."""
    if value is None:
        return "N/A"
    return f"{value:.4f}"


def render_markdown(report: dict[str, Any]) -> str:
    """Render a human-readable Markdown evaluation report."""
    summaries = report.get("summaries", [])
    lines = [
        "# PrismEval Evaluation Report",
        "",
        f"- Generated (UTC): {report.get('generated_at_utc', 'Unknown')}",
        f"- Total records: {report.get('record_count', 0)}",
        f"- Models evaluated: {report.get('model_count', 0)}",
        "",
        "## Model Comparison",
        "",
        "| Model | Records | Real | Blank | Mismatched | Twin | "
        "Parse failures | Refusals | API errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for summary in summaries:
        lines.append(
            "| {model} | {total} | {real} | {blank} | {mismatched} | "
            "{twin} | {parse} | {refusal} | {errors} |".format(
                model=summary["model_id"],
                total=summary["total_records"],
                real=_format_percentage(summary.get("accuracy_real")),
                blank=_format_percentage(summary.get("accuracy_blank")),
                mismatched=_format_percentage(
                    summary.get("accuracy_mismatched")
                ),
                twin=_format_percentage(summary.get("accuracy_twin")),
                parse=_format_percentage(
                    summary.get("parse_failure_rate")
                ),
                refusal=_format_percentage(summary.get("refusal_rate")),
                errors=summary.get("api_error_count", 0),
            )
        )

    lines.extend(["", "## Visual Reasoning Metrics", ""])

    for summary in summaries:
        lines.extend([
            f"### {summary['model_id']}",
            "",
            "| Metric | Value |",
            "|---|---:|",
            (
                "| Visual reliance delta (blank) | "
                f"{_format_metric(summary.get('visual_reliance_delta_blank'))} |"
            ),
            (
                "| Visual reliance delta (mismatched) | "
                f"{_format_metric(summary.get('visual_reliance_delta_mismatched'))} |"
            ),
            (
                "| Counterfactual consistency | "
                f"{_format_metric(summary.get('counterfactual_consistency'))} |"
            ),
            (
                "| Chance-corrected counterfactual consistency | "
                f"{_format_metric(summary.get('counterfactual_consistency_chance_corrected'))} |"
            ),
            (
                "| Original-only accuracy | "
                f"{_format_metric(summary.get('original_only_accuracy'))} |"
            ),
            (
                "| Twin-only accuracy | "
                f"{_format_metric(summary.get('twin_only_accuracy'))} |"
            ),
            "",
        ])

        taxonomy = summary.get("failure_taxonomy_counts", {})
        lines.extend(["**Failure taxonomy**", ""])

        if taxonomy:
            for failure, count in sorted(taxonomy.items()):
                lines.append(f"- `{failure}`: {count}")
        else:
            lines.append("- No classified failures recorded.")

        lines.extend(["", "**Accuracy by axis**", ""])

        axis_metrics = summary.get("by_axis_accuracy", {})
        if axis_metrics:
            for axis, accuracy in sorted(
                axis_metrics.items(), key=lambda item: int(item[0])
            ):
                lines.append(
                    f"- Axis {axis}: {_format_percentage(accuracy)}"
                )
        else:
            lines.append("- No axis metrics available.")

        lines.extend(["", "**Accuracy by difficulty tier**", ""])

        tier_metrics = summary.get("by_tier_accuracy", {})
        if tier_metrics:
            for tier, accuracy in sorted(
                tier_metrics.items(), key=lambda item: int(item[0])
            ):
                lines.append(
                    f"- Tier {tier}: {_format_percentage(accuracy)}"
                )
        else:
            lines.append("- No tier metrics available.")

        lines.extend(["", "**Accuracy by axis and tier**", ""])

        axis_tier_metrics = summary.get("by_axis_tier_accuracy", {})
        if axis_tier_metrics:
            for key, metrics in sorted(axis_tier_metrics.items()):
                lines.append(
                    f"- {key}: {_format_percentage(metrics.get('accuracy'))} "
                    f"(n={metrics.get('n', 0)})"
                )
        else:
            lines.append("- No axis-tier metrics available.")

        lines.append("")

    lines.extend([
        "---",
        "",
        "*Generated by PrismEval. Metrics are taken directly from the "
        "evaluation summaries; this report does not re-grade predictions.*",
        "",
    ])

    return "\n".join(lines)


def write_report(
    records: Sequence[EvalRecord],
    summaries: Sequence[RunSummary],
    output_dir: str | Path = "outputs/reports",
) -> dict[str, Path]:
    """Write JSON, Markdown, and CSV report artifacts.

    Returns:
        A dictionary mapping artifact names to their output paths.
    """
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    report = build_report(records, summaries)

    json_path = destination / "report.json"
    markdown_path = destination / "report.md"
    csv_path = destination / "records.csv"

    # Complete machine-readable report.
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Human-readable report.
    markdown_path.write_text(
        render_markdown(report),
        encoding="utf-8",
    )

    # Individual evaluation records in CSV format.
    fieldnames = list(EvalRecord.model_fields.keys())

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()

        for record in records:
            row = _model_to_dict(record)

            # Convert nested structures into CSV-compatible strings.
            for key, value in row.items():
                if isinstance(value, (dict, list)):
                    row[key] = json.dumps(value, ensure_ascii=False)

            writer.writerow(row)

    return {
        "json": json_path,
        "markdown": markdown_path,
        "csv": csv_path,
    }
