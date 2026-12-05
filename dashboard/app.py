
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure the project root is importable when Streamlit launches this file.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from factory.eval_schemas import EvalCondition
from factory.evaluator import load_completed_records
from factory.grader import summarize_model_records


st.set_page_config(
    page_title="PrismEval Inspector",
    page_icon="📊",
    layout="wide",
)

st.title("PrismEval Inspector")
st.caption("Visual Task Factory — Evaluation Results Dashboard")

# ---------------------------------------------------------------------
# Sidebar: data source and filters
# ---------------------------------------------------------------------

st.sidebar.header("Evaluation Source")

log_path_input = st.sidebar.text_input(
    "Evaluation JSONL file",
    value="outputs/evaluation.jsonl",
)

log_path = Path(log_path_input)

if not log_path.is_absolute():
    log_path = ROOT_DIR / log_path

if st.sidebar.button("Reload evaluation data"):
    st.rerun()

if not log_path.exists():
    st.warning(
        f"Evaluation log not found: `{log_path}`. "
        "Run an evaluation using the CLI first."
    )
    st.stop()

try:
    records = load_completed_records(log_path)
except Exception as exc:
    st.error(f"Could not load evaluation records: {exc}")
    st.stop()

if not records:
    st.info("The evaluation log exists, but contains no valid records.")
    st.stop()

# ---------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------

model_ids = sorted({record.model_id for record in records})

st.sidebar.header("Filters")

selected_models = st.sidebar.multiselect(
    "Models",
    options=model_ids,
    default=model_ids,
)

condition_options = [condition.value for condition in EvalCondition]

selected_conditions = st.sidebar.multiselect(
    "Evaluation conditions",
    options=condition_options,
    default=condition_options,
)

filtered_records = [
    record
    for record in records
    if record.model_id in selected_models
    and record.condition.value in selected_conditions
]

if not filtered_records:
    st.warning("No records match the selected filters.")
    st.stop()

filtered_model_ids = sorted(
    {record.model_id for record in filtered_records}
)

summaries = [
    summarize_model_records(model_id, filtered_records)
    for model_id in filtered_model_ids
]

# ---------------------------------------------------------------------
# Overview metrics
# ---------------------------------------------------------------------

st.header("Evaluation Overview")

total_records = len(filtered_records)
correct_records = sum(
    1 for record in filtered_records if record.is_correct
)
overall_accuracy = correct_records / total_records if total_records else 0

api_errors = sum(
    1 for record in filtered_records if record.error is not None
)

parse_failures = sum(
    1 for record in filtered_records if not record.parse_ok
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Evaluation Records", total_records)
col2.metric("Models", len(filtered_model_ids))
col3.metric("Overall Accuracy", f"{overall_accuracy:.1%}")
col4.metric("API Errors", api_errors)

st.caption(f"Source: `{log_path}`")

st.divider()

# ---------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------

st.header("Model Performance Comparison")

comparison_rows = []

for summary in summaries:
    comparison_rows.append(
        {
            "Model": summary.model_id,
            "Records": summary.total_records,
            "REAL Accuracy": summary.accuracy_real,
            "BLANK Accuracy": summary.accuracy_blank,
            "MISMATCHED Accuracy": summary.accuracy_mismatched,
            "TWIN Accuracy": summary.accuracy_twin,
            "Visual Reliance (Blank)": (
                summary.visual_reliance_delta_blank
            ),
            "Visual Reliance (Mismatched)": (
                summary.visual_reliance_delta_mismatched
            ),
            "Counterfactual Consistency": (
                summary.counterfactual_consistency
            ),
        }
    )

st.dataframe(
    comparison_rows,
    use_container_width=True,
    hide_index=True,
)

# Accuracy chart
accuracy_rows = []

for summary in summaries:
    accuracy_rows.append(
        {
            "Model": summary.model_id,
            "REAL": summary.accuracy_real or 0,
            "BLANK": summary.accuracy_blank or 0,
            "MISMATCHED": summary.accuracy_mismatched or 0,
            "TWIN": summary.accuracy_twin or 0,
        }
    )

st.subheader("Accuracy by Evaluation Condition")

st.bar_chart(
    accuracy_rows,
    x="Model",
    y=["REAL", "BLANK", "MISMATCHED", "TWIN"],
)

st.divider()

# ---------------------------------------------------------------------
# Failure analysis
# ---------------------------------------------------------------------

st.header("Failure Analysis")

failure_rows = []

for summary in summaries:
    for failure_type, count in summary.failure_taxonomy_counts.items():
        failure_rows.append(
            {
                "Model": summary.model_id,
                "Failure Type": failure_type,
                "Count": count,
            }
        )

if failure_rows:
    st.dataframe(
        failure_rows,
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("No classified failures found in the selected records.")

failure_counts = {}

for record in filtered_records:
    if record.failure_type is not None:
        failure_type = record.failure_type.value
        failure_counts[failure_type] = (
            failure_counts.get(failure_type, 0) + 1
        )

if failure_counts:
    st.subheader("Failure Distribution")
    st.bar_chart(failure_counts)

st.divider()

# ---------------------------------------------------------------------
# Axis and difficulty analysis
# ---------------------------------------------------------------------

st.header("Performance by Visual Reasoning Axis")

axis_rows = []

for summary in summaries:
    for axis, accuracy in summary.by_axis_accuracy.items():
        axis_rows.append(
            {
                "Model": summary.model_id,
                "Axis": f"Axis {axis}",
                "Accuracy": accuracy,
            }
        )

if axis_rows:
    st.dataframe(
        axis_rows,
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("No axis-level accuracy data available.")

st.header("Performance by Difficulty Tier")

tier_rows = []

for summary in summaries:
    for tier, accuracy in summary.by_tier_accuracy.items():
        tier_rows.append(
            {
                "Model": summary.model_id,
                "Tier": f"Tier {tier}",
                "Accuracy": accuracy,
            }
        )

if tier_rows:
    st.dataframe(
        tier_rows,
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("No difficulty-tier data available.")

st.divider()

# ---------------------------------------------------------------------
# Record inspector
# ---------------------------------------------------------------------

st.header("Individual Evaluation Records")

record_models = sorted(
    {record.model_id for record in filtered_records}
)

selected_record_model = st.selectbox(
    "Select model",
    options=record_models,
)

model_records = [
    record
    for record in filtered_records
    if record.model_id == selected_record_model
]

record_conditions = sorted(
    {record.condition.value for record in model_records}
)

selected_record_condition = st.selectbox(
    "Select condition",
    options=["all"] + record_conditions,
)

if selected_record_condition != "all":
    model_records = [
        record
        for record in model_records
        if record.condition.value == selected_record_condition
    ]

record_rows = []

for record in model_records:
    record_rows.append(
        {
            "Task ID": record.task_id,
            "Condition": record.condition.value,
            "Axis": record.axis.value,
            "Tier": record.tier.value,
            "Correct": record.is_correct,
            "Predicted Answer": record.normalized_answer,
            "Ground Truth": record.ground_truth,
            "Failure Type": (
                record.failure_type.value
                if record.failure_type
                else None
            ),
            "Latency (ms)": record.latency_ms,
            "Parse OK": record.parse_ok,
        }
    )

st.dataframe(
    record_rows,
    use_container_width=True,
    hide_index=True,
)

st.subheader("Inspect an Individual Record")

if model_records:
    selected_index = st.number_input(
        "Record index",
        min_value=0,
        max_value=len(model_records) - 1,
        value=0,
        step=1,
    )

    selected_record = model_records[int(selected_index)]

    with st.expander("Evaluation record details", expanded=True):
        st.json(selected_record.model_dump(mode="json"))

        st.markdown("**Raw model response**")
        st.code(
            selected_record.raw_reply or "(Empty response)",
            language="text",
        )

        if selected_record.error:
            st.error(selected_record.error)
else:
    st.info("No individual records available for this selection.")

st.divider()

# ---------------------------------------------------------------------
# Data quality indicators
# ---------------------------------------------------------------------

st.header("Data Quality")

quality_col1, quality_col2, quality_col3 = st.columns(3)

quality_col1.metric(
    "Parse Failures",
    parse_failures,
)

quality_col2.metric(
    "Refusals",
    sum(1 for record in filtered_records if record.is_refusal),
)

quality_col3.metric(
    "Cached Responses",
    sum(1 for record in filtered_records if record.cached),
)

st.caption(
    "PrismEval Inspector is a read-only dashboard. "
    "It displays metrics calculated from the selected evaluation log."
)
