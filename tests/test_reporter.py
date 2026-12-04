
from factory.eval_schemas import (
    AnswerType,
    AxisId,
    EvalCondition,
    EvalRecord,
    FailureType,
    DifficultyTier,
    RunSummary,
)
from factory.reporter import (
    build_report,
    render_markdown,
    write_report,
)


def make_record():
    return EvalRecord(
        task_id="task_001",
        seed=7,
        axis=AxisId.COUNTER_PRIOR_LEGEND,
        tier=DifficultyTier.TIER_1,
        condition=EvalCondition.REAL,
        model_id="test-model",
        provider="mock",
        model_version="test-v1",
        temperature=0.0,
        prompt_version="v1.0",
        cache_key="test-cache",
        raw_reply='{"answer": 42}',
        normalized_answer=42.0,
        parse_ok=True,
        is_refusal=False,
        is_correct=True,
        ground_truth=42,
        answer_type=AnswerType.NUMERIC,
    )


def make_summary():
    return RunSummary(
        model_id="test-model",
        total_records=1,
        accuracy_real=1.0,
        parse_failure_rate=0.0,
        refusal_rate=0.0,
        failure_taxonomy_counts={
            FailureType.REFUSAL.value: 0,
        },
        by_axis_accuracy={1: 1.0},
        by_tier_accuracy={1: 1.0},
    )


def test_build_report():
    report = build_report(
        [make_record()],
        [make_summary()],
    )

    assert report["record_count"] == 1
    assert report["model_count"] == 1
    assert report["summaries"][0]["model_id"] == "test-model"
    assert report["records"][0]["task_id"] == "task_001"


def test_render_markdown():
    report = build_report(
        [make_record()],
        [make_summary()],
    )

    markdown = render_markdown(report)

    assert "# PrismEval Evaluation Report" in markdown
    assert "test-model" in markdown
    assert "100.00%" in markdown
    assert "Failure taxonomy" in markdown


def test_write_report(tmp_path):
    paths = write_report(
        [make_record()],
        [make_summary()],
        output_dir=tmp_path,
    )

    assert paths["json"].exists()
    assert paths["markdown"].exists()
    assert paths["csv"].exists()

