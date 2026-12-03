"""Pydantic schemas and taxonomy contracts for PrismEval VLM evaluation."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class AxisId(int, Enum):
    """Five orthogonal visual-reasoning variation axes."""

    COUNTER_PRIOR_LEGEND = 1
    MULTI_PANEL_CROSS_REF = 2
    DENSE_OVERLAP_GRID = 3
    NON_TEXTUAL_INFERENCE = 4
    DIRECTED_GRAPH_TRACING = 5


class DifficultyTier(int, Enum):
    """Three parameterized difficulty tiers."""

    TIER_1 = 1
    TIER_2 = 2
    TIER_3 = 3


class EvalCondition(str, Enum):
    """Evaluation image condition for anti-shortcut and counterfactual checks."""

    REAL = "real"
    BLANK = "blank"
    MISMATCHED = "mismatched"
    TWIN = "twin"


class AnswerType(str, Enum):
    """Supported ground-truth answer types."""

    NUMERIC = "numeric"
    DISCRETE = "discrete"


class DistractorCause(str, Enum):
    """Precomputed wrong-answer causes tagged at generation time."""

    PRIOR_COLOR = "prior_color"
    LEGEND_SWAP = "legend_swap"
    WRONG_PANEL = "wrong_panel"
    NEIGHBOR_X = "neighbor_x"
    NEIGHBOR = "neighbor"
    SINGLE_READING = "single_reading"
    OFF_BY_ONE_HOP = "off_by_one_hop"
    IGNORED_NEGATION = "ignored_negation"
    DEAD_END = "dead_end"


class FailureType(str, Enum):
    """Section 8 automatic failure taxonomy categories."""

    COLOR_PRIOR_ERROR = "color_prior_error"
    LEGEND_SWAP = "legend_swap"
    WRONG_PANEL_OR_WRONG_X = "wrong_panel_or_wrong_x"
    NEIGHBOR_CONFUSION = "neighbor_confusion"
    SINGLE_READING_SHORTCUT = "single_reading_shortcut"
    HOP_OR_NEGATION_ERROR = "hop_or_negation_error"
    FORMAT_OR_PARSE_FAILURE = "format_or_parse_failure"
    REFUSAL = "refusal"
    UNCLASSIFIED = "unclassified"


CAUSE_TO_FAILURE_TYPE: dict[DistractorCause, FailureType] = {
    DistractorCause.PRIOR_COLOR: FailureType.COLOR_PRIOR_ERROR,
    DistractorCause.LEGEND_SWAP: FailureType.LEGEND_SWAP,
    DistractorCause.WRONG_PANEL: FailureType.WRONG_PANEL_OR_WRONG_X,
    DistractorCause.NEIGHBOR_X: FailureType.WRONG_PANEL_OR_WRONG_X,
    DistractorCause.NEIGHBOR: FailureType.NEIGHBOR_CONFUSION,
    DistractorCause.SINGLE_READING: FailureType.SINGLE_READING_SHORTCUT,
    DistractorCause.OFF_BY_ONE_HOP: FailureType.HOP_OR_NEGATION_ERROR,
    DistractorCause.IGNORED_NEGATION: FailureType.HOP_OR_NEGATION_ERROR,
    DistractorCause.DEAD_END: FailureType.HOP_OR_NEGATION_ERROR,
}


class Distractor(BaseModel):
    """A precomputed wrong answer tied to a specific perceptual/reasoning cause."""

    value: float | int | str
    cause: DistractorCause
    label: str = ""


class EvalCase(BaseModel):
    """Single image-question evaluation unit produced by the task/mutator pipeline."""

    task_id: str
    seed: int
    axis: AxisId
    tier: DifficultyTier
    condition: EvalCondition
    question: str
    image_path: str
    answer_type: AnswerType
    ground_truth: float | int | str
    unit: str | None = None
    abs_tol: float = 0.0
    rel_tol: float = 0.02
    choices: list[str] | dict[str, str] | None = None
    distractors: list[Distractor] = Field(default_factory=list)
    prior_answer: float | int | str | None = None
    mismatched_image_answer: float | int | str | None = None
    scene_graph_hash: str = ""


class ModelSpec(BaseModel):
    """Declared model configuration for evaluation (Section 9)."""

    model_id: str
    provider: str
    role: str = "Evaluated VLM"
    model_version: str = ""
    temperature: float = 0.0
    max_tokens: int = 256
    concurrency_limit: int = 4
    is_mock: bool = False
    conditions: list[EvalCondition] = Field(
        default_factory=lambda: [
            EvalCondition.REAL,
            EvalCondition.BLANK,
            EvalCondition.MISMATCHED,
            EvalCondition.TWIN,
        ]
    )


class NormalizedPrediction(BaseModel):
    """Result of deterministic parsing and normalization of a model response."""

    raw_reply: str
    parse_ok: bool
    is_refusal: bool = False
    parsed_json: dict[str, Any] | None = None
    raw_answer: Any = None
    normalized_answer: float | str | None = None
    normalized_unit: str | None = None
    reported_confidence: float | str | None = None
    parse_error: str | None = None


class EvalRecord(BaseModel):
    """Persisted JSONL record for one (task_id, condition, model_id) evaluation call."""

    task_id: str
    seed: int
    axis: AxisId
    tier: DifficultyTier
    condition: EvalCondition
    model_id: str
    provider: str
    model_version: str
    temperature: float
    prompt_version: str
    cache_key: str
    raw_reply: str
    parsed_json: dict[str, Any] | None = None
    normalized_answer: float | str | None = None
    normalized_unit: str | None = None
    reported_confidence: float | str | None = None
    parse_ok: bool
    is_refusal: bool
    is_correct: bool
    failure_type: FailureType | None = None
    matched_distractor_cause: DistractorCause | None = None
    ground_truth: float | int | str
    answer_type: AnswerType
    latency_ms: float = 0.0
    cached: bool = False
    usage: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class RunSummary(BaseModel):
    """Aggregated evaluation metrics for reporting (Sections 6 & 7)."""

    model_id: str
    total_records: int
    accuracy_real: float | None = None
    accuracy_blank: float | None = None
    accuracy_mismatched: float | None = None
    accuracy_twin: float | None = None
    visual_reliance_delta_blank: float | None = None
    visual_reliance_delta_mismatched: float | None = None
    counterfactual_consistency: float | None = None
    counterfactual_consistency_chance_corrected: float | None = None
    original_only_accuracy: float | None = None
    twin_only_accuracy: float | None = None
    parse_failure_rate: float = 0.0
    refusal_rate: float = 0.0
    failure_taxonomy_counts: dict[str, int] = Field(default_factory=dict)
    by_axis_accuracy: dict[int, float] = Field(default_factory=dict)
    by_tier_accuracy: dict[int, float] = Field(default_factory=dict)
    by_axis_tier_accuracy: dict[str, dict[str, Any]] = Field(default_factory=dict)
    api_error_count: int = 0
