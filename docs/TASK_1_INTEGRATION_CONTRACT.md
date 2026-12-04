# Proposed Task 1 Integration Contract: Scene Graph & Spec-Route Ground Truth

> **STATUS: PROPOSED / NOT YET IMPLEMENTED.**  
> Neither `main` (`486ac4e`) nor `feat/ai-evaluator` (`d8ab595`) currently contains `factory/scene_graph.py`, `factory/ground_truth.py`, `SceneGraph`, or `solve_scene_graph()`. This document is a proposed contract for alignment with the Task 1 owner before Task 2–5 implementation begins.

---

## 1. Proposed Module Paths

- `factory/scene_graph.py` — Canonical `SceneGraph` IR models and deterministic hashing (`compute_scene_graph_hash()`).
- `factory/ground_truth.py` — Spec-route solver `solve_scene_graph(scene: SceneGraph) -> SpecTruth` and distractor generation aligned with `factory/eval_schemas.py`.

---

## 2. Proposed `SceneGraph` Schema Contract

Tasks 2 (Variation Engine), 3 (Procedural Renderer), 4 (Pixel Oracle & Guardrails), and 5 (Anti-Shortcut Controls & Counterfactual Mutator) need a unified, serializable `SceneGraph` (Pydantic v2 `BaseModel`) that captures all visual and semantic parameters without depending on Matplotlib or Pillow pixels:

```python
from __future__ import annotations
from typing import Any, Literal
from pydantic import BaseModel, Field
from factory.eval_schemas import AnswerType, AxisId, DifficultyTier, Distractor

class SeriesSpec(BaseModel):
    series_id: str
    label: str
    color_hex: str                 # Explicit hex so Axis 1 can assign counter-prior colors
    semantic_role: str | None = None  # e.g., "positive", "negative", "neutral"
    linestyle: Literal["solid", "dashed", "dotted"] = "solid"
    marker: str | None = None
    x_values: list[float | str]
    y_values: list[float]

class PanelSpec(BaseModel):
    panel_id: str                  # e.g., "Panel A", "Panel B"
    title: str
    chart_kind: Literal["line", "bar", "scatter", "heatmap"]
    x_label: str = ""
    y_label: str = ""
    y_min: float | None = None
    y_max: float | None = None
    show_value_labels: bool = False  # False for Axis 4 (NON_TEXTUAL_INFERENCE)
    series: list[SeriesSpec] = Field(default_factory=list)

class GraphNodeSpec(BaseModel):
    node_id: str
    label: str
    layer: int = 0
    pos_hint: tuple[float, float] | None = None
    is_start: bool = False
    is_goal: bool = False
    is_dead_end: bool = False

class GraphEdgeSpec(BaseModel):
    source: str
    target: str
    weight: float | int = 1
    condition_label: str = ""
    is_negated: bool = False       # Supports DistractorCause.IGNORED_NEGATION
    color_hex: str = "#1f77b4"
    style: Literal["solid", "dashed"] = "solid"

class QuerySpec(BaseModel):
    template_id: str
    question: str
    answer_type: AnswerType
    unit: str | None = None
    abs_tol: float = 0.0
    rel_tol: float = 0.02
    choices: list[str] | dict[str, str] | None = None
    params: dict[str, Any] = Field(default_factory=dict)  # target x, threshold, hop count, etc.

class SceneGraph(BaseModel):
    task_id: str                   # Base task ID shared across REAL/BLANK/MISMATCHED/TWIN
    seed: int
    axis: AxisId
    tier: DifficultyTier
    panels: list[PanelSpec] = Field(default_factory=list)
    nodes: list[GraphNodeSpec] = Field(default_factory=list)
    edges: list[GraphEdgeSpec] = Field(default_factory=list)
    query: QuerySpec
    metadata: dict[str, Any] = Field(default_factory=dict)

    def canonical_hash(self) -> str:
        """Return deterministic SHA-256 hex digest of the canonical JSON representation."""
        ...
```

### Key Requirements from Tasks 2–5
1. **Immutability / Clean Deep-Copy:** `SceneGraph` must support `model_copy(deep=True)` so Task 5 can apply minimal counterfactual edits for `EvalCondition.TWIN` without mutating the `REAL` `SceneGraph`.
2. **Canonical Hashing:** `canonical_hash()` must serialize with `sort_keys=True` and deterministic float formatting so identical specs yield identical `EvalCase.scene_graph_hash` values across runs and machines.
3. **Axis-Specific Fields:**
   - Axis 1 (`COUNTER_PRIOR_LEGEND`): explicit `color_hex` + `semantic_role` on `SeriesSpec` so Task 5 can swap legend bindings or colors cleanly.
   - Axis 2 (`MULTI_PANEL_CROSS_REF`): `panels` list with distinct `panel_id`s and cross-panel `query.params`.
   - Axis 3 (`DENSE_OVERLAP_GRID`): fine x-grid spacing & overlapping series values.
   - Axis 4 (`NON_TEXTUAL_INFERENCE`): `show_value_labels=False` enforced on `PanelSpec`.
   - Axis 5 (`DIRECTED_GRAPH_TRACING`): `nodes` and `edges` with `is_negated`, `weight`, and `is_dead_end`.

---

## 3. Proposed `solve_scene_graph()` & `Distractor` Contract

```python
from pydantic import BaseModel, Field
from factory.eval_schemas import AnswerType, Distractor

class SpecTruth(BaseModel):
    """Output of Task 1's pure spec-route ground truth solver."""
    question: str
    answer_type: AnswerType
    ground_truth: float | int | str
    unit: str | None = None
    abs_tol: float = 0.0
    rel_tol: float = 0.02
    choices: list[str] | dict[str, str] | None = None
    distractors: list[Distractor] = Field(default_factory=list)
    prior_answer: float | int | str | None = None
    scene_graph_hash: str

def solve_scene_graph(scene: SceneGraph) -> SpecTruth:
    """Compute ground_truth, prior_answer, and cause-tagged Distractors from SceneGraph alone."""
    ...
```

### `Distractor` Interface (Already Defined in `factory/eval_schemas.py:46-93`)
Task 1's solver must emit `factory.eval_schemas.Distractor` objects using `factory.eval_schemas.DistractorCause`:
- Axis 1: `DistractorCause.PRIOR_COLOR`, `DistractorCause.LEGEND_SWAP` (and `prior_answer` set to the `PRIOR_COLOR` value so `mock/prior-only` triggers `FailureType.COLOR_PRIOR_ERROR` as verified in `tests/test_evaluator.py:221-225`).
- Axis 2: `DistractorCause.WRONG_PANEL`, `DistractorCause.NEIGHBOR_X`.
- Axis 3: `DistractorCause.NEIGHBOR`, `DistractorCause.NEIGHBOR_X`.
- Axis 4: `DistractorCause.SINGLE_READING`.
- Axis 5: `DistractorCause.OFF_BY_ONE_HOP`, `DistractorCause.IGNORED_NEGATION`, `DistractorCause.DEAD_END`.

---

## 4. Concrete Example Input / Output (Proposed)

### Example Input (`SceneGraph`, Axis 1, Tier 1)
```json
{
  "task_id": "ax1_t1_001",
  "seed": 7,
  "axis": 1,
  "tier": 1,
  "panels": [
    {
      "panel_id": "main",
      "title": "Quarterly Performance",
      "chart_kind": "line",
      "x_label": "Quarter",
      "y_label": "Index",
      "show_value_labels": false,
      "series": [
        {
          "series_id": "s1",
          "label": "Growth",
          "semantic_role": "positive",
          "color_hex": "#D62728",
          "x_values": ["Q1", "Q2", "Q3", "Q4"],
          "y_values": [20.0, 52.0, 61.0, 70.0]
        },
        {
          "series_id": "s2",
          "label": "Deficit",
          "semantic_role": "negative",
          "color_hex": "#2CA02C",
          "x_values": ["Q1", "Q2", "Q3", "Q4"],
          "y_values": [35.0, 42.0, 55.0, 60.0]
        },
        {
          "series_id": "s3",
          "label": "Margin",
          "semantic_role": "neutral",
          "color_hex": "#1F77B4",
          "x_values": ["Q1", "Q2", "Q3", "Q4"],
          "y_values": [15.0, 28.0, 40.0, 51.0]
        }
      ]
    }
  ],
  "query": {
    "template_id": "first_to_reach_threshold",
    "question": "Which series reaches 50 first?",
    "answer_type": "discrete",
    "choices": ["Growth", "Deficit", "Margin"],
    "params": {"threshold": 50.0}
  }
}
```

### Example Output (`SpecTruth`)
```json
{
  "question": "Which series reaches 50 first?",
  "answer_type": "discrete",
  "ground_truth": "Growth",
  "unit": null,
  "abs_tol": 0.0,
  "rel_tol": 0.02,
  "choices": ["Growth", "Deficit", "Margin"],
  "distractors": [
    {"value": "Deficit", "cause": "prior_color", "label": "Green series prior"},
    {"value": "Margin", "cause": "legend_swap", "label": "Blue baseline series"}
  ],
  "prior_answer": "Deficit",
  "scene_graph_hash": "<sha256-hex>"
}
```

### Open Questions for Task 1 Contributor
1. Do you already have `factory/scene_graph.py` or `factory/ground_truth.py` drafted locally, and do your field names match this proposal?
2. Should `solve_scene_graph()` also compute `mismatched_image_answer` given a `(question_scene, image_scene)` pair, or should Task 5 compute that using `solve_scene_graph()` on a hybridized `SceneGraph`?
