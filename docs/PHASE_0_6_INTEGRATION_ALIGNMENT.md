# PrismEval — Phase 0.6 Integration Alignment Handoff

**Date:** 2026-12-04  
**Branch:** `feat/ai-evaluator`  
**Purpose:** Concise teammate handoff to lock integration contracts with **Task 1** and **Task 6** before implementing **Task 2 (Task Variation Engine)** through **Task 7**.

> **Status Legend**  
> - **`[FROZEN — EXISTING]`**: Implemented in `factory/eval_schemas.py` (`d8ab595`). Do not break.  
> - **`[PROPOSED — UNAPPROVED]`**: Proposed convention/interface requiring teammate sign-off before implementation.

---

## 1. Proposed `SceneGraph` Schema & `solve_scene_graph()` Signature (Task 1) `[PROPOSED — UNAPPROVED]`

Neither `main` (`486ac4e`) nor `feat/ai-evaluator` (`d8ab595`) currently contains `factory/scene_graph.py` or `factory/ground_truth.py`. Below is the proposed interface required by Task 2 (Variation Engine), Task 3 (Renderer), Task 4 (Pixel Oracle), and Task 5 (Counterfactual Mutator):

### 1.1 Module Locations `[PROPOSED — UNAPPROVED]`
- `factory/scene_graph.py` — Canonical Pydantic v2 `SceneGraph` IR + deterministic `canonical_hash() -> str`.
- `factory/ground_truth.py` — Pure spec-route solver `solve_scene_graph(scene: SceneGraph) -> SpecTruth`.

### 1.2 Proposed `SceneGraph` Models `[PROPOSED — UNAPPROVED]`
```python
class SeriesSpec(BaseModel):
    series_id: str
    label: str
    color_hex: str                          # Explicit hex (Axis 1 counter-prior bindings)
    semantic_role: str | None = None        # e.g., "positive", "negative", "neutral"
    linestyle: Literal["solid", "dashed", "dotted"] = "solid"
    marker: str | None = None
    x_values: list[float | str]
    y_values: list[float]

class PanelSpec(BaseModel):
    panel_id: str                           # e.g., "Panel A", "Panel B"
    title: str
    chart_kind: Literal["line", "bar", "scatter", "heatmap"]
    x_label: str = ""
    y_label: str = ""
    y_min: float | None = None
    y_max: float | None = None
    show_value_labels: bool = False         # Must be False for Axis 4 (NON_TEXTUAL_INFERENCE)
    series: list[SeriesSpec] = Field(default_factory=list)

class GraphNodeSpec(BaseModel):
    node_id: str
    label: str
    layer: int = 0
    pos_hint: tuple[float, float] | None = None
    is_start: bool = False
    is_goal: bool = False
    is_dead_end: bool = False               # Supports DistractorCause.DEAD_END

class GraphEdgeSpec(BaseModel):
    source: str
    target: str
    weight: float | int = 1
    condition_label: str = ""
    is_negated: bool = False                # Supports DistractorCause.IGNORED_NEGATION
    color_hex: str = "#1f77b4"
    style: Literal["solid", "dashed"] = "solid"

class QuerySpec(BaseModel):
    template_id: str
    question: str
    answer_type: AnswerType                 # [FROZEN] factory.eval_schemas.AnswerType
    unit: str | None = None
    abs_tol: float = 0.0
    rel_tol: float = 0.02
    choices: list[str] | dict[str, str] | None = None
    params: dict[str, Any] = Field(default_factory=dict)

class SceneGraph(BaseModel):
    task_id: str                            # Shared base task_id across REAL/BLANK/MISMATCHED/TWIN
    seed: int
    axis: AxisId                            # [FROZEN] factory.eval_schemas.AxisId
    tier: DifficultyTier                    # [FROZEN] factory.eval_schemas.DifficultyTier
    panels: list[PanelSpec] = Field(default_factory=list)
    nodes: list[GraphNodeSpec] = Field(default_factory=list)
    edges: list[GraphEdgeSpec] = Field(default_factory=list)
    query: QuerySpec
    metadata: dict[str, Any] = Field(default_factory=dict)

    def canonical_hash(self) -> str: ...    # Deterministic SHA-256 hex digest (sort_keys=True)
```

- **Mutator Requirement (Task 5):** `SceneGraph` must support `model_copy(deep=True)` so Task 5 can apply minimal semantic mutations for `EvalCondition.TWIN` and re-compute `canonical_hash()` without mutating the `REAL` scene graph.

### 1.3 Proposed `solve_scene_graph()` Signature `[PROPOSED — UNAPPROVED]`
```python
def solve_scene_graph(scene: SceneGraph) -> SpecTruth:
    """Compute ground_truth, prior_answer, and cause-tagged Distractors from SceneGraph alone."""
```

---

## 2. Ground-Truth & Distractor Interfaces Required by Task 2

### 2.1 `SpecTruth` Output Model `[PROPOSED — UNAPPROVED]`
```python
class SpecTruth(BaseModel):
    question: str
    answer_type: AnswerType                 # [FROZEN]
    ground_truth: float | int | str
    unit: str | None = None
    abs_tol: float = 0.0
    rel_tol: float = 0.02
    choices: list[str] | dict[str, str] | None = None
    distractors: list[Distractor] = Field(default_factory=list)  # [FROZEN]
    prior_answer: float | int | str | None = None
    scene_graph_hash: str
```

### 2.2 `Distractor`, `DistractorCause`, & `FailureType` `[FROZEN — EXISTING]`
Defined in `factory/eval_schemas.py`:
- **`Distractor`**: `{value: float | int | str, cause: DistractorCause, label: str = ""}`
- **`DistractorCause` -> `FailureType` (`CAUSE_TO_FAILURE_TYPE`)**:
  - `PRIOR_COLOR` (`"prior_color"`) -> `COLOR_PRIOR_ERROR` (`"color_prior_error"`)
  - `LEGEND_SWAP` (`"legend_swap"`) -> `LEGEND_SWAP` (`"legend_swap"`)
  - `WRONG_PANEL` (`"wrong_panel"`) -> `WRONG_PANEL_OR_WRONG_X` (`"wrong_panel_or_wrong_x"`)
  - `NEIGHBOR_X` (`"neighbor_x"`) -> `WRONG_PANEL_OR_WRONG_X` (`"wrong_panel_or_wrong_x"`)
  - `NEIGHBOR` (`"neighbor"`) -> `NEIGHBOR_CONFUSION` (`"neighbor_confusion"`)
  - `SINGLE_READING` (`"single_reading"`) -> `SINGLE_READING_SHORTCUT` (`"single_reading_shortcut"`)
  - `OFF_BY_ONE_HOP` (`"off_by_one_hop"`) -> `HOP_OR_NEGATION_ERROR` (`"hop_or_negation_error"`)
  - `IGNORED_NEGATION` (`"ignored_negation"`) -> `HOP_OR_NEGATION_ERROR` (`"hop_or_negation_error"`)
  - `DEAD_END` (`"dead_end"`) -> `HOP_OR_NEGATION_ERROR` (`"hop_or_negation_error"`)
- **Grader-only `FailureType` values:** `FORMAT_OR_PARSE_FAILURE`, `REFUSAL`, `UNCLASSIFIED`.
- **Evaluator Mock Constraint:** For Axis 1, `SpecTruth.prior_answer` must align with the `PRIOR_COLOR` distractor so `mock/prior-only` emits `color_prior_error` (already asserted in `tests/test_evaluator.py`).

---

## 3. Proposed CLI, Manifest, Image, Log & Report Conventions (Task 6) `[PROPOSED — UNAPPROVED]`

All paths below are relative to repository root (`outputs/` is kept committed per `.gitignore`):

| Component | Proposed Convention `[PROPOSED — UNAPPROVED]` | Producer / Consumer |
|---|---|---|
| **CLI Entrypoint** | `python -m prismeval` (subcommands: `generate`, `eval`, `report`, `inspect`, `preflight`) | Task 6 CLI / Task 7 Packaging |
| **Task Manifest** | `outputs/cases_manifest.jsonl` (one `EvalCase.model_dump_json()` per line) | Produced by Task 5; read by `Evaluator` & Task 6 |
| **Rendered Images** | `outputs/images/{task_id}_{condition}.png` (`EvalCase.image_path` as portable POSIX relative path) | Produced by Tasks 3 & 5; read by `Evaluator` & Task 6 Inspector |
| **Evaluation Logs** | `outputs/logs/<run_name>.jsonl` (one `EvalRecord.model_dump_json()` per line) | Produced by `Evaluator.run_evaluation()`; read by Task 6 Reporter |
| **Oracle Audits** | `outputs/oracle/oracle_report.jsonl` | Produced by Task 4 Pixel Oracle; read by Task 6 Inspector |
| **Reports** | `outputs/reports/<run_name>_summary.json`, `outputs/reports/<run_name>_report.md` | Produced by Task 6 Reporter from `RunSummary` (`[FROZEN]`) |
| **Render Metadata** | `outputs/metadata/{task_id}_{condition}.json` (or `scene_metadata.jsonl`) | Produced by Tasks 1/3/5; read by Task 4 & Task 6 Inspector |

**Frozen Reporting Schemas (`factory/eval_schemas.py`):** `EvalCase`, `EvalRecord`, `RunSummary`.

---

## 4. Benchmark Configuration & Exact Axis Enums

### 4.1 Exact Enums `[FROZEN — EXISTING]` (`factory/eval_schemas.py`)
- **`AxisId(int, Enum)`**:
  1. `COUNTER_PRIOR_LEGEND = 1`
  2. `MULTI_PANEL_CROSS_REF = 2`
  3. `DENSE_OVERLAP_GRID = 3`
  4. `NON_TEXTUAL_INFERENCE = 4`
  5. `DIRECTED_GRAPH_TRACING = 5`
- **`DifficultyTier(int, Enum)`**: `TIER_1 = 1`, `TIER_2 = 2`, `TIER_3 = 3`
- **`EvalCondition(str, Enum)`**: `REAL = "real"`, `BLANK = "blank"`, `MISMATCHED = "mismatched"`, `TWIN = "twin"`
- **`AnswerType(str, Enum)`**: `NUMERIC = "numeric"`, `DISCRETE = "discrete"`

*(Note: No separate prose technical specification file exists in the repository; axis semantics come strictly from `factory/eval_schemas.py` and `tests/test_evaluator.py`.)*

### 4.2 Provisional 180-Base-Task Allocation `[PROPOSED — UNAPPROVED]`
- **Target:** `5 axes × 3 tiers × 12 base tasks = 180 base tasks`.
- **Full Condition Expansion:** `180 REAL` + `180 BLANK` + `180 MISMATCHED` + `180 TWIN` = **`720` total `EvalCase` records** (`144` per axis, `36` per axis per condition).
- **Separate Identifiability Rules:**
  - Base `task_id`: `ax{axis.value}_t{tier.value}_{idx:03d}` shared across all 4 conditions so `Evaluator` deduplicates by `(task_id, condition, model_id)` and `grader.summarize_model_records` pairs `(REAL, TWIN)` by `task_id`.
  - `BLANK` and `MISMATCHED` retain the `REAL` `ground_truth` (with `mismatched_image_answer` populated on `MISMATCHED`) so `accuracy_blank` and `accuracy_mismatched` measure anti-shortcut failure against `REAL` truth.
  - `TWIN` updates `ground_truth`, `distractors`, `image_path`, and `scene_graph_hash` from the counterfactual mutation.

---

## 5. Exact Decisions Needed Before Task 2 Implementation

### From Task 1 Teammate
1. **Approve or revise `SceneGraph` & `SpecTruth` schema:** Do you already have `factory/scene_graph.py` / `factory/ground_truth.py`, or do you approve the proposed `SeriesSpec`, `PanelSpec`, `GraphNodeSpec`, `GraphEdgeSpec`, `QuerySpec`, `SceneGraph`, `SpecTruth`, and `solve_scene_graph(scene) -> SpecTruth` contract?
2. **Confirm `canonical_hash()` & `model_copy(deep=True)`:** Confirm `SceneGraph` supports deterministic canonical SHA-256 hashing and deep-copy mutation for Task 5 twins.
3. **`mismatched_image_answer` ownership:** Confirm whether `solve_scene_graph()` will accept a mismatched-image query case or whether Task 5 should compute `mismatched_image_answer` by evaluating `query` against the target image's `SceneGraph`.
4. **Axis 1–5 query templates & prose rules:** Provide/confirm exact per-axis template definitions and tier scaling rules (if any external technical spec exists outside Git).

### From Task 6 Teammate
1. **Approve CLI entrypoint:** Confirm `python -m prismeval` (and subcommands `generate`, `eval`, `report`, `inspect`, `preflight`) and whether a `prismeval/__main__.py` wrapper over `factory/cli.py` is desired.
2. **Approve `outputs/` layout:** Confirm `outputs/cases_manifest.jsonl`, `outputs/images/`, `outputs/logs/`, `outputs/oracle/`, `outputs/reports/`, and `outputs/metadata/`.
3. **Confirm path & reporter expectations:** Confirm `EvalCase.image_path` should be repo-relative POSIX (`outputs/images/...png`) and whether `report` consumes `outputs/logs/*.jsonl` + `outputs/cases_manifest.jsonl` directly.

### Shared Project Decisions (All Contributors)
1. **Approve provisional benchmark scale:** Confirm `5 × 3 × 12 = 180` base tasks (`720` total `EvalCase` records).
2. **Repo hygiene (`requirements.txt` & `.venv/`):** Approve resolving the `pillow==12.0.0` vs `streamlit==1.44.0` pin conflict and UTF-16 LE encoding in `requirements.txt`, plus untracking the non-portable `.venv/` committed in `486ac4e`.
