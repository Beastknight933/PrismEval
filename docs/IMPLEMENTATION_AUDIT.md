# PrismEval — Phase 0 Implementation Audit

**Audit Date:** 2026-12-04  
**Target Branch:** `feat/ai-evaluator`  
**Scope:** Read-only audit of existing repository, interface contracts, integration boundaries with Tasks 1 & 6, and architecture plan for assigned Tasks 2, 3, 4, 5, and 7.

---

## 1. Environment & Git State Findings

| Check | Observed State | Impact / Action Needed |
|---|---|---|
| Git repository (`.git`) | **Not present** in workspace root or parent directory (`git status` fails with `fatal: not a git repository`). Workspace directory name is `PrismEval-feat-ai-evaluator`, indicating an extracted GitHub branch archive rather than a `git clone`. | Cannot inspect commit history, branches, or `git diff` locally. Before committing or opening PRs on `feat/ai-evaluator`, initialize/sync against the remote clone without overwriting local files. |
| Project `.venv` | **Broken on this host.** `.venv/pyvenv.cfg` points to `home = C:\Program Files\Python311` from `C:\Users\KIIT\OneDrive\Documents\GitHub\PrismEval\.venv`. `.venv\Scripts\pip.exe` is also blocked by Windows Application Control policy. | Do not rely on the bundled `.venv`. |
| System Python (`python`) | Python `3.14.8` at `C:\Python314\python.exe` (also Python `3.12` via `py -3.12`). | Running `python -m pytest -v` on Python `3.14.8` succeeds: **82 passed in 0.31s**. |
| Installed Dependencies | `matplotlib==3.11.2`, `pillow==12.3.0`, `networkx==3.7`, `numpy==2.5.4`, `pydantic==2.14.0`, `pytest==9.1.1`, `streamlit==1.66.0`, `scipy==1.18.1` are installed in Python 3.14. **`litellm` is NOT installed** in Python 3.14 or 3.12. | Keyless mock evaluation and rendering libraries work today; `litellm` must be installed (or a fresh venv created from `requirements.txt`) before live VLM evaluation in Task 7. |
| Documentation | **No `README.md`, `docs/`, or `outputs/` exist** in the repository yet. | Spec details outside existing code/comments (e.g., exact question wording per axis, submission format) require confirmation or alignment with teammates. |

---

## 2. Actual Repository Structure

```text
PrismEval-feat-ai-evaluator/
├── .gitattributes                 # Auto LF normalization
├── .gitignore                     # Ignores caches, .venv, .env; explicitly notes keeping outputs/ committed
├── .venv/                         # Non-portable Python 3.11 venv from another machine (do not use)
├── pyproject.toml                 # Project metadata ("prismeval" 0.1.0, python >=3.11, pytest config)
├── requirements.txt               # FastAPI/SQLAlchemy deps + matplotlib, pillow, networkx, numpy, litellm, pytest, streamlit
├── factory/
│   ├── __init__.py                # Package docstring only
│   ├── eval_schemas.py            # 208 lines — Pydantic schemas, enums, failure taxonomy mapping
│   ├── evaluator.py               # 546 lines — Async Evaluator, caching, backoff, JSONL resume, mock VLMs
│   ├── grader.py                  # 253 lines — Hybrid tolerance grader, distractor matcher, RunSummary aggregator
│   ├── models_config.py           #  70 lines — KEYLESS_MOCK_MODELS & DEFAULT_LIVE_MODELS presets
│   └── normalizer.py              # 455 lines — Deterministic JSON parser, refusal detector, numeric/discrete normalizer
└── tests/
    ├── test_evaluator.py          # 333 lines — 5 test functions (13 parametrized items)
    └── test_normalizer.py         # 151 lines — 5 test functions (69 parametrized items)
```

---

## 3. Existing Implemented Functionality

### 3.1 `factory/eval_schemas.py`
Defines all core evaluation contracts and taxonomy enums:
- **Axes (`AxisId`):** `1` (`COUNTER_PRIOR_LEGEND`), `2` (`MULTI_PANEL_CROSS_REF`), `3` (`DENSE_OVERLAP_GRID`), `4` (`NON_TEXTUAL_INFERENCE`), `5` (`DIRECTED_GRAPH_TRACING`).
- **Tiers (`DifficultyTier`):** `1` (`TIER_1`), `2` (`TIER_2`), `3` (`TIER_3`).
- **Conditions (`EvalCondition`):** `"real"`, `"blank"`, `"mismatched"`, `"twin"`.
- **Answer types (`AnswerType`):** `"numeric"`, `"discrete"`.
- **Failure taxonomy (`DistractorCause` -> `FailureType` via `CAUSE_TO_FAILURE_TYPE`):**
  - `prior_color` -> `color_prior_error`
  - `legend_swap` -> `legend_swap`
  - `wrong_panel`, `neighbor_x` -> `wrong_panel_or_wrong_x`
  - `neighbor` -> `neighbor_confusion`
  - `single_reading` -> `single_reading_shortcut`
  - `off_by_one_hop`, `ignored_negation`, `dead_end` -> `hop_or_negation_error`
  - Plus grader-only statuses: `format_or_parse_failure`, `refusal`, `unclassified`.
- **Models:** `Distractor`, `EvalCase`, `ModelSpec`, `NormalizedPrediction`, `EvalRecord`, `RunSummary`.

### 3.2 `factory/normalizer.py`
Deterministic structured-JSON extraction and answer normalization (`parse_and_normalize`):
- Extracts JSON objects from raw text, markdown code fences, prose-embedded `{...}`, and tolerates trailing commas.
- Detects abstentions/refusals (`is_refusal_text`) across exact tokens (`n/a`, `na`, `unknown`, `none`, `refuse`, `refused`, `indeterminate`) and 24 refusal phrases (`cannot determine`, `image is blank`, etc.).
- Normalizes numeric replies (`normalize_numeric_answer`): Unicode minus signs (`U+2212`, `U+2013`, `U+2014`, `U+2012`, `U+FE63`, `U+FF0D`), thousands commas, `~`/`≈`/`about`, leading currency symbols, `k`/`K`/`M`/`B` magnitude suffixes (explicitly guarding lowercase `m` / `ms` / `Mbps` / `MHz`), scientific notation, and percent-vs-fraction alignment (`%` <-> `fraction`/`ratio`).
- Normalizes discrete replies (`normalize_discrete_answer`): whitespace/case canonicalization and option-letter resolution (`"A"`, `"(C)"`, `"Option B"`, `"A) Growth"`, `"B: Deficit"` against `list[str]` or `dict[str, str]` `choices`).

### 3.3 `factory/grader.py`
- **`numeric_matches`:** Hybrid tolerance `|pred - truth| <= max(abs_tol, rel_tol * |truth|)` (default `abs_tol=0.0`, `rel_tol=0.02`).
- **`match_distractor`:** Sequentially checks `case.distractors` using the same tolerance/canonicalization logic as ground truth.
- **`grade_prediction`:** Returns `(is_correct, failure_type, matched_distractor_cause)`. Refusals always grade incorrect (`False, FailureType.REFUSAL, None`); parse failures map to `FORMAT_OR_PARSE_FAILURE`; unmatched wrong answers map to `UNCLASSIFIED`.
- **`summarize_model_records`:** Computes `accuracy_real`, `accuracy_blank`, `accuracy_mismatched`, `accuracy_twin`, `visual_reliance_delta_blank`, `visual_reliance_delta_mismatched`, paired `(REAL, TWIN)` `counterfactual_consistency`, `counterfactual_consistency_chance_corrected` (for discrete choices with $K \ge 2$ using $p_{\text{pair}} = 1/K^2$), `original_only_accuracy`, `twin_only_accuracy`, `parse_failure_rate`, `refusal_rate`, `failure_taxonomy_counts`, and per-axis / per-tier / per-(axis, tier) accuracies.

### 3.4 `factory/evaluator.py`
- **`Evaluator`:** Async evaluation runner using `litellm.acompletion` at `temperature=0.0` (injectable `completion_fn` and `sleep_fn` for tests).
- **Prompting (`PROMPT_VERSION = "v1.0"`):** Builds multimodal messages (`SYSTEM_PROMPT` + text prompt + base64 `data:image/<ext>;base64,...` URI) without leaking `ground_truth` or `distractors`.
- **Caching (`ResponseCache`):** Content-hash SHA-256 over `(prompt_version, model_id, temperature, prompt_text, image_sha256)`.
- **Resilience & Resume:** Per-provider `asyncio.Semaphore(concurrency_limit)`, exponential backoff with jitter (`RetryConfig`), and append-only JSONL logging (`load_completed_records`). Records with `error is not None` are automatically retried on `resume=True`.
- **Keyless Mocks (`_mock_model_response`):**
  - `mock/perfect-oracle`: returns `"cannot determine"` for `BLANK`, `mismatched_image_answer` (or `"cannot determine"`) for `MISMATCHED`, and `ground_truth` for `REAL` & `TWIN`.
  - `mock/prior-only`: returns `prior_answer` (fallback: `distractors[0].value` -> first choice -> `0.0`/`"unknown"`).
  - `mock/random-guesser`: seeded SHA-256 deterministic sampling over choices/distractor range.

### 3.5 `factory/models_config.py`
- `KEYLESS_MOCK_MODELS`: `mock/perfect-oracle`, `mock/random-guesser`, `mock/prior-only`.
- `DEFAULT_LIVE_MODELS`: `openai/gpt-4o` (all 4 conditions), `anthropic/claude-3-7-sonnet-latest` (all 4 conditions), `gemini/gemini-2.5-flash` (`REAL` and `TWIN` only).

### 3.6 `tests/`
- `tests/test_evaluator.py`: Tests all 9 `DistractorCause -> FailureType` mappings, near-zero hybrid tolerance, keyless mock end-to-end metrics, caching/resume/backoff retries, and error-record re-evaluation.
- `tests/test_normalizer.py`: 69 adversarial test cases covering numeric formatting, Unicode minuses, units, option-letter parsing, refusals, and malformed inputs.

---

## 4. Existing Dependency & Interface Contracts

### 4.1 `EvalCase` (`factory/eval_schemas.py:95-115`)
| Field | Type | Default | Consumer(s) & Semantics |
|---|---|---|---|
| `task_id` | `str` | required | Unique task identifier shared across its `REAL`/`BLANK`/`MISMATCHED`/`TWIN` variants; used to pair `REAL` and `TWIN` in `summarize_model_records` and deduplicate in `Evaluator.run_evaluation`. |
| `seed` | `int` | required | Deterministic RNG seed for reproducibility & `random-guesser`. |
| `axis` | `AxisId` (`1..5`) | required | Axis grouping in `RunSummary.by_axis_accuracy`. |
| `tier` | `DifficultyTier` (`1..3`) | required | Tier grouping in `RunSummary.by_tier_accuracy`. |
| `condition` | `EvalCondition` | required | `"real"`, `"blank"`, `"mismatched"`, or `"twin"`. |
| `question` | `str` | required | Prompt question shown to the VLM. |
| `image_path` | `str` | required | Filesystem path to the rendered PNG for this `(task_id, condition)`. Must exist on disk for cache hashing and base64 encoding. |
| `answer_type` | `AnswerType` | required | `"numeric"` or `"discrete"`. |
| `ground_truth` | `float \| int \| str` | required | Expected answer for `REAL` / `TWIN`. Note: for `BLANK` and `MISMATCHED`, `test_evaluator.py` keeps the `REAL` `ground_truth` so `oracle` scores `0.0` when abstaining or reading the mismatched chart. |
| `unit` | `str \| None` | `None` | Expected numeric unit passed to `parse_and_normalize` and `build_user_prompt`. |
| `abs_tol` | `float` | `0.0` | Absolute grading tolerance. |
| `rel_tol` | `float` | `0.02` | Relative grading tolerance (2% default). |
| `choices` | `list[str] \| dict[str, str] \| None` | `None` | Discrete options; used for option-letter normalization and chance-corrected CF consistency. |
| `distractors` | `list[Distractor]` | `[]` | Ordered cause-tagged wrong answers (`value`, `cause: DistractorCause`, `label`). |
| `prior_answer` | `float \| int \| str \| None` | `None` | Answer used by `mock/prior-only`; for Axis 1 should align with `DistractorCause.PRIOR_COLOR`. |
| `mismatched_image_answer` | `float \| int \| str \| None` | `None` | Answer visible in the mismatched image; used by `mock/perfect-oracle` under `EvalCondition.MISMATCHED`. |
| `scene_graph_hash` | `str` | `""` | Deterministic hash of the underlying Scene Graph (from Task 1) linking rendered/mutated cases back to spec-route truth. |

### 4.2 `EvalRecord`, `ModelSpec`, `Distractor`, `FailureType`
- **`Distractor`**: `{value: float | int | str, cause: DistractorCause, label: str = ""}`.
- **`ModelSpec`**: `{model_id, provider, role, model_version, temperature=0.0, max_tokens=256, concurrency_limit=4, is_mock=False, conditions=[REAL, BLANK, MISMATCHED, TWIN]}`.
- **`EvalRecord`**: Persists `(task_id, seed, axis, tier, condition, model_id, provider, model_version, temperature, prompt_version, cache_key, raw_reply, parsed_json, normalized_answer, normalized_unit, reported_confidence, parse_ok, is_refusal, is_correct, failure_type, matched_distractor_cause, ground_truth, answer_type, latency_ms, cached, usage, error, timestamp_utc)`.
- **`FailureType`**: 9 values (`color_prior_error`, `legend_swap`, `wrong_panel_or_wrong_x`, `neighbor_confusion`, `single_reading_shortcut`, `hop_or_negation_error`, `format_or_parse_failure`, `refusal`, `unclassified`).

---

## 5. How Generated Task Cases Flow Into the Existing Evaluator

1. **Task 1 + Task 2** produce parameterized `SceneGraph` objects across `(AxisId 1..5, DifficultyTier 1..3, seed)` and compute spec-route ground truth (`ground_truth`, `distractors`, `prior_answer`, `scene_graph_hash`).
2. **Task 3 (Procedural Renderer)** renders each `REAL` `SceneGraph` to a deterministic PNG on disk (plus structured layout/pixel metadata: bounding boxes, legend swatches, tick positions, node/edge coordinates, visual hash).
3. **Task 4 (Pixel Oracle & Guardrails)** reads ONLY the rendered PNG + layout/oracle probes (or pixel-level inspection) to independently verify visual legibility (no text overlap/clipping, minimum contrast, distinct colors, unoccluded labels) and pixel-route answer consistency against Task 1's spec-route ground truth. Failing cases are rejected or flagged/regenerated before entering the evaluation manifest.
4. **Task 5 (Anti-Shortcut Controls & Counterfactual Mutator)** expands each verified base task into **4 `EvalCase` records sharing the same `task_id`**:
   - `EvalCondition.REAL`: original question + original rendered PNG + `ground_truth`.
   - `EvalCondition.BLANK`: same question + rendered blank/control PNG (e.g., blank canvas or axes-only frame) + original `ground_truth` (so abstention grades `is_correct=False`, `is_refusal=True`, driving `accuracy_blank` low and `visual_reliance_delta_blank` high).
   - `EvalCondition.MISMATCHED`: same question + PNG from a different valid scene (`mismatched_image_answer` populated with what that other image shows for this question, when applicable) + original `ground_truth`.
   - `EvalCondition.TWIN`: counterfactual mutation of the `SceneGraph` (e.g., swapped legend bindings, shifted peak, flipped edge weight/negation, altered panel) -> re-solved via Task 1 spec-route solver -> re-rendered via Task 3 -> re-verified via Task 4 -> emitted with the twin `image_path`, updated `ground_truth`, updated `distractors`, and updated `scene_graph_hash`.
5. **Evaluator Execution:** `Evaluator.run_evaluation(cases, models, log_path=..., resume=True)` iterates `(case, spec)` filtered by `spec.conditions`, reads `case.image_path` bytes, computes `cache_key`, calls mock or `litellm`, normalizes via `parse_and_normalize`, grades via `grade_prediction`, appends `EvalRecord` JSONL lines, and returns `(records, summaries)` via `summarize_model_records`.

---

## 6. Interfaces Required from Teammates (Task 1 & Task 6)

### 6.1 Required from Task 1 (Scene Graph & Spec-Route Ground Truth)
To avoid tight coupling or duplicate logic, Task 1 should expose a clean, documented contract in `factory/` (e.g., `factory/scene_graph.py` and `factory/spec_oracle.py`, or equivalent):
1. **Canonical `SceneGraph` Schema (Pydantic v2 `BaseModel`):**
   - Fields covering all 5 axes:
     - Axis 1 (`COUNTER_PRIOR_LEGEND`): series data, semantic labels (e.g., `"Growth"`, `"Deficit"`), intentionally counter-prior color/style assignments (e.g., `"Growth"` in red, `"Deficit"` in green), legend order.
     - Axis 2 (`MULTI_PANEL_CROSS_REF`): multi-panel list/grid (panel IDs, shared or distinct axes, cross-panel reference rules).
     - Axis 3 (`DENSE_OVERLAP_GRID`): dense series/grid points, closely spaced x-ticks/bars/lines, target coordinate vs neighbor coordinates.
     - Axis 4 (`NON_TEXTUAL_INFERENCE`): multi-step visual comparison/aggregation/thresholding without explicit value annotations on bars/points.
     - Axis 5 (`DIRECTED_GRAPH_TRACING`): `networkx`-compatible nodes, directed edges, edge weights/conditions/negation markers, start/target nodes, dead-end branches.
   - Deterministic canonical serialization + `compute_scene_graph_hash() -> str` (SHA-256 of canonical JSON).
   - Deep-copy / immutable mutation support so Task 5 can derive a `TWIN` graph cleanly.
2. **Spec-Route Ground Truth Interface:**
   - `solve_scene_graph(scene: SceneGraph) -> SpecTruth` returning:
     - `question: str`, `answer_type: AnswerType`, `ground_truth: float | int | str`, `unit: str | None`, `abs_tol: float`, `rel_tol: float`, `choices: list[str] | dict[str, str] | None`, `distractors: list[Distractor]`, `prior_answer: float | int | str | None`.
   - Must tag every `Distractor` with the appropriate `DistractorCause` so `grader.py`'s `CAUSE_TO_FAILURE_TYPE` works automatically.

### 6.2 Required from Task 6 (Reporter, CLI & Inspector UI)
Tasks 2–5 and especially Task 7 (`outputs/`, packaging, live eval runner) need stable handoff contracts with Task 6:
1. **Artifact / File Formats:**
   - Task manifest JSON/JSONL of `list[EvalCase]` (e.g., `outputs/cases_manifest.json` or `.jsonl`).
   - Evaluation records JSONL (`outputs/eval_records.jsonl` — `EvalRecord.model_dump_json()` per line, already defined by `Evaluator.run_evaluation`).
   - Summaries JSON (`outputs/run_summaries.json` — `list[RunSummary]`).
   - Guardrail / Pixel Oracle audit report JSON (optional metadata for Inspector UI).
2. **CLI & Reporter Entrypoints:**
   - Expected module path / Click command name (e.g., `factory/cli.py` with `generate`, `eval`, `report`, `inspect` subcommands) and `pyproject.toml` `[project.scripts]` entrypoint name.
   - Reporter function signature accepting `(records: list[EvalRecord], summaries: list[RunSummary], cases: list[EvalCase] | None, output_dir: Path)`.
3. **Inspector UI Assumptions:**
   - Whether Streamlit UI reads `image_path` relative to repo root or absolute paths (important: `EvalCase.image_path` should store portable POSIX-style relative paths like `outputs/images/...png` rather than machine-specific Windows paths).

---

## 7. Missing Functionality for Assigned Tasks (2, 3, 4, 5, 7)

| Task | Status | Missing Components to Implement |
|---|---|---|
| **Task 2: Task Variation Engine** | **0% implemented** | Parameterized generator across all `AxisId` (1–5) × `DifficultyTier` (1–3) with deterministic seed allocation; tier difficulty scaling (e.g., more series/panels/grid density/hops/negations from Tier 1 -> Tier 3); counter-prior color/label pairings; multi-panel cross-ref builders; dense grid builders; non-textual inference builders; directed graph builders; manifest export (`list[EvalCase]` / `SceneGraph` specs). |
| **Task 3: Procedural Renderer** | **0% implemented** | Deterministic headless Matplotlib/Pillow/NetworkX PNG renderer (`matplotlib.use("Agg")`, fixed DPI, fixed canvas size, deterministic font/layout); axis-specific chart/diagram renderers (line/bar/scatter with counter-prior legends, multi-panel subplots, dense overlapping grids with fine ticks, unannotated visual inference plots, directed graphs with arrows/negation symbols); structured render metadata (bounding boxes, pixel coordinates of data marks, legend swatch bboxes) for Task 4. |
| **Task 4: Pixel Oracle & Guardrails** | **0% implemented** | Independent **pixel-route** verifier reading rendered PNG pixels (color sampling at legend swatches & data regions, bar height/line pixel measurement, OCR/template or bounding-box overlap checks) without peeking at Task 1's `ground_truth`; geometric/visual guardrails (minimum WCAG/delta-E color separation, label/tick/legend collision detection, canvas clipping check, non-degeneracy check); agreement gate comparing Pixel Oracle output vs Spec-Route Truth within tolerance. |
| **Task 5: Anti-Shortcut Controls & Counterfactual Mutator** | **0% implemented** | Blank-image generator (`EvalCondition.BLANK`); mismatched-image pairing across tasks (`EvalCondition.MISMATCHED` with `mismatched_image_answer` computation); Counterfactual Twin Mutator (`EvalCondition.TWIN`) that perturbs the `SceneGraph` (minimal semantic edit that changes `ground_truth`, e.g., swapping two legend entries, altering target curve peak, flipping edge negation/routing), re-solves spec-route truth, re-renders, and runs Task 4 guardrails; pairing validation ensuring `TWIN` ground truth differs meaningfully from `REAL` where required. |
| **Task 7: Packaging, Testing, Live Evaluation & Submission Artifacts** | **Partial (82 unit tests exist)** | Clean `pyproject.toml` dependencies/scripts & reproducible environment setup; comprehensive unit/integration test suite for Tasks 2–5; deterministic full-matrix keyless mock benchmark run; live VLM evaluation script & cached/logged run outputs (once API keys & `litellm` are available); `README.md`, architecture/methodology docs, and committed `outputs/` submission artifacts. |

---

## 8. Proposed Architecture (Tasks 2, 3, 4, 5, 7)

All new modules live under `factory/` alongside existing evaluator modules, respecting Task 1 and Task 6 boundaries:

```text
factory/
├── eval_schemas.py          # [EXISTING] Frozen core contracts (do not break)
├── normalizer.py            # [EXISTING]
├── grader.py                # [EXISTING]
├── evaluator.py             # [EXISTING]
├── models_config.py         # [EXISTING]
│
├── scene_graph.py           # [TASK 1 BOUNDARY] Canonical SceneGraph IR + hashing
├── spec_oracle.py           # [TASK 1 BOUNDARY] Spec-route ground truth + distractors
│
├── variation_engine.py      # [TASK 2] Axis (1..5) x Tier (1..3) parameterized task factory
├── renderer.py              # [TASK 3] Deterministic Matplotlib/PIL/NetworkX PNG renderer + RenderMetadata
├── pixel_oracle.py          # [TASK 4] Pixel-level verifier + overlap/contrast/clipping guardrails
├── anti_shortcut.py         # [TASK 5] BLANK, MISMATCHED, and counterfactual TWIN mutator + case expander
├── pipeline.py              # [TASK 2-5 COORD] End-to-end build_benchmark_cases() orchestrating 1->2->3->4->5
│
├── reporter.py              # [TASK 6 BOUNDARY] Markdown/HTML/plot report generation
├── cli.py                   # [TASK 6 BOUNDARY] CLI entrypoint
└── inspector_app.py         # [TASK 6 BOUNDARY] Streamlit Inspector UI
```

*Note:* If Task 1 uses slightly different filenames (or already exists on another teammate's branch), `variation_engine.py`, `renderer.py`, and `anti_shortcut.py` will import Task 1 through a thin adapter or the agreed `SceneGraph` / `solve_scene_graph` interface.

---

## 9. Dependency Graph

```mermaid
flowchart TD
    T1["Task 1: SceneGraph IR & Spec-Route Truth"]
    T2["Task 2: Task Variation Engine (Axis 1-5 x Tier 1-3)"]
    T3["Task 3: Procedural Renderer (PNG + RenderMetadata)"]
    T4["Task 4: Pixel Oracle & Visual Guardrails"]
    T5["Task 5: Anti-Shortcut Controls & Counterfactual Mutator"]
    EV["Existing: Evaluator, Normalizer, Grader, Schemas"]
    T6["Task 6: Reporter, CLI & Streamlit Inspector UI"]
    T7["Task 7: Packaging, Full Tests, Live Eval & Submission Artifacts"]

    T1 --> T2
    T2 --> T3
    T3 --> T4
    T1 --> T4
    T1 --> T5
    T3 --> T5
    T4 --> T5
    T5 -->|"list[EvalCase] (REAL, BLANK, MISMATCHED, TWIN)"| EV
    EV -->|"list[EvalRecord], list[RunSummary]"| T6
    T4 -->|"GuardrailReport"| T6
    T2 --> T7
    T3 --> T7
    T4 --> T7
    T5 --> T7
    EV --> T7
    T6 --> T7
```

---

## 10. Potential Integration Conflicts with Tasks 1 and 6

1. **Schema Drift on `EvalCase` / `EvalRecord`:** Adding required fields to `EvalCase` in `eval_schemas.py` would break existing tests and Task 6 serialization. **Mitigation:** Keep `EvalCase` fields unchanged (or strictly optional with defaults if ever extended); store renderer/oracle internal metadata in a separate sidecar model (`RenderMetadata`, `GuardrailReport`).
2. **Absolute vs Relative `image_path`:** Existing `test_evaluator.py` uses `tmp_path` strings, while committed `outputs/` manifests consumed by Task 6's Inspector UI and cross-machine evaluation require relative POSIX paths (e.g., `outputs/images/ax1_t1_001_real.png`). **Mitigation:** Standardize generated manifests on repo-relative POSIX paths and resolve cleanly against project root.
3. **`task_id` Naming & Pairing Assumptions:** `grader.py:134-136` pairs `REAL` and `TWIN` strictly by `r.task_id`, and `evaluator.py:478` deduplicates by `(task_id, condition, model_id)`. **Mitigation:** Ensure all 4 conditions (`REAL`, `BLANK`, `MISMATCHED`, `TWIN`) of a base task emit the **exact same `task_id`**, while image filenames include `_{condition.value}.png`.
4. **`MISMATCHED` & `BLANK` Ground Truth Semantics:** In `test_evaluator.py`, `BLANK` and `MISMATCHED` retain the `REAL` `ground_truth` so that a model refusing on `BLANK` or answering what is in the mismatched image (`mismatched_image_answer`) scores `0.0` against `ground_truth`. **Mitigation:** Task 5 must follow this exact convention (do NOT set `ground_truth = "cannot determine"` for `BLANK`).
5. **Dual Role of `SceneGraph` Between Task 1 and Task 2/5:** If Task 1 models `SceneGraph` as immutable or lacks Axis-specific attributes needed for Task 3 rendering (e.g., line thickness, dash style, panel layout) or Task 5 counterfactual mutation (e.g., swappable legend binding, editable node/edge weights), Tasks 2–5 will stall. **Mitigation:** Lock the `SceneGraph` schema fields early with Task 1.
6. **`pyproject.toml` & `requirements.txt` Ownership:** Task 7 (Packaging) and Task 6 (CLI/UI) both touch `pyproject.toml` (`[project.scripts]`, dependencies). **Mitigation:** Coordinate entrypoint names (`prismeval = "factory.cli:main"`) and keep `requirements.txt` pinned cleanly.
7. **`outputs/` Directory Layout:** `.gitignore` notes keeping `outputs/` committed. If Task 6 writes reports to `outputs/` with different filenames than Task 7's submission artifacts, files could collide. **Mitigation:** Agree on subdirectories: `outputs/images/`, `outputs/manifests/`, `outputs/runs/`, `outputs/reports/`.

---

## 11. Testing Strategy & Compatibility Requirements

### 11.1 Backward-Compatibility Invariants
- All **82 existing tests** (`tests/test_evaluator.py`, `tests/test_normalizer.py`) must continue passing unmodified at every step.
- Preserve `PROMPT_VERSION`, `SYSTEM_PROMPT`, `parse_and_normalize`, `grade_prediction`, `summarize_model_records`, `Evaluator.run_evaluation`, `KEYLESS_MOCK_MODELS`, and `DEFAULT_LIVE_MODELS`.

### 11.2 Planned Test Suites (for Task 7)
1. **Task 2 Tests (`tests/test_variation_engine.py`):**
   - Determinism (same `(axis, tier, seed)` -> identical `SceneGraph` & `scene_graph_hash`).
   - Coverage across all 5 axes × 3 tiers; tier-monotonic complexity assertions (series count, panel count, grid density, graph depth/hops).
   - Valid `Distractor` generation and `prior_answer` alignment with `DistractorCause`.
2. **Task 3 Tests (`tests/test_renderer.py`):**
   - Headless PNG creation (`PIL.Image.open` valid RGBA/RGB, non-empty, exact expected resolution).
   - Pixel-level determinism across repeated renders of the same seed.
   - `RenderMetadata` bbox sanity (inside canvas bounds, positive area).
3. **Task 4 Tests (`tests/test_pixel_oracle.py`):**
   - Positive validation: every cleanly generated Tier 1–3 sample passes pixel oracle + overlap/contrast/clipping guardrails.
   - Negative injection: deliberately inject overlapping labels, low-contrast colors, clipped text, or corrupted ground truth and assert Task 4 rejects them.
4. **Task 5 Tests (`tests/test_anti_shortcut.py`):**
   - Every base task yields 4 `EvalCase` objects (`REAL`, `BLANK`, `MISMATCHED`, `TWIN`) with identical `task_id` and distinct, existing PNGs.
   - `BLANK` image has near-zero visual information; `MISMATCHED` image differs from `REAL` and populates `mismatched_image_answer` when valid.
   - `TWIN` scene graph mutates the ground truth (`twin.ground_truth != real.ground_truth` for counterfactual pairs) and passes Task 4 guardrails.
5. **End-to-End Pipeline & Keyless Mock Matrix Tests (`tests/test_pipeline_e2e.py`):**
   - Generate a multi-axis, multi-tier mini-benchmark -> run `Evaluator` with `KEYLESS_MOCK_MODELS` -> assert `oracle` achieves `accuracy_real == 1.0`, `accuracy_twin == 1.0`, `accuracy_blank == 0.0`, `accuracy_mismatched == 0.0`, `counterfactual_consistency == 1.0`; `prior-only` fails Axis 1 with `color_prior_error`; `random-guesser` performs near chance.

---

## 12. Exact Implementation Sequence

1. **Step 0 — Alignment & Environment Setup (Pre-Implementation):**
   - Confirm `SceneGraph` + `SpecTruth` interface with Task 1 owner and `outputs/` / CLI paths with Task 6 owner.
   - Recreate a working local `.venv` (Python 3.11+) or install `requirements.txt` (including `litellm`) and verify `pytest` passes 82/82.
2. **Step 1 — Task 2 (`factory/variation_engine.py`) + Task 1 Interface Adapter:**
   - Implement parameterized generators for Axes 1–5 × Tiers 1–3 producing `SceneGraph`s (using Task 1's module or an explicit adapter stub if Task 1 is not yet merged).
   - Add `tests/test_variation_engine.py`.
3. **Step 2 — Task 3 (`factory/renderer.py`):**
   - Implement deterministic Matplotlib/PIL/NetworkX renderers for all 5 axes + `BLANK` control, returning PNG bytes/path + `RenderMetadata` (bounding boxes, swatch colors, plotted pixel coordinates).
   - Add `tests/test_renderer.py`.
4. **Step 3 — Task 4 (`factory/pixel_oracle.py`):**
   - Implement visual guardrails (bbox overlap, canvas clipping, minimum color distance/contrast) and pixel-route answer verification against `SpecTruth`.
   - Add `tests/test_pixel_oracle.py` with both clean and adversarial failure-injection tests.
5. **Step 4 — Task 5 (`factory/anti_shortcut.py`) & Pipeline Orchestrator (`factory/pipeline.py`):**
   - Implement `BLANK` generation, `MISMATCHED` pairing (`mismatched_image_answer`), and counterfactual `TWIN` mutation + re-solve + re-render + re-verify loop.
   - Emit validated `list[EvalCase]` manifests into `Evaluator`.
   - Add `tests/test_anti_shortcut.py` and `tests/test_pipeline_e2e.py`.
6. **Step 5 — Task 7 (Packaging, Full Evaluation, Live VLM Run & Submission Artifacts):**
   - Finalize `pyproject.toml`, `README.md`, reproducible generation/evaluation scripts, full-dataset keyless mock baseline outputs in `outputs/`, and live VLM evaluation runs (with `litellm` and user-provided API keys) + final regression test pass.
