# PrismEval

> **An automated, pixel-verified multimodal benchmark factory and anti-shortcut VLM evaluation suite that transforms parameterized scene graphs into deterministic visual reasoning tasks—verified by a model-free pixel oracle, counterfactual single-field twins, blind/mismatched controls, and cause-attributed failure analytics.**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/docker-python%3A3.12--slim-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![Pytest](https://img.shields.io/badge/tests-229%20passed-success)](tests/)
[![Benchmark Status](https://img.shields.io/badge/Task%201-VERIFIED__TASK1-brightgreen)](outputs/metadata/submission_run_metadata.json)

PrismEval addresses a central failure mode in multimodal Vision-Language Model (VLM) benchmarks: **visual shortcuts and noisy rendering**. Static benchmarks allow VLMs to guess answers from color priors (`red` = loss, `green` = profit), text/value labels stamped directly onto bars, or question priors without inspecting the image—while naive synthetic pipelines emit clipped geometry, unreadable overlapping marks, or mismatched ground truth. PrismEval decomposes benchmark construction and evaluation into **eight modular, Pydantic-typed components** where every image, ground-truth answer, counterfactual twin, and failure classification is machine-verified before promotion.

---

## Table of Contents

1. [Core Philosophy & Problem Statement](#1-core-philosophy--problem-statement)
2. [End-to-End Architecture & Data Flow](#2-end-to-end-architecture--data-flow)
3. [Deep Dive: Pipeline Components (Tasks 1–8)](#3-deep-dive-pipeline-components-tasks-18)
4. [Five-Axis Reasoning Taxonomy & Difficulty Scaling](#4-five-axis-reasoning-taxonomy--difficulty-scaling)
5. [Pixel Oracle & Counterfactual Verification Contracts](#5-pixel-oracle--counterfactual-verification-contracts)
6. [Anti-Shortcut Metrics, Grading & Failure Taxonomy](#6-anti-shortcut-metrics-grading--failure-taxonomy)
7. [Observed Verification Results & Benchmark Accounting](#7-observed-verification-results--benchmark-accounting)
8. [Environment Setup & Installation](#8-environment-setup--installation)
9. [Operational Playbook & CLI Reference](#9-operational-playbook--cli-reference)
10. [Complete Repository Layout](#10-complete-repository-layout)
11. [Troubleshooting, Host Caveats & Non-Verified Boundaries](#11-troubleshooting--host-caveats--non-verified-boundaries)
12. [Declared Dependencies, Models & Reproducibility Standards](#12-declared-dependencies-models--reproducibility-standards)

---

## 1. Core Philosophy & Problem Statement

Standard VLM chart and diagram evaluations fail in predictable, often silent ways:
- **Color-Prior Shortcuts:** Models answer `"Growth"` or `"Deficit"` based on green/red stereotypes rather than reading the actual legend.
- **Unlocalized Visual Corruptions:** Synthetic generators produce overlapping markers, out-of-bounds labels, or near-threshold points within `< 4 px` that humans themselves cannot reliably distinguish.
- **Blind Guessing Masked as Accuracy:** Evaluation suites score single images in isolation without measuring how often models ignore the visual input altogether on blank or mismatched images.
- **Unverified Counterfactual Perturbations:** Perturbing a chart property can accidentally alter unrelated layout scaling (`y_lim`), flip global pixels, or leave the ground-truth answer unchanged.
- **Silent Provisional Fabrication:** Incomplete pipelines fill placeholder ground truths instead of failing closed.

| Dimension | Conventional VLM Chart Benchmark | PrismEval Task Factory & Evaluator |
| :--- | :--- | :--- |
| **Ground Truth** | Scraped QA pairs or LLM-generated labels | **Canonical `SceneGraph`** (`factory/scene_graph.py`) solved deterministically via `solve_scene_ground_truth()` |
| **Render Reproducibility** | System-dependent fonts and non-deterministic plots | Bundled **`DejaVu` TTF fonts**, pinned `Matplotlib` Agg + `Pillow`, deterministic SHA-256 seeds (`base_seed = 20261204`) |
| **Visual QA Gate** | Human spot-checks or VLM-as-a-judge | **Model-free `PixelOracle`**: inspects actual PNG RGB arrays, bounding boxes, affine transforms, and $\max(3 \times \text{tol},\, 4\text{ px})$ margins |
| **Shortcut Isolation** | `REAL` condition only | **4-way paired suite** (`REAL`, `TWIN`, `BLANK`, `MISMATCHED`) achieving a strict **50% control rate** |
| **Counterfactual Validity** | Unchecked visual edits | Single-field mutation locked to `REAL` `y_lim`, gated by Task 1 `verify_twin_contrast`, `PixelOracle`, and **$\ge 85\%$ localized pixel diff** |
| **Failure Attribution** | Binary correct / incorrect | Automatic 9-category **`FailureType`** attribution tied to precomputed cause-tagged **`Distractor`** candidates |
| **Integration Safety** | Permissive fallback outputs | **Fail-closed Task 1/Task 6 gates**: `ProvisionalTask1Adapter` raises `UnverifiedGroundTruthError` before emitting `EvalCase` JSONL |

---

## 2. End-to-End Architecture & Data Flow

PrismEval is implemented under `factory/` and `prismeval/`, using strict Pydantic v2 models across every module boundary (`factory/eval_schemas.py`, `factory/scene_graph.py`, `factory/variation_engine.py`, `factory/renderer.py`, `factory/oracle.py`, `factory/mutator.py`, `factory/task6_adapter.py`).

```text
                    ┌──────────────────────────────────────────────┐
                    │ VariationEngineConfig                        │
                    │ base_seed = 20261204 · 5 axes × 3 tiers × 12 │
                    └──────────────────────┬───────────────────────┘
                                           │
                                           ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: VARIATION & GROUND TRUTH (variation_engine.py + task1_adapter.py)           │
│ • Derive 63-bit SHA-256 per-case seeds -> 180 base specs (ax{1..5}_t{1..3}_{001..012})│
│ • RealTask1Adapter constructs canonical SceneGraph -> solves deterministic answer,   │
│   cause-tagged distractors, prior_answer, & content hash (benchmark_valid = True)    │
└──────────────────────────────────────────┬───────────────────────────────────────────┘
                                           │
                                           ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 2: PROCEDURAL VISUAL RENDERER (factory/renderer.py)                            │
│ • Render 1200×800 PNG at 100 DPI with headless Matplotlib Agg + bundled DejaVu TTFs  │
│ • Export RenderManifestEntry: image SHA-256, affine PanelTransform, element bboxes   │
└──────────────────────────────────────────┬───────────────────────────────────────────┘
                                           │
                                           ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: MODEL-FREE PIXEL ORACLE (factory/oracle.py)                                 │
│ • Zero LLM/VLM calls; verify PNG pixel masks, colors, transforms & answer margins    │
│ • Outcome on 180 base tasks: 130 PASS, 50 REJECT, 0 ERROR                            │
│ • Separate all 50 rejected cases into rejected_lineage.jsonl (benchmark_valid=False) │
└──────────────────────────────────────────┬───────────────────────────────────────────┘
                                           │
                                           ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 4: CONTROLS & COUNTERFACTUAL MUTATOR (factory/mutator.py)                      │
│ • Mutate EXACTLY ONE semantically relevant field with panel y-limits locked to REAL  │
│ • Verify: Task 1 verify_twin_contrast(require_answer_change=True) + PixelOracle +    │
│   verify_localized_pixel_diff (localized_fraction >= 0.85, area_ratio <= 0.18)       │
│ • Pair each REAL with TWIN + BLANK + donor MISMATCHED -> 520 emitted records (50%    │
│   controls, 100% twin coverage of the 130 oracle-accepted tasks)                     │
└──────────────────────────────────────────┬───────────────────────────────────────────┘
                                           │
                                           ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 5: EVALUATION, NORMALIZATION, GRADING & REPORTING                              │
│ • Task6Adapter exports 520 verified EvalCase rows -> cases_manifest.jsonl            │
│ • Evaluator executes litellm (live) or deterministic KEYLESS_MOCK_MODELS at temp 0.0 │
│ • Normalizer parses JSON/units -> Grader classifies distractors -> Reporter writes   │
│   report.json, report.md, records.csv -> Inspector CLI & Streamlit dashboard         │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Deep Dive: Pipeline Components (Tasks 1–8)

### Task 1: Canonical Scene Graph & Deterministic Ground Truth (`factory/scene_graph.py`, `factory/ground_truth.py`)
- **`SceneGraph` Validation & Canonical Hashing:** Validates chart panel series, graph node/edge integrity, query operations, and computes a deterministic SHA-256 hash (`compute_scene_graph_hash`) excluding counterfactual `condition` and `twin_of_hash` tags so structural identity checks remain invariant.
- **Deterministic Reference Solver (`solve_scene_ground_truth`):** Solves exact ground truth and precomputed **`Distractor`** entries across all 5 axes (`FIRST_TO_THRESHOLD`, `ARGMAX_SERIES`, `CROSS_PANEL_LOOKUP`, `VALUE_AT_X`, `PEAK_DIFFERENCE`, `AVERAGE`, `COUNT`, `CONDITIONAL_PATH_TARGET`, `SHORTEST_PATH_HOPS`, `SHORTEST_PATH_WEIGHT`, `REACHABLE_AFTER_K_HOPS`, `CAN_REACH`).
- **Axis 5 Distinct-Cause Preservation (`_finalize_distractors`):** Deduplicates numeric/discrete distractors cleanly, with `preserve_distinct_causes=True` on Axis 5 so colliding hop counts/weights produced by distinct mechanisms (e.g., `IGNORED_NEGATION` shortcut `1` vs. `DEAD_END` sink `1`) are each retained cleanly alongside truth-equivalent removal.
- **Counterfactual Contrast Gate (`verify_twin_contrast`):** Confirms `twin_scene.condition == "twin"`, `twin_of_hash == real_hash`, non-identical scene content hash, and changed expected ground truth.

### Task 2: Deterministic Variation Engine & Task 1 Port (`factory/variation_engine.py`, `factory/task1_adapter.py`)
- **Per-Case Seed Derivation:** Uses `_derive_case_seed` (`sha256(f"{base_seed}:{axis}:{tier}:{index}")[:15]`) across `axes 1..5`, `tiers 1..3`, and indices `1..12` (`180` base tasks).
- **Explicit Verification Port (`Task1Port`):**
  - Default `RealTask1Adapter` resolves every generated spec through `SceneGraph` and `solve_scene_ground_truth()` (`VERIFIED_TASK1`, `benchmark_valid = True`), resolving panel labels to canonical `series_id` on Axes 2–3 and computing `mismatched_image_answer` when structurally compatible.
  - Preserved `ProvisionalTask1Adapter` cleanly enforces the fail-closed boundary (`benchmark_valid = False`, blocking Task 6 `EvalCase` export via `UnverifiedGroundTruthError`).

### Task 3: Procedural Visual Renderer (`factory/renderer.py`)
- **Zero-Network Deterministic Rendering:** Fixes Matplotlib backend to `Agg`, bundles `DejaVuSans.ttf`, `DejaVuSans-Bold.ttf`, and `DejaVuSansMono.ttf` under `factory/assets/fonts/` (`MissingFontError` if absent), writes reproducible `1200×800` PNGs at `100 DPI`, and closes every figure explicitly.
- **Rich Manifest Metadata:** Emits `RenderManifestEntry` records with SHA-256 digests, `PanelTransform` pixel-to-data affine coefficients (`data_to_pixel` / `pixel_to_data`), bounding boxes (`BoundingBoxPx`) for axes, bars, line markers, legends, text boxes, nodes, and edges. Single-field `is_negated` twin mutations toggle dashed red vs. solid blue edge styling directly (`"--" if is_neg else "-"`).

### Task 4: Independent Model-Free Pixel Oracle (`factory/oracle.py`)
- **Pure Computer Vision & Geometry Checks:** Operates exclusively on loaded RGB PNG pixel arrays (`np.ndarray`) and manifest geometry with **no VLM/LLM dependencies** (enforced by AST isolation tests).
- **Comprehensive Diagnostic Codes (`RejectionReason`):**
  `element_clipped`, `element_not_visible`, `bbox_collision`, `label_overlap`, `line_marker_separation_too_small`, `transform_inconsistent`, `color_mismatch`, `value_mismatch`, `answer_margin_violation`, `missing_node`, `missing_edge`, `graph_disconnected`, `invalid_image_or_manifest`.
- **Operation-Aware Axis 4 Validation:** Validates peak gaps on `peak_difference`, pairwise marker separation on `average_at_x`, and strict point-to-threshold pixel separation (`> 4.0 px`) on `count_ge_threshold`.

### Task 5: Anti-Shortcut Controls & Counterfactual Mutator (`factory/mutator.py`)
- **Untouched `REAL` Assets:** Never modifies original `REAL` PNG files on disk (verified via pre/post SHA-256 checks).
- **Single-Field Counterfactual Twins (`TWIN`):** Mutates **exactly one** source field per axis while locking panel `data_ylim` overrides to `REAL` (chart axes) and cycling up to `max_twin_attempts = 8` tries so `verify_twin_contrast`, `PixelOracle`, and localized pixel-diff verification all pass.
- **Anti-Shortcut Controls (`BLANK` & `MISMATCHED`):** Renders clean neutral blank frames (`1200×800`, white interior, subtle border, zero answer hints) and pairs each `REAL` case with an unrelated donor `REAL` image from a compatible `(axis, tier)` with zero filename/metadata leakage.

### Task 6–8: Evaluator, Reporter, CLI, Dashboard & Adapter (`factory/task6_adapter.py`, `factory/evaluator.py`, `factory/reporter.py`, `prismeval/cli.py`, `dashboard/app.py`)
- **Task 6 Compatibility Bridge (`factory/task6_adapter.py`):** Persists source lineage (`lineage.jsonl`, `rejected_lineage.jsonl`, `mutator_summary.json`, `lineage_joined.jsonl`), exports verified `EvalCase` JSONL (`cases_manifest.jsonl`) strictly gated on `benchmark_valid = True`, and orchestrates `Evaluator` + `Reporter`.
- **Async Evaluator & Cache (`factory/evaluator.py`):** Content-hash JSON response cache (`compute_cache_key`), append-only resumable `evaluation.jsonl` logging (retried cleanly on prior API errors), exponential backoff + jitter retries, and three built-in `KEYLESS_MOCK_MODELS` (`mock/perfect-oracle`, `mock/random-guesser`, `mock/prior-only`).
- **CLI & Streamlit Inspector (`prismeval/cli.py`, `dashboard/app.py`):** Provides `python -m prismeval {eval,report,inspect}`, exports `report.json`, `report.md`, and `records.csv`, and launches a read-only Streamlit dashboard reading `outputs/evaluation.jsonl`.

---

## 4. Five-Axis Reasoning Taxonomy & Difficulty Scaling

Every base task (`12` indices × `3` tiers = `36` tasks per axis; `180` total) scales structural complexity cleanly across `TIER_1`, `TIER_2`, and `TIER_3`:

| Axis | ID | Visual Form | Tier 1 → Tier 3 Complexity Scaling | Target Query & Trap |
| :--- | :---: | :--- | :--- | :--- |
| **`COUNTER_PRIOR_LEGEND`** | `1` | Line chart | `2 → 3 → 4` series; swaps conventional colors (`Profit`/`Growth` vs. `Loss`/`Debt`) | `first_to_reach_threshold` & `argmax_at_x`; traps `prior_color` & `legend_swap` |
| **`MULTI_PANEL_CROSS_REF`** | `2` | Mixed bar/line grid | `2 → 3 → 4` panels, `4 → 5 → 6` steps, `2 → 3` series | `cross_panel_peak_lookup` (`reference_panel` peak step → `target_panel`); traps `wrong_panel` & `neighbor_x` |
| **`DENSE_OVERLAP_GRID`** | `3` | Dense telemetry lines | `4 → 6 → 8` overlapping channels × `12 → 20 → 30` x-points + minor/major grids | `point_lookup` at `(target_series, target_x)`; traps adjacent `neighbor` & `neighbor_x` |
| **`NON_TEXTUAL_INFERENCE`** | `4` | Label-free bar/line | `4 → 6 → 8` categories (`show_value_labels=False` strictly enforced) | Tier 1 `peak_difference`, Tier 2 `average_at_x`, Tier 3 `count_ge_threshold (50.0)`; traps `single_reading` |
| **`DIRECTED_GRAPH_TRACING`** | `5` | Layered curved DAG | `5 → 8 → 11` nodes, `2 → 3 → 4` target hops, `1 → 2 → 3` negated edges + dead ends | `conditional_path_target` (`min_weight` avoiding negated edges); traps `off_by_one_hop`, `ignored_negation`, `dead_end` |

---

## 5. Pixel Oracle & Counterfactual Verification Contracts

Every candidate PNG must satisfy strict pixel-level thresholds configured in `OracleThresholds` (`factory/oracle.py`) and `MutatorConfig` (`factory/mutator.py`) — thresholds are never weakened to boost acceptance rates.

### Pixel Oracle (`OracleThresholds`)
- **Canvas Containment & Visibility:** `canvas_margin_px = 4.0`, `min_element_pixels = 2`.
- **Collisions & Label Legibility:** `max_bbox_iou_collision = 0.05`, `max_label_overlap_iou = 0.02`, `min_marker_separation_px = 3.0`.
- **Transform & Color/Value Fidelity:** `transform_roundtrip_tol_px = 0.5`, `axes_bbox_consistency_tol_px = 3.0`, `color_tolerance_rgb = 55.0`, `bar_value_tol_px = 6.0`, `point_search_radius_px = 7`.
- **Answer-Margin Rule:** Answer-critical separation must satisfy **both** $\Delta_{\text{data}} > 3 \times \text{tol}$ (`answer_margin_tol_multiplier = 3.0`) **and** $\Delta_{\text{px}} > 4.0\text{ px}$ (`answer_margin_min_px = 4.0`).
- **Directed Graph Structural Checks:** Node detection radius `graph_node_search_radius_px = 34`, Bezier edge corridor half-width `graph_edge_corridor_half_width_px = 7` with coverage $\ge 0.25$, plus connectivity verification over `target_hops`.

### Localized Pixel-Difference Gate (`verify_localized_pixel_diff`)
Let $D(y, x) = \max_{c \in \{R,G,B\}} |I_{\text{real}}(y, x, c) - I_{\text{twin}}(y, x, c)| > 12$ (`pixel_diff_channel_threshold = 12`), let $N_{\text{changed}}$ be the total number of changed pixels, and let $R_{\text{pad}}$ be the expected element bounding box padded by `28.0 px`:

```math
N_{\text{changed}} \ge 15, \qquad \frac{N_{\text{changed}}}{W \cdot H} \le 0.18, \qquad \frac{\sum_{(y,x) \in R_{\text{pad}}} \mathbb{1}[D(y,x) > 12]}{N_{\text{changed}}} \ge 0.85
```

Any twin producing fewer than `15` changed pixels, altering $> 18\%$ of the canvas, or exhibiting $> 15\%$ unexplained pixel changes outside the mutated element box is rejected cleanly into `rejected_lineage`.

---

## 6. Anti-Shortcut Metrics, Grading & Failure Taxonomy

- **Hybrid Numeric Grading (`factory/grader.py`):**

```math
|\text{pred} - \text{truth}| \le \max(\tau_{\text{abs}},\, \tau_{\text{rel}} \cdot |\text{truth}|)
```

where $\tau_{\text{abs}}$ = `abs_tol` and $\tau_{\text{rel}}$ = `rel_tol`.

- **Visual Reliance Deltas (`summarize_model_records`):**

```math
\Delta_{\text{blank}} = \text{Acc}_{\text{REAL}} - \text{Acc}_{\text{BLANK}}, \qquad \Delta_{\text{mismatched}} = \text{Acc}_{\text{REAL}} - \text{Acc}_{\text{MISMATCHED}}
```

- **Counterfactual Consistency:** Fraction of paired `(REAL, TWIN)` tasks answered correctly under **both** conditions, plus chance-corrected categorical score $\frac{C_{\text{obs}} - \bar{p}_{\text{pair}}}{1 - \bar{p}_{\text{pair}}}$ where $p_{\text{pair}} = 1/K^2$.
- **Automatic Failure Taxonomy (`CAUSE_TO_FAILURE_TYPE`):** Maps wrong predictions matched against precomputed distractors into `color_prior_error`, `legend_swap`, `wrong_panel_or_wrong_x`, `neighbor_confusion`, `single_reading_shortcut`, `hop_or_negation_error`, alongside `refusal`, `format_or_parse_failure`, and `unclassified`.

---

## 7. Observed Verification Results & Benchmark Accounting

All repository verification numbers recorded in [`outputs/metadata/submission_run_metadata.json`](outputs/metadata/submission_run_metadata.json) come from a deterministic fresh-directory run (`base_seed = 20261204`, `RealTask1Adapter`):

| Pipeline Metric | Verified Value | Accounting / Separation Note |
| :--- | :--- | :--- |
| **Pytest Suite** | **`229 passed, 0 failed`** | Verified across all `13` test files (`0` skipped) |
| **Base Tasks Generated** | `180` | `5 axes × 3 tiers × 12 cases` |
| **Pixel Oracle (`REAL`)** | **`130 PASS`**, **`50 REJECT`**, **`0 ERROR`** | `reject_rate = 0.2778`, `mismatch_rate = 0.0167` (`answer_margin_violation: 48`, `color_mismatch: 3`, `line_marker_separation_too_small: 2`) |
| **Rejected Preservation** | **`50` preserved separately** | Stored in `rejected_lineage.jsonl` (`benchmark_valid = false`), strictly excluded from benchmark records |
| **Counterfactual `TWIN`s** | **`130` emitted** (`100%` of oracle-accepted; `72.22%` of `180` base) | `pixel_diff_reject_count = 0`; all verified via Task 1 contrast & `PixelOracle` |
| **Anti-Shortcut Controls** | **`130 BLANK` + `130 MISMATCHED` = `260`** | Paired without mutating donor or `REAL` PNGs |
| **Total Emitted Benchmark Cases** | **`520` emitted records** (`control_rate = 0.50`) | `benchmark_valid = true`, `provisional = false`, `task1_status = "VERIFIED_TASK1"` |

### Accepted Records by Axis & Tier (`130` Oracle-Accepted Families)

| Axis | Tier 1 | Tier 2 | Tier 3 | Total Accepted / 36 |
| :--- | :---: | :---: | :---: | :---: |
| **1. `COUNTER_PRIOR_LEGEND`** | `10` | `8` | `4` | **`22`** |
| **2. `MULTI_PANEL_CROSS_REF`** | `10` | `9` | `8` | **`27`** |
| **3. `DENSE_OVERLAP_GRID`** | `9` | `3` | `4` | **`16`** |
| **4. `NON_TEXTUAL_INFERENCE`** | `8` | `12` | `9` | **`29`** |
| **5. `DIRECTED_GRAPH_TRACING`** | `12` | `12` | `12` | **`36`** |

### Offline Keyless Mock Evaluation (`1560` Records = `520 × 3` Models)

| Mock Baseline | `acc_real` | `acc_twin` | `acc_blank` | `acc_mismatched` | $\Delta_{\text{blank}}$ | $\Delta_{\text{mm}}$ | Counterfactual Consistency | Refusal Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mock/perfect-oracle`** | `1.0000` | `1.0000` | `0.0000` | `0.2231` | `+1.0000` | `+0.7769` | `1.0000` | `0.2500` |
| **`mock/random-guesser`** | `0.0615` | `0.1231` | `0.1692` | `0.1154` | `-0.1077` | `-0.0538` | `0.0000` | `0.0000` |
| **`mock/prior-only`** | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |

> **Important Distinction:** Keyless mock evaluation validates the pipeline, grader, failure taxonomy, CLI, and dashboard deterministically at **$0.00 spend** — it is **NOT** live VLM evaluation. No live VLM API calls have been executed in this repository.

---

## 8. Environment Setup & Installation

**Supported Python:** Python `3.11+` (verified on **Python `3.12.10`**).

### Option A: Local Python 3.12 Virtual Environment

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip "setuptools>=68.0"
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
```

Verify editable installation (`python -m pip check`), CLI entry point, and bundled DejaVu fonts:

```powershell
.\venv\Scripts\python.exe -m pip check
.\venv\Scripts\python.exe -m prismeval --help
.\venv\Scripts\python.exe -c "import pathlib; assert len(list(pathlib.Path('factory/assets/fonts').glob('*.ttf'))) == 3"
```

### Option B: Docker (`python:3.12-slim`)

```bash
docker build -t prismeval:0.1.0 .
docker run --rm prismeval:0.1.0 --help
```

*(Note: `Dockerfile` sets `MPLBACKEND=Agg`, installs `requirements.txt` and editable `prismeval`, and asserts all 3 bundled DejaVu TTF fonts exist; see Section 11 regarding Docker verification on this Windows host.)*

---

## 9. Operational Playbook & CLI Reference

### 1. Run All Tests

```powershell
.\venv\Scripts\python.exe -m pytest -v
```

### 2. Generate, Render, Verify & Export Full Benchmark Corpus (`outputs/`)

```powershell
.\venv\Scripts\python.exe -c "
from pathlib import Path
from factory.variation_engine import VariationEngine
from factory.renderer import ProceduralRenderer
from factory.oracle import PixelOracle
from factory.mutator import CounterfactualMutator
from factory.task6_adapter import export_verified_cases_for_task6

out = Path('outputs')
suite = VariationEngine().generate_suite()
renderer = ProceduralRenderer()
manifest = renderer.render_suite(suite.tasks, out / 'images' / 'real', manifest_jsonl_path=out / 'render_manifest.jsonl', repo_root=Path('.'))
batch = CounterfactualMutator(renderer=renderer, oracle=PixelOracle()).process_batch(
    suite.tasks, manifest.entries, controls_dir=out / 'images' / 'controls', twins_dir=out / 'images' / 'twins', repo_root=Path('.')
)
eval_cases, _ = export_verified_cases_for_task6(batch, out / 'cases_manifest.jsonl', output_dir=out)
print('Base:', suite.total_cases, 'Accepted:', batch.real_oracle_passed, 'Rejected:', len(batch.rejected_lineage), 'Emitted:', len(eval_cases), 'Valid:', batch.benchmark_valid)
"
```

### 3. CLI Commands (`python -m prismeval`)

| Command | Purpose | Key Options |
| :--- | :--- | :--- |
| `python -m prismeval eval` | Run async cached evaluation (`mock` or `live`) | `--cases <path>`, `--models {mock,live}`, `--log <jsonl>`, `--cache-dir <dir>`, `--no-resume` |
| `python -m prismeval report` | Aggregate metrics and write reports | `--log <jsonl>`, `--output <dir>` (`report.json`, `report.md`, `records.csv`) |
| `python -m prismeval inspect` | Filter & inspect individual evaluation records in terminal | `--log <jsonl>`, `--model <id>`, `--condition {real,blank,mismatched,twin}`, `--limit <n>` |
| `python -m streamlit run dashboard/app.py` | Launch read-only Streamlit evaluation inspector | Reads `outputs/evaluation.jsonl` (configurable in sidebar) |

### 4. Authorized Live VLM Preflight & Execution (Optional)

```powershell
# Safe credential check (prints boolean flags only, never secret values)
.\venv\Scripts\python.exe -c "from factory.preflight import run_live_eval_preflight; print(run_live_eval_preflight())"

# Run ONLY when provider env vars are exported and API spend is authorized
.\venv\Scripts\python.exe -m prismeval eval --cases outputs/cases_manifest.jsonl --models live --log outputs/evaluation_live.jsonl
```

---

## 10. Complete Repository Layout

```text
PrismEval/
├── dashboard/
│   └── app.py                                      # Read-only Streamlit Inspector Dashboard
├── docs/                                           # Architecture, contracts, audits & run guides
│   ├── BENCHMARK_CONFIGURATION.md
│   ├── DEMO_WALKTHROUGH.md
│   ├── IMPLEMENTATION_AUDIT.md
│   ├── PHASE_0_5_WORKSPACE_RECOVERY_REPORT.md
│   ├── PHASE_0_6_INTEGRATION_ALIGNMENT.md
│   ├── PHASE_0_7_READINESS_REPORT.md
│   ├── REPRODUCIBLE_RUN_GUIDE.md
│   ├── TASK_1_INTEGRATION_CONTRACT.md
│   ├── TASK_2_VARIATION_ENGINE_REPORT.md
│   ├── TASK_3_RENDERER_REPORT.md
│   ├── TASK_4_PIXEL_ORACLE_REPORT.md
│   ├── TASK_5_MUTATOR_REPORT.md
│   ├── TASKS_2_TO_5_INTEGRATION_AUDIT.md
│   ├── TASK_6_INTEGRATION_CONTRACT.md
│   ├── TASK_6_INTEGRATION_REPORT.md
│   ├── TASK_7_PACKAGING_AND_SUBMISSION_REPORT.md
│   ├── TASK_8_TASK1_INTEGRATION_REPORT.md
│   └── TASK_9_FINAL_SUBMISSION_AUDIT.md
├── factory/
│   ├── assets/fonts/                               # Bundled DejaVuSans, DejaVuSans-Bold, DejaVuSansMono TTFs
│   ├── eval_schemas.py                             # Frozen enums, EvalCase, EvalRecord, RunSummary
│   ├── scene_graph.py                              # Task 1 canonical SceneGraph & SHA-256 hashing
│   ├── ground_truth.py                             # Task 1 deterministic solver, distractors & twin check
│   ├── task1_adapter.py                            # RealTask1Adapter + ProvisionalTask1Adapter guard
│   ├── variation_engine.py                         # Task 2 deterministic 180-task generator
│   ├── renderer.py                                 # Task 3 Matplotlib/Pillow PNG renderer & manifest
│   ├── oracle.py                                   # Task 4 model-free RGB/geometry/answer-margin oracle
│   ├── mutator.py                                  # Task 5 BLANK/MISMATCHED controls & single-field TWINs
│   ├── task6_adapter.py                            # Verified Task 2–5 <-> Task 6 pipeline adapter
│   ├── evaluator.py                                # Async litellm client, SHA-256 cache & mock baselines
│   ├── normalizer.py                               # Deterministic JSON/numeric/unit extraction
│   ├── grader.py                                   # Hybrid tolerance grader & failure taxonomy mapper
│   ├── reporter.py                                 # JSON, Markdown & CSV report generator
│   ├── models_config.py                            # Keyless mock & live VLM ModelSpec presets
│   └── preflight.py                                # Safe boolean credential readiness check
├── outputs/
│   └── metadata/submission_run_metadata.json       # Verified 180-task run accounting & SHA-256 hashes
├── prismeval/
│   ├── __init__.py
│   ├── __main__.py
│   └── cli.py                                      # Unified eval / report / inspect CLI
├── tests/                                          # 13 pytest modules (229 verified tests)
├── Dockerfile                                      # Reproducible Python 3.12-slim container build
├── .dockerignore
├── .gitignore
├── .gitattributes
├── pyproject.toml                                  # Build metadata, dependencies & package-data fonts
├── requirements.txt                                # Pinned compatible dependencies (UTF-8)
└── README.md
```

---

## 11. Troubleshooting, Host Caveats & Non-Verified Boundaries

| Boundary / Symptom | Explanation | Recommended Action |
| :--- | :--- | :--- |
| **`docker build` / `docker run` unverified on authoring host** | The `docker` CLI/daemon is not installed on this Windows host; `Dockerfile` matches the pinned `requirements.txt` setup verified locally in Python `3.12.10`. | Build and verify `docker build -t prismeval:0.1.0 .` on any Docker-enabled host. |
| **Live VLM evaluation not executed** | `run_live_eval_preflight()` reports `explicit_authorization = False` and all provider API keys `False` (`$0.00` API spend). | Export `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY` / `GOOGLE_API_KEY` and invoke `--models live` explicitly. |
| **Blocked `.\venv\Scripts\prismeval.exe` shim on Windows** | Windows Application Control policy can block generated `.exe` console-script shims inside virtual environments. | Invoke the CLI via `.\venv\Scripts\python.exe -m prismeval ...` directly. |
| **Streamlit `pandas` DLL blocked inside local `venv` on Windows** | Windows Application Control can block binary `.pyd` extensions in local venvs during interactive `st.dataframe` startup. | Launch `dashboard/app.py` via system Python or run inside Linux/Docker. |
| **Out-of-tree generated image/log corpus** | Full `180` REAL, `130` TWIN, `260` control PNGs and `1560`-row `evaluation.jsonl` are omitted from Git to avoid committing large binaries; `outputs/metadata/submission_run_metadata.json` records exact hashes. | Re-generate deterministically on demand with Section 9 Step 2 (`base_seed = 20261204`). |

---

## 12. Declared Dependencies, Models & Reproducibility Standards

- **Runtime & Environment:** Python `3.11+` (verified `3.12.10`), headless `MPLBACKEND=Agg`, bundled `DejaVu` fonts (`DejaVuSans`, `DejaVuSans-Bold`, `DejaVuSansMono`)
- **Pinned Packages (`requirements.txt`):** `pydantic==2.14.4`, `matplotlib==3.10.7`, `pillow==12.0.0`, `networkx==3.6`, `numpy==2.3.5`, `litellm==1.63.0`, `streamlit==1.68.0`, `pytest==9.0.1` (`pip check`: zero broken dependencies)
- **LLM Orchestration & Declared Live Models (`factory/models_config.py`):** `litellm` supporting `openai/gpt-4o` (`OPENAI_API_KEY`), `anthropic/claude-3-7-sonnet-latest` (`ANTHROPIC_API_KEY`), and `gemini/gemini-2.5-flash` (`GEMINI_API_KEY` / `GOOGLE_API_KEY`)
- **Offline Mock Baselines (`KEYLESS_MOCK_MODELS`):** `mock/perfect-oracle`, `mock/random-guesser`, `mock/prior-only`
- **Documentation & Guides:** See [`docs/REPRODUCIBLE_RUN_GUIDE.md`](docs/REPRODUCIBLE_RUN_GUIDE.md), [`docs/DEMO_WALKTHROUGH.md`](docs/DEMO_WALKTHROUGH.md), [`docs/TASK_8_TASK1_INTEGRATION_REPORT.md`](docs/TASK_8_TASK1_INTEGRATION_REPORT.md), and [`docs/TASK_9_FINAL_SUBMISSION_AUDIT.md`](docs/TASK_9_FINAL_SUBMISSION_AUDIT.md).
