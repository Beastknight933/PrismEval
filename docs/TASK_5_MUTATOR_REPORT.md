# PrismEval — Task 5 Implementation Report: Anti-Shortcut Controls & Counterfactual Mutator

**Date:** 2026-12-04  
**Repository:** `C:\Users\Drishaant Sarkar\Downloads\PrismEval`  
**Branch:** `feat/ai-evaluator`  
**Status:** Implemented (`factory/mutator.py`) using Tasks 2, 3, and 4. Task 1 provisional status (`PROVISIONAL — TASK 1 INTEGRATION REQUIRED`, `benchmark_valid = False`) remains preserved; Task 4 thresholds were never weakened.

---

## 1. Exact Counts, Control Denominator & Twin Coverage (180-Task Audit)

Executed `CounterfactualMutator.process_batch` across the full `5 axes × 3 tiers × 12 base tasks = 180` Task 2 specs rendered by Task 3 and audited by Task 4:

| Metric | Observed Value | Definition / Denominator |
|---|---:|---|
| `total_real_input` | **180** | Base tasks from Task 2 (`VariationEngine`) |
| `real_oracle_passed` | **121** | Base tasks passing Task 4 `PixelOracle` without weakening thresholds |
| `real_oracle_rejected` | **59** | Base tasks rejected by Task 4 `PixelOracle` (recorded in `rejected_lineage`) |
| `twin_count` | **121** | Counterfactual twins passing both Task 4 `PixelOracle` and localized pixel-diff check |
| `twin_coverage_rate` | **1.0000 (100%)** | `twin_count / real_oracle_passed` (`121 / 121`) |
| `blank_count` | **121** | Empty neutral frame PNGs (`1200×800`, zero task data/labels) |
| `mismatched_count` | **121** | Compatible donor `REAL` PNGs paired deterministically (`donor != self`) |
| `control_count` | **242** | `blank_count + mismatched_count` |
| `total_emitted_cases` | **484** | `REAL (121) + TWIN (121) + BLANK (121) + MISMATCHED (121)` |
| `control_rate` | **0.5000 (50.0%)** | **`control_count / total_emitted_cases`** (`242 / 484 = 0.5000`) |
| `oracle_reject_count` | **59** | Rejected by Task 4 `PixelOracle` |
| `pixel_diff_reject_count` | **0** | Twins failing localized pixel-difference verification |

### Per-Axis & Per-Tier Accepted Base Counts (All 15 Cells Populated)

| Axis | Tier 1 | Tier 2 | Tier 3 | Accepted Base (`REAL`) | Emitted (`4×`) |
|---|---:|---:|---:|---:|---:|
| `1: COUNTER_PRIOR_LEGEND` | 9 | 8 | 4 | 21 | 84 |
| `2: MULTI_PANEL_CROSS_REF` | 10 | 9 | 8 | 27 | 108 |
| `3: DENSE_OVERLAP_GRID` | 9 | 3 | 4 | 16 | 64 |
| `4: NON_TEXTUAL_INFERENCE` | 8 | 5 | 8 | 21 | 84 |
| `5: DIRECTED_GRAPH_TRACING` | 12 | 12 | 12 | 36 | 144 |
| **Total** | **48** | **37** | **36** | **121** | **484** |

---

## 2. Implemented Mechanisms

1. **Single-Field Counterfactual Mutation (`_apply_single_field_mutation`):**
   - **Axes 1–4:** Mutates **exactly one leaf numeric value** (`structured_spec.panels[p].series[s].y_values[x]`) on a deep copy without altering `REAL` files or unrelated fields; preserves `REAL`'s `y_lim` via `ProceduralRenderer.render_task(..., panel_ylims_override=...)` so unrelated series, ticks, and legends do not rescale.
   - **Axis 5:** Flips **exactly one edge boolean** (`structured_spec.edges[i].is_negated`), altering only that edge's color/style/condition pill.
2. **Localized Pixel-Difference Verification (`verify_localized_pixel_diff`):**
   - Computes per-pixel RGB differences between `REAL` and `TWIN` PNGs (`channel_threshold = 12`).
   - Enforces `changed_pixel_count >= 15`, `changed_area_ratio <= 0.18`, and `localized_fraction >= 0.85` within the expected mutated element's padded bounding box (`localization_pad_px = 28.0`; dashed/dotted lines account for Matplotlib's cumulative dash-phase propagation along that single mutated curve).
   - Rejects no-op (`0` changed pixels), unexplained off-target edits, and global shifts.
3. **Anti-Shortcut Controls & Leakage Prevention:**
   - `BLANK` (`render_blank_control_png`): renders a `1200×800` white canvas with only a faint `#DCDCDC` rectangular frame — zero data marks, zero text, zero answer/task hints.
   - `MISMATCHED`: copies a deterministically sampled compatible donor `REAL` PNG (`same (axis, tier)` preferred, `same axis` fallback, strictly `donor != self`) to `{task_id}_mismatched.png`.
   - Filenames (`{task_id}_{condition}.png`), prompts, and metadata never expose ground truth or mutated values.
4. **Lineage & Provisional Integrity:**
   - `CounterfactualLineageRecord` tracks `changed_field`, `old_value`, `new_value`, `pixel_diff`, `real_oracle_outcome`, `twin_oracle_outcome`, `mismatched_donor_task_id`, and `ValidationStatus` (`PROVISIONAL_ORACLE_VERIFIED`, `TASK1_VERIFIED`, or `REJECTED`).
   - Calling `EmittedCaseRecord.to_verified_eval_case()` under `ProvisionalTask1Adapter` raises `UnverifiedGroundTruthError`.

---

## 3. Limitations

1. **Provisional Ground Truth:** Until Task 1 (`solve_scene_graph()`) is integrated, twin ground-truth answers and `mismatched_image_answer` are not recomputed (`benchmark_valid = False`, `provisional = True`).
2. **59/180 Task 2 Specs Rejected Upstream by Task 4:** Because Task 4 thresholds were kept strict (`> 3×tol` and `> 4px` answer margin), 59 stochastic Task 2 seeds are cleanly separated into `rejected_lineage` rather than emitted.
3. **Dashed Line Dash-Phase Propagation:** When a mutated Axis 3 series uses `linestyle` `"dashed"` or `"dotted"`, Matplotlib shifts dash/dot phases along the remainder of that single series; localization bounds cover that single series' downstream span while still rejecting changes to any other series, legend, title, or background.

---

## 4. Files Changed & Full Test Results

- **Added:** `factory/mutator.py`, `tests/test_mutator.py`, `docs/TASK_5_MUTATOR_REPORT.md`
- **Compatible Renderer Extension:** `factory/renderer.py` (added optional `panel_ylims_override` kwarg defaulting to `None`, zero change to existing callers)
- **Untouched:** `factory/eval_schemas.py`, `factory/evaluator.py`, `factory/grader.py`, `factory/normalizer.py`, `factory/models_config.py`, `factory/oracle.py`, `factory/task1_adapter.py`, `factory/variation_engine.py`, `tests/test_evaluator.py`, `tests/test_normalizer.py`. Nothing committed or pushed.
- **Full Test Suite (`.\venv\Scripts\python.exe -m pytest -v`):** **173 passed in 37.72s** (0 failed, 0 skipped):
  - `82 / 82` original baseline tests (`test_evaluator.py`, `test_normalizer.py`)
  - `4 / 4` preflight tests (`test_preflight.py`)
  - `33 / 33` Task 2 tests (`test_variation_engine.py`)
  - `22 / 22` Task 3 tests (`test_renderer.py`)
  - `22 / 22` Task 4 tests (`test_oracle.py`)
  - `10 / 10` Task 5 tests (`test_mutator.py`)
