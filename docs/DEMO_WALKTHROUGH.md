# PrismEval — End-to-End Demo Walkthrough

This walkthrough traces all 7 stages of PrismEval using deterministic code paths and verified post-Task-1 outputs (`base_seed = 20261204`). Oracle-accepted vs. rejected cases and offline mock baselines vs. unrun live VLM evaluations are explicitly distinguished.

---

## Step 1 — Generate 180 Base Tasks (`VariationEngine` + `RealTask1Adapter`)
- Run `VariationEngine().generate_suite()` across the 5 frozen `AxisId`s (`COUNTER_PRIOR_LEGEND`, `MULTI_PANEL_CROSS_REF`, `DENSE_OVERLAP_GRID`, `NON_TEXTUAL_INFERENCE`, `DIRECTED_GRAPH_TRACING`) × 3 `DifficultyTier`s × 12 cases = **180 generated tasks**.
- Inspect deterministic SHA-256 seeds, `task_id` naming (`ax1_t1_001`..`ax5_t3_012`), Task 1 `SceneGraph` hashes, and `VERIFIED_TASK1` ground truth (`benchmark_valid = true`). *(If `ProvisionalTask1Adapter` is explicitly injected instead, `benchmark_valid` remains `false`.)*

## Step 2 — Render Visual Assets (`ProceduralRenderer`)
- Run `ProceduralRenderer().render_suite(...)` using bundled `DejaVuSans` fonts (`factory/assets/fonts/`) and headless Matplotlib Agg + Pillow.
- Inspect any rendered `1200×800` PNG (`100 DPI`, e.g., `ax1_t1_004_real.png`, `ax2_t1_002_real.png`, `ax5_t1_001_real.png`) alongside `render_manifest.jsonl` showing affine `PanelTransform` and `BoundingBoxPx` entries.

## Step 3 — Display Pixel Oracle `PASS` / `REJECT` Results (`PixelOracle`)
- Run `PixelOracle().verify_batch(...)` with unmodified thresholds.
- Observed split across the 180 rendered tasks:
  - **130 `PASS`** (oracle-accepted; e.g., `ax1_t1_004`, `ax2_t1_002`, `ax3_t1_001`, `ax4_t1_001`, `ax5_t1_001`..`ax5_t3_012`)
  - **50 `REJECT`**, **`0 ERROR`** (`reject_rate = 0.2778`, `mismatch_rate = 0.0167`)
- Highlight real diagnostics in `rejected_lineage.jsonl` (e.g., `ax1_t1_001` rejected for `answer_margin_violation` at `2.453px` from threshold; `ax3_t1_002` rejected for `line_marker_separation_too_small` at `1.895px` and `answer_margin_violation` at `0.22`).
- All **50 rejected base cases** remain strictly separated in `rejected_lineage.jsonl` (`validation_status="rejected"`, `benchmark_valid=false`) and never enter `cases_manifest.jsonl`.

## Step 4 — Show `BLANK` and `MISMATCHED` Controls (`CounterfactualMutator`)
- Inspect `controls/{task_id}_blank.png`: empty `1200×800` neutral frame with zero data marks, labels, or answer hints.
- Inspect `controls/{task_id}_mismatched.png` + `lineage.jsonl`: shows the paired `mismatched_donor_task_id` from a compatible `(axis, tier)` (with `mismatched_image_answer` solved via Task 1 when structurally compatible) while original `REAL` PNGs remain untouched.
- Control accounting: **`130 BLANK + 130 MISMATCHED = 260`** control records out of **`520` emitted records** (**50.0% control rate**).

## Step 5 — Show Counterfactual Twins & Pixel Localization
- Inspect `twins/{task_id}_twin.png` alongside `lineage.jsonl`:
  - Shows exact single changed field (`changed_field`, `old_value`, `new_value`), Task 1 `verify_twin_contrast(..., require_answer_change=True)` validation, `real_oracle_outcome = PASS`, `twin_oracle_outcome = PASS`, and `pixel_diff` (`localized_fraction >= 0.85`, `changed_area_ratio <= 0.18`, `pixel_diff_reject_count = 0`).
  - Final emitted composition: **`130 REAL + 130 TWIN + 130 BLANK + 130 MISMATCHED = 520` emitted records** (`benchmark_valid = true`).
  - Twin coverage: **130 / 130 (100%)** of oracle-accepted tasks (`72.22%` of all `180` generated base tasks).

## Step 6 — Run Offline Keyless Mock Evaluation (`Evaluator` & `python -m prismeval eval --models mock`)
- Export verified `EvalCase` JSONL (`export_verified_cases_for_task6(...)` writes `520` records to `outputs/cases_manifest.jsonl`) and run:
  `.\venv\Scripts\python.exe -m prismeval eval --cases outputs/cases_manifest.jsonl --models mock --log outputs/evaluation.jsonl --no-resume`
- *(Use `python -m prismeval`, not `.\venv\Scripts\prismeval.exe`, which may be blocked by Windows Application Control.)*
- Produces **`1560` keyless mock evaluation records** (`520 × 3` mock models: `mock/perfect-oracle`, `mock/random-guesser`, `mock/prior-only`):
  - `mock/perfect-oracle`: `1.0` accuracy on `REAL` & `TWIN`, `0.0` on `BLANK`, `0.2231` on `MISMATCHED`, `counterfactual_consistency = 1.0`, `refusal_rate = 0.25`.
  - `mock/random-guesser`: `0.0615` `REAL`, `0.1231` `TWIN`, `0.1692` `BLANK`, `0.1154` `MISMATCHED`.
  - `mock/prior-only`: `0.0` across conditions.
- **Mock vs. Live Clarification:** Keyless mock evaluation is **NOT** live VLM evaluation; live runs (`--models live`) require provider API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`/`GOOGLE_API_KEY`), explicit authorization, and were **not executed** (`$0.00` spent). Also note `docker` build/run remains unverified on this host because Docker is not installed.

## Step 7 — Generate Reports & Inspect Dashboard (`Reporter`, `CLI`, `dashboard/app.py`)
- Run `.\venv\Scripts\python.exe -m prismeval report --log outputs/evaluation.jsonl --output outputs/reports` -> inspect `report.json`, `report.md`, and `records.csv`.
- Run `.\venv\Scripts\python.exe -m prismeval inspect --log outputs/evaluation.jsonl --model mock/perfect-oracle --condition real --limit 10`.
- Launch `.\venv\Scripts\python.exe -m streamlit run dashboard/app.py` (pointing sidebar to `outputs/evaluation.jsonl`) to browse model comparisons, condition bar charts, failure taxonomy distribution, axis/tier breakdowns, and raw model replies. *(If Windows Application Control blocks `venv` `pandas` DLLs, run Streamlit from system Python; full pytest suite verified at **229 passed, 0 failed**.)*
