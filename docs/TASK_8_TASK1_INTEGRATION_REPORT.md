# Task 8 — Task 1 Integration, Verification & Workspace Cleanup Report

**Branch:** `feat/ai-evaluator`  
**Base Commit:** `986fc6d`  
**Status:** Integrated cleanly; `benchmark_valid=True` enabled strictly under `RealTask1Adapter` (`VERIFIED_TASK1`); **229 passed, 0 failed** (0 skipped).

---

## 1. Teammate Folder Inspection, File Move & Workspace Cleanup

1. **Inspected source folder:** `C:\Users\Drishaant Sarkar\Downloads\PrismEval-feat-ai-evaluator\PrismEval-feat-ai-evaluator\PrismEval-feature-scene-ground-truth-v2` (matching `origin/feature/scene-ground-truth-v2` at commit `a88bfbd`).
2. **Moved Task 1 implementation files** into `C:\Users\Drishaant Sarkar\Downloads\PrismEval` without overwriting main-repo config (`requirements.txt` and `.gitattributes` were preserved untouched):
   - `factory/scene_graph.py`
   - `factory/ground_truth.py`
   - `tests/test_scene_graph.py`
   - `tests/test_ground_truth.py`
3. **Removed leftover temporary folder:** Verified only `.venv/`, empty `factory/`, empty `tests/`, `.gitattributes`, and older `requirements.txt` remained, then deleted `PrismEval-feature-scene-ground-truth-v2` (`Test-Path` confirmed `False`).

---

## 2. Task 1–7 Integration Summary

| Component | Integration Changes Made |
| --- | --- |
| `factory/task1_adapter.py` | Implemented `RealTask1Adapter` wrapping Task 1 `SceneGraph`, `compute_scene_graph_hash`, `solve_scene_ground_truth`, `verify_twin_contrast`, and `solve_mismatched_answer`; resolved series labels (`reference_series`, `target_series`) to canonical `series_id` on Axes 2–3; added `get_default_task1_adapter()`, `compute_canonical_scene_hash()`, and `VERIFIED_BANNER = "VERIFIED_TASK1"`; kept `ProvisionalTask1Adapter` for explicit fail-closed isolation tests. |
| `factory/variation_engine.py` | Default `VariationEngine()` now uses `get_default_task1_adapter()` (`RealTask1Adapter`). Aligned Axis 1 metadata (`prior_expected_label`, `color_name`, guaranteed threshold crossing), Axis 4 ops (`peak_difference`, `average_at_x`, `count_ge_threshold` with `threshold=50.0` and `rel_tol=0.02`), and Axis 5 op (`conditional_path_target` with `rule="min_weight"`, `choices=node_ids[1:]`). |
| `factory/renderer.py` | Rendered Axis 5 dashed linestyle directly from `is_neg` (`"--" if is_neg else "-"`) so single-field `is_negated` mutations toggle edge dash style reliably without requiring a second field edit. |
| `factory/oracle.py` | Made Axis 4 `_check_answer_margin_and_separation` op-aware (`peak_difference`, `average_at_x`, and `count_ge_threshold` enforcing `> 4.0px` point-to-threshold margin) without weakening any threshold. |
| `factory/mutator.py` | Default `CounterfactualMutator()` now uses `get_default_task1_adapter()`. Updated `_apply_single_field_mutation` for Axis 1 (`first_to_reach_threshold` & `argmax_at_x` winner flips), Axis 2 (`x_idx` aligned to `reference_series` argmax), Axis 3 (expanded distinct candidate heights with max-shift fallback), Axis 4 (`average_at_x` & `count_ge_threshold` single-point mutations), and Axis 5 (negated/start/backbone priority ordering). Enforced `RealTask1Adapter.verify_twin(..., require_answer_change=True)`, populated `mismatched_image_answer` via `solve_mismatched_answer`, and preserved backwards compatibility with custom 1-arg `Task1Port` stubs. |
| `factory/ground_truth.py` | Task 8.1 fix: added `preserve_distinct_causes: bool = False` to `_finalize_distractors` and enabled `preserve_distinct_causes=True` across all four Axis 5 `_finalize_distractors` call sites (`_solve_axis5_directed_graph`) so colliding values with distinct semantic causes (e.g., `IGNORED_NEGATION` = 1 and `DEAD_END` = 1) are each retained while duplicate `(value, cause)` pairs, truth-equivalent candidates, and default Axes 1–4 value-only deduplication remain unchanged. |
| `tests/` | Updated provisional-default assertions in `test_variation_engine.py`, `test_renderer.py`, `test_oracle.py`, `test_mutator.py`, and `test_task6_integration.py` (passing `ProvisionalTask1Adapter()` explicitly for fail-closed provisional tests), updated clean oracle index in `test_oracle.py` for Axis 4 Tier 3 (`2 -> 1`), added `tests/test_task1_integration.py` (31 end-to-end integration tests across all 5 axes × 3 tiers + Task 6), and added regression test `test_duplicate_valued_distractors_preserve_distinct_causes_and_grading` in `tests/test_ground_truth.py` while keeping `test_axis5_directed_graph_tracing_and_distractors` untouched. |
| `outputs/metadata/submission_run_metadata.json` | Updated from re-verified fresh-temp 180-task pipeline run after Task 8.1 (`task1_status: "VERIFIED_TASK1"`, `provisional: false`, `benchmark_valid: true`). |

---

## 3. Full 180-Task End-to-End Pipeline Verification

Executed cleanly from a fresh temporary output directory with `RealTask1Adapter` → `VariationEngine` → `ProceduralRenderer` → `PixelOracle` → `CounterfactualMutator` → `Task6Adapter` → `Evaluator` (`KEYLESS_MOCK_MODELS`) → `Reporter`:

- **Base tasks generated:** `180` (`12` per `(axis, tier)` cell across 5 axes × 3 tiers)
- **Oracle results (`PixelOracle`):** `130 PASS`, `50 REJECT`, `0 ERROR` (`oracle_reject_rate = 0.2778`, `oracle_mismatch_rate = 0.0167`; reasons: `answer_margin_violation: 48`, `color_mismatch: 3`, `line_marker_separation_too_small: 2`)
- **All 50 oracle-rejected cases preserved:** `rejected_lineage` has `50` records with `validation_status="rejected"` and `benchmark_valid=False`.
- **Counterfactual Mutator (`CounterfactualMutator`):**
  - `accepted_real = 130` (`benchmark_valid=True`, `provisional=False`, `integration_status="VERIFIED_TASK1"`)
  - `twin_count = 130` (`1.0` twin coverage of oracle-accepted tasks; `0.7222` of all 180 base tasks; all pass `verify_twin_contrast(..., require_answer_change=True)`, `PixelOracle`, and `verify_localized_pixel_diff` with `pixel_diff_reject_count = 0`)
  - `blank_count = 130`, `mismatched_count = 130`, `control_count = 260`
  - `total_emitted_records = 520` (`control_rate = 0.5000` over `total_emitted_cases`)
- **Accepted distribution by `(axis, tier)`:**
  - Axis 1: Tier 1 `10`, Tier 2 `8`, Tier 3 `4`
  - Axis 2: Tier 1 `10`, Tier 2 `9`, Tier 3 `8`
  - Axis 3: Tier 1 `9`, Tier 2 `3`, Tier 3 `4`
  - Axis 4: Tier 1 `8`, Tier 2 `12`, Tier 3 `9`
  - Axis 5: Tier 1 `12`, Tier 2 `12`, Tier 3 `12`
- **Task 6 Keyless Mock Evaluation + Reporter (`1560` records across 3 mock models):**
  - `mock/perfect-oracle`: `accuracy_real = 1.0`, `accuracy_twin = 1.0`, `accuracy_blank = 0.0`, `accuracy_mismatched = 0.2231`, `visual_reliance_delta_blank = 1.0`, `visual_reliance_delta_mismatched = 0.7769`, `counterfactual_consistency = 1.0`, `refusal_rate = 0.25`
  - `mock/random-guesser`: `accuracy_real = 0.0615`, `accuracy_twin = 0.1231`, `accuracy_blank = 0.1692`, `accuracy_mismatched = 0.1154`, `counterfactual_consistency = 0.0`
  - `mock/prior-only`: `accuracy_real = 0.0`, `accuracy_twin = 0.0`, `accuracy_blank = 0.0`, `accuracy_mismatched = 0.0`, `counterfactual_consistency = 0.0`
- **Live VLM evaluation:** Not run (`ready_for_live_eval: false`, `explicit_authorization: false`, no live API keys present).

---

## 4. Test Suite, CLI, Dashboard & Git Status Verification

- **Pytest (`.\venv\Scripts\python.exe -m pytest -v`):** **`229 passed, 0 failed` in 69.48s** (0 skipped).
- **Task 1 unit + regression tests (`.\venv\Scripts\python.exe -m pytest tests/test_scene_graph.py tests/test_ground_truth.py -v`):** **16 passed in 0.35s** (including unmodified `test_axis5_directed_graph_tracing_and_distractors`, `test_distractor_deduplication_and_truth_removal`, `test_axis1_semantic_legend_resolution_and_prior_color`, and new `test_duplicate_valued_distractors_preserve_distinct_causes_and_grading`).
- **Task 1 integration tests (`.\venv\Scripts\python.exe -m pytest tests/test_task1_integration.py -v`):** **31 passed in 21.79s**.
- **CLI (`python -m prismeval --help`, `eval --help`, `report --help`, `inspect --help`):** All exit `0`.
- **Dashboard (`AppTest.from_file('dashboard/app.py')`):** Loads cleanly against pipeline-emitted `evaluation.jsonl` (`24` sample rows).
- **Git hygiene:** No commits or pushes performed (`git status -s` shows clean Task 1 integration files and Task 2–7 changes on `feat/ai-evaluator`, with `.venv` untracked/excluded).
