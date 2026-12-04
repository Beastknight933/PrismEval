# PrismEval — Tasks 2–5 Read-Only Integration Audit

**Date:** 2026-12-04  
**Repository:** `C:\Users\Drishaant Sarkar\Downloads\PrismEval`  
**Branch:** `feat/ai-evaluator` (`d8ab595`)  
**Audit Scope:** Read-only end-to-end verification of Task 2 (`variation_engine.py`, `task1_adapter.py`) → Task 3 (`renderer.py`) → Task 4 (`oracle.py`) → Task 5 (`mutator.py`).

---

## 1. Tracked Files, Boundary Isolation & Git Status

- **`git diff` against `HEAD` (`d8ab595`):** **Empty (0 tracked files modified).**
- **Untouched existing modules:** `factory/eval_schemas.py`, `factory/evaluator.py`, `factory/grader.py`, `factory/models_config.py`, `factory/normalizer.py`, `tests/test_evaluator.py`, `tests/test_normalizer.py`, `pyproject.toml`, `requirements.txt`, `.gitignore`, `.gitattributes`.
- **Teammate-owned Tasks 1 & 6:** Not implemented and not modified (`factory/scene_graph.py`, `factory/ground_truth.py`, `factory/cli.py`, `factory/reporter.py`, `factory/inspector_app.py` remain absent).
- **New modules audited:** `factory/task1_adapter.py`, `factory/variation_engine.py`, `factory/renderer.py`, `factory/assets/fonts/DejaVuSans*.ttf`, `factory/oracle.py`, `factory/mutator.py`, `factory/preflight.py`, plus `tests/test_*.py` and `docs/*.md`.

---

## 2. Import Graph & Dependency Hygiene

Static AST inspection across all `factory/*.py` modules confirmed:
- **Runtime Dependency DAG:**  
  `eval_schemas` ← `task1_adapter` ← `variation_engine` ← `renderer` ← `oracle` ← `mutator`
- **Zero broken imports** and **zero runtime circular imports**.
- **Observation (Static AST-only cycle):** `factory/task1_adapter.py` imports `ProvisionalTaskSpec` from `factory.variation_engine` inside an `if TYPE_CHECKING:` block solely for static type hints; this is never executed at runtime.
- **Strict Isolation:** Tasks 2–5 have zero imports from `factory.evaluator`, `factory.grader`, `factory.normalizer`, `litellm`, or `streamlit`.

---

## 3. Clean End-to-End Pipeline Execution (Fresh Temporary Directories)

Executed `VariationEngine → ProceduralRenderer → PixelOracle → CounterfactualMutator` twice independently in fresh temporary output directories (`d1`, `d2`) with default `DEFAULT_BASE_SEED = 20261204` and unmodified `OracleThresholds`:

### 3.1 Base Task & Oracle Accounting (All 180 Base Tasks Accounted For)
| Stage | Count | Accounting Check |
|---|---:|---|
| Base tasks generated (`VariationEngine`) | **180** | `5 axes × 3 tiers × 12 = 180` |
| PNGs rendered (`ProceduralRenderer`) | **180** | `180 / 180` rendered at `1200×800`, `100 DPI` |
| Pixel Oracle `PASS` (`PixelOracle`) | **121** | Zero threshold relaxation applied |
| Pixel Oracle `REJECT` (`PixelOracle`) | **59** | `reject_rate = 0.3278`, `mismatch_rate = 0.0167` |
| Pixel Oracle `ERROR` | **0** | All 180 PNGs decoded & matched manifest dimensions |
| Accepted + Rejected Lineage Union | **180** | `121 + 59 = 180`, disjoint `task_id` sets (`ALL_180_ACCOUNTED: True`) |

**Oracle Rejection Reason Breakdown (59 rejected base tasks):**
- `answer_margin_violation`: **57**
- `color_mismatch`: **3**
- `line_marker_separation_too_small`: **2**  
*(Note: some tasks triggered more than one diagnostic reason.)*

### 3.2 Control & Twin Accounting (484 Emitted Records)
| Category | Count | Fraction / Notes |
|---|---:|---|
| Accepted `REAL` | **121** | `25.0%` of emitted |
| Counterfactual `TWIN` | **121** | `25.0%` of emitted |
| `BLANK` control | **121** | `25.0%` of emitted |
| `MISMATCHED` control | **121** | `25.0%` of emitted (`BAD_DONORS: []` — zero self/cross-axis pairs) |
| **Total Controls (`BLANK + MISMATCHED`)** | **242** | **`50.0%` of `484` emitted records** (`control_rate = 0.5`) |
| **Total Emitted Records** | **484** | All `484` tagged `ValidationStatus.PROVISIONAL_ORACLE_VERIFIED`, `benchmark_valid = False` |
| **Total Rejected Records** | **59** | All `59` tagged `ValidationStatus.REJECTED`, preserved in `rejected_lineage` |

### 3.3 Explicit Twin Coverage Statement
- **Twin coverage is `121 / 121` (`100.0%`) of Pixel-Oracle-accepted tasks**, **NOT** `180 / 180` of raw Task 2 base tasks (`121 / 180 = 67.22%` of base tasks).
- The remaining `59` base tasks were explicitly rejected by Task 4's unmodified `PixelOracle` thresholds and retained in `rejected_lineage` rather than silently discarded or forced through weakened thresholds.

---

## 4. Lineage, Determinism, Hashes & `REAL` Immutability

Verified across the two independent fresh temporary runs (`d1` vs `d2`):
- **`REAL` Image Immutability (`REAL_IMMUTABLE: True, True`):** SHA-256 hashes of all `180` original `REAL` PNGs before and after `CounterfactualMutator.process_batch()` were 100% identical.
- **Deterministic Lineage (`DETERMINISTIC_LINEAGE: True`):** All `121` `CounterfactualLineageRecord` entries matched field-for-field across both independent runs (`task_id`, `changed_field`, `old_value`, `new_value`, `pixel_diff`, `mismatched_donor_task_id`, oracle outcomes).
- **Deterministic Image SHA-256 Hashes (`DETERMINISTIC_EMITTED_SHAS: True`):** Every one of the `484` emitted `(task_id, condition, image_sha256)` tuples matched identically across both runs.
- **Metadata & Provisional Integrity:** `PROVISIONAL — TASK 1 INTEGRATION REQUIRED` preserved across Tasks 2, 3, 4, and 5; `benchmark_valid = False` on every emitted and rejected record.

---

## 5. Hidden Assumptions, Minor Duplication & Integration Observations (Read-Only)

1. **Duplicate Canonical Hashing Helper:** `_canonical_json` + SHA-256 hashing in `factory/variation_engine.py` and `_recompute_spec_hash` in `factory/mutator.py` implement identical canonical JSON hashing; can be unified or delegated to Task 1's `SceneGraph.canonical_hash()` once Task 1 lands.
2. **Duplicate Hex-to-RGB Helper:** `_hex_to_rgb` exists in `factory/oracle.py` (NumPy array) and `tests/test_renderer.py` (RGB tuple).
3. **Static `TYPE_CHECKING` Back-Reference:** `factory/task1_adapter.py` references `factory.variation_engine.ProvisionalTaskSpec` under `if TYPE_CHECKING:`; harmless at runtime, worth keeping clean or moving `ProvisionalTaskSpec` contract to a shared types module later.
4. **Minimum Donor Pool Assumption in Mutator:** `CounterfactualMutator.process_batch` requires `>= 2` passing `REAL` cases in the same `AxisId` to pair `MISMATCHED` controls without self-pairing (`MutatorError` on a 1-case single-axis batch).
5. **Task 1 Bridge Gap (`mismatched_image_answer`):** `EmittedCaseRecord.to_verified_eval_case()` currently omits `mismatched_image_answer` (which `mock/perfect-oracle` in `factory/evaluator.py` reads for `MISMATCHED`). Once Task 1's `solve_scene_graph()` is integrated, Task 5 should populate `mismatched_image_answer` when `condition == EvalCondition.MISMATCHED`.
6. **59 Oracle Rejections vs 180-Base-Task Benchmark Target:** With strict Task 4 thresholds and fixed seed `20261204`, `121/180` base tasks pass. Reaching `180` passing base tasks (`720` emitted) later requires deterministic retry/oversampling of Task 2 candidate indices per `(axis, tier)` cell without weakening Task 4 thresholds.

---

## 6. Full Test Suite Results

- **Command:** `.\venv\Scripts\python.exe -m pytest -v` (Python `3.12.10`)
- **Result:** **173 passed in 36.66s** (0 failed, 0 skipped):
  - `tests/test_evaluator.py` + `tests/test_normalizer.py`: **82 passed** (original baseline intact)
  - `tests/test_preflight.py`: **4 passed**
  - `tests/test_variation_engine.py`: **33 passed**
  - `tests/test_renderer.py`: **22 passed**
  - `tests/test_oracle.py`: **22 passed**
  - `tests/test_mutator.py`: **10 passed**

---

## 7. Integration Verdict

Tasks 2–5 (`Variation Engine → Procedural Renderer → Pixel Oracle → Counterfactual Mutator`) are **cleanly integrated, deterministic, boundary-isolated, and ready for Task 1 & Task 6 integration**. No code edits were made during this audit, and nothing was committed or pushed.
