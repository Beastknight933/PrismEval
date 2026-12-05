# PrismEval — Task 2 Implementation Report: Task Variation Engine

**Date:** 2026-12-04  
**Repository:** `C:\Users\Drishaant Sarkar\Downloads\PrismEval`  
**Branch:** `feat/ai-evaluator`  
**Status:** Implemented behind narrow provisional Task 1 integration adapter (`PROVISIONAL — TASK 1 INTEGRATION REQUIRED`). **Generated suites are explicitly marked `benchmark_valid = False` until Task 1 verifies ground truth.**

---

## 1. Delivered Files (Isolated Scope)

| File | Purpose | Boundary Compliance |
|---|---|---|
| `factory/task1_adapter.py` | Narrow `Task1Port` protocol, `ProvisionalSceneEnvelope`, `GroundTruthResolution`, `ProvisionalTask1Adapter`, `UnverifiedGroundTruthError` | Does not create Task 1 files (`factory/scene_graph.py`, `factory/ground_truth.py`) or fabricate ground truth. |
| `factory/variation_engine.py` | `VariationEngine`, `VariationEngineConfig`, `ProvisionalTaskSpec`, `GeneratedTaskSuite`, and deterministic generators for all 5 `AxisId` × 3 `DifficultyTier` | Uses only frozen `factory.eval_schemas` enums/models and `factory.task1_adapter`. Zero imports from rendering, pixel oracle, counterfactual mutator, or evaluator modules. |
| `tests/test_variation_engine.py` | 33 tests covering 5×3×12=180 counts, determinism, metadata preservation, tier monotonic scaling, provisional adapter guard, verified port injection, invalid configs, and AST import isolation | No existing test files modified. |

Existing files untouched: `factory/eval_schemas.py`, `factory/normalizer.py`, `factory/grader.py`, `factory/evaluator.py`, `factory/models_config.py`, `tests/test_evaluator.py`, `tests/test_normalizer.py`, `pyproject.toml`, `requirements.txt`. Nothing committed or pushed.

---

## 2. Implemented Axis Generators & Allocation (180 Base Tasks)

Default `VariationEngineConfig` produces **5 axes × 3 tiers × 12 base cases = 180 base tasks** (`36` per axis, `60` per tier), with deterministic per-case seeds derived via SHA-256 of `"{base_seed}:{axis}:{tier}:{index}"` and `random.Random(case_seed)`.

| `AxisId` | Exact Enum | Tier Scaling (`TIER_1` → `TIER_2` → `TIER_3`) | `AnswerType` | Preserved `DistractorCause` Hooks |
|---:|---|---|---|---|
| `1` | `COUNTER_PRIOR_LEGEND` | `n_series`: 3 → 4 → 5; `n_points`: 4 → 6 → 8; counter-prior hex color bindings | `DISCRETE` | `PRIOR_COLOR`, `LEGEND_SWAP` |
| `2` | `MULTI_PANEL_CROSS_REF` | `n_panels`: 2 → 3 → 4; `n_x`: 4 → 5 → 6; multi-panel cross-lookup params | `NUMERIC` | `WRONG_PANEL`, `NEIGHBOR_X` |
| `3` | `DENSE_OVERLAP_GRID` | `n_series`: 4 → 6 → 8; `n_x`: 12 → 20 → 30; dense grid + controlled proximity | `NUMERIC` | `NEIGHBOR`, `NEIGHBOR_X` |
| `4` | `NON_TEXTUAL_INFERENCE` | `n_categories`: 4 → 6 → 8; `inference_steps`: 2 → 3 → 4; `show_value_labels=False` enforced | `NUMERIC` | `SINGLE_READING` |
| `5` | `DIRECTED_GRAPH_TRACING` | `n_nodes`: 5 → 8 → 11; `target_hops`: 2 → 3 → 4; `negated` + `dead_end` branches | `DISCRETE` | `OFF_BY_ONE_HOP`, `IGNORED_NEGATION`, `DEAD_END` |

Every `ProvisionalTaskSpec` preserves:
- Stable `task_id` (`ax{axis}_t{tier}_{index:03d}`)
- `axis`, `tier`, `case_index`, `seed`
- `structured_spec` (full parameterized chart/panel/graph definition)
- `question`, `answer_type`, `unit`, `abs_tol`, `rel_tol`, `choices`
- `expected_distractor_causes`, `render_metadata`, deterministic `spec_hash` (SHA-256)

---

## 3. Provisional Components (`PROVISIONAL — TASK 1 INTEGRATION REQUIRED`)

1. **`ProvisionalTask1Adapter` (`factory/task1_adapter.py`):**
   - `build_scene_graph(spec)` wraps `spec` in `ProvisionalSceneEnvelope(is_provisional=True)`.
   - `solve_ground_truth(scene_graph, spec)` returns `GroundTruthResolution(verified=False, benchmark_valid=False, ground_truth=None, status="PROVISIONAL — TASK 1 INTEGRATION REQUIRED")`.
2. **`ProvisionalTaskSpec.to_eval_case()` Guard:**
   - Calling `to_eval_case()` before Task 1 verifies ground truth raises `UnverifiedGroundTruthError`.
3. **`GeneratedTaskSuite` Flags:**
   - Default suite explicitly reports `provisional=True`, `benchmark_valid=False`, and `integration_status="PROVISIONAL — TASK 1 INTEGRATION REQUIRED"`.

---

## 4. Test Verification Results

- **Command:** `.\venv\Scripts\python.exe -m pytest -v` (Python `3.12.10`)
- **Result:** **119 passed in 0.38s** (0 failed, 0 skipped):
  - **82 / 82** original tests (`tests/test_evaluator.py`, `tests/test_normalizer.py`)
  - **4 / 4** preflight safety tests (`tests/test_preflight.py`)
  - **33 / 33** Task 2 Variation Engine & adapter boundary tests (`tests/test_variation_engine.py`)

---

## 5. Remaining Integration Blockers

1. **Task 1 (`SceneGraph` & `solve_scene_graph()`) Integration:** Until the Task 1 teammate supplies `factory/scene_graph.py` + `factory/ground_truth.py` (or approves `docs/TASK_1_INTEGRATION_CONTRACT.md`) and we plug a verified `Task1Port` adapter into `VariationEngine`, generated tasks carry `benchmark_valid=False` and `ground_truth=None`.
2. **External Technical Specification Prose Rules:** Detailed per-axis template rules (beyond frozen enums/taxonomy in `factory/eval_schemas.py`) are not present in the repository and must be cross-checked once Task 1 / technical spec is shared.
3. **Downstream Pipeline Tasks (Tasks 3, 4, 5, 6, 7):** Rendering (`renderer.py`), Pixel Oracle (`pixel_oracle.py`), Anti-Shortcut / Counterfactual Twin Mutator (`anti_shortcut.py`), and Task 6 CLI/Reporter alignment remain pending subsequent phases.
