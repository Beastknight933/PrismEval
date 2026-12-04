# PrismEval Benchmark Configuration (Provisional)

## 1. Exact Axis Definitions Retrieved from Existing Schemas

> **Repository Note:** Neither `main` (`486ac4e`) nor `feat/ai-evaluator` (`d8ab595`) contains a separate prose technical specification document or `README.md`. All definitions below are retrieved directly from `factory/eval_schemas.py` and `tests/test_evaluator.py` without invention.

### 1.1 `AxisId` (`factory/eval_schemas.py:12-20`) & Associated Failure Taxonomy

| `AxisId` Value | Enum Member | Mapped `DistractorCause` (`eval_schemas.py:46-58`) | Mapped `FailureType` (`eval_schemas.py:60-84`) | Evidence in Existing Code / Tests |
|---|---|---|---|---|
| `1` | `COUNTER_PRIOR_LEGEND` | `PRIOR_COLOR`, `LEGEND_SWAP` | `color_prior_error`, `legend_swap` | `test_evaluator.py:36`: *"Axis 1: Counter-prior legend binding (discrete)"*; `prior.failure_taxonomy_counts` checks `color_prior_error` (`test_evaluator.py:223-224`). |
| `2` | `MULTI_PANEL_CROSS_REF` | `WRONG_PANEL`, `NEIGHBOR_X` | `wrong_panel_or_wrong_x` | `eval_schemas.py:51-52, 77-78` |
| `3` | `DENSE_OVERLAP_GRID` | `NEIGHBOR` (and `NEIGHBOR_X`) | `neighbor_confusion` (and `wrong_panel_or_wrong_x`) | `eval_schemas.py:53, 79`; `test_evaluator.py:157` |
| `4` | `NON_TEXTUAL_INFERENCE` | `SINGLE_READING` | `single_reading_shortcut` | `test_evaluator.py:41`: *"Axis 4: Non-textual multi-step inference (numeric)"*; question example: *"By how much does A exceed B at peak?"* (`test_evaluator.py:110`). |
| `5` | `DIRECTED_GRAPH_TRACING` | `OFF_BY_ONE_HOP`, `IGNORED_NEGATION`, `DEAD_END` | `hop_or_negation_error` | `eval_schemas.py:55-57, 81-83` |

### 1.2 Difficulty Tiers (`factory/eval_schemas.py:22-28`)
- `DifficultyTier.TIER_1 = 1`
- `DifficultyTier.TIER_2 = 2`
- `DifficultyTier.TIER_3 = 3`

### 1.3 Evaluation Conditions (`factory/eval_schemas.py:30-37`)
- `EvalCondition.REAL = "real"` — Valid rendered visual task (`base case`).
- `EvalCondition.BLANK = "blank"` — Visual-absence anti-shortcut control.
- `EvalCondition.MISMATCHED = "mismatched"` — Image-question mismatch anti-shortcut control.
- `EvalCondition.TWIN = "twin"` — Counterfactual twin perturbation of the `REAL` scene graph.

---

## 2. Provisional Benchmark Allocation

**Target:** `5 axes × 3 tiers × 12 base tasks = 180 base tasks`.

| Axis | Tier 1 Base | Tier 2 Base | Tier 3 Base | Base Tasks (`REAL`) | `BLANK` Controls | `MISMATCHED` Controls | `TWIN` Counterfactuals | Total `EvalCase` Units |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1: COUNTER_PRIOR_LEGEND` | 12 | 12 | 12 | 36 | 36 | 36 | 36 | 144 |
| `2: MULTI_PANEL_CROSS_REF` | 12 | 12 | 12 | 36 | 36 | 36 | 36 | 144 |
| `3: DENSE_OVERLAP_GRID` | 12 | 12 | 12 | 36 | 36 | 36 | 36 | 144 |
| `4: NON_TEXTUAL_INFERENCE` | 12 | 12 | 12 | 36 | 36 | 36 | 36 | 144 |
| `5: DIRECTED_GRAPH_TRACING` | 12 | 12 | 12 | 36 | 36 | 36 | 36 | 144 |
| **Total** | **60** | **60** | **60** | **180** | **180** | **180** | **180** | **720** |

*Note on `gemini/gemini-2.5-flash` in `factory/models_config.py:60-69`:* Its default `conditions` list contains `[EvalCondition.REAL, EvalCondition.TWIN]` (360 cases), whereas `openai/gpt-4o`, `anthropic/claude-3-7-sonnet-latest`, and `KEYLESS_MOCK_MODELS` evaluate all 4 conditions (720 cases).

---

## 3. Separate Identifiability of Base Cases, Controls, and Counterfactual Twins

To satisfy `factory/evaluator.py` deduplication (`(task_id, condition, model_id)`) and `factory/grader.py` counterfactual pairing (`real_by_task[task_id]` paired with `twin_by_task[task_id]`):
1. **Shared Base `task_id`:** Each of the 180 base tasks receives a deterministic, unique `task_id` encoding axis, tier, and 1-based index:  
   `ax{axis.value}_t{tier.value}_{idx:03d}` (e.g., `ax1_t1_001` through `ax5_t3_012`).
2. **Condition Separation via `EvalCase.condition`:**
   - Base cases have `condition = EvalCondition.REAL`.
   - Anti-shortcut controls have `condition = EvalCondition.BLANK` or `EvalCondition.MISMATCHED`.
   - Counterfactual twins have `condition = EvalCondition.TWIN`.
   - `grader.py` never mixes conditions in primary metrics (`accuracy_real`, `accuracy_blank`, `accuracy_mismatched`, `accuracy_twin` are computed strictly separately, and `by_axis_accuracy` / `by_tier_accuracy` slice only `EvalCondition.REAL`).
3. **Distinct On-Disk Image Paths:**
   - `outputs/images/{task_id}_real.png`
   - `outputs/images/{task_id}_blank.png`
   - `outputs/images/{task_id}_mismatched.png`
   - `outputs/images/{task_id}_twin.png`
4. **Distinct `scene_graph_hash` Values:**
   - `REAL` records the base `SceneGraph` hash.
   - `TWIN` records the mutated counterfactual `SceneGraph` hash (guaranteed distinct from `REAL` when the scene changes).
   - `BLANK` and `MISMATCHED` preserve traceability via `task_id` and `condition`.
