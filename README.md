# PrismEval

**Deterministic Visual Task Factory, Anti-Shortcut Controls, Counterfactual Twins, and VLM Evaluation Suite.**

PrismEval programmatically generates visual reasoning benchmarks across five orthogonal axes and three difficulty tiers, renders deterministic `1200×800` charts and directed graphs with bundled `DejaVu` fonts, audits every visual artifact with a model-free pixel oracle, pairs accepted tasks with `BLANK`, `MISMATCHED`, and single-field counterfactual `TWIN` controls, and evaluates models end-to-end with automatic failure taxonomy attribution.

---

## Architecture & Pipeline

```text
VariationEngine (Task 2)
   └─▶ RealTask1Adapter → SceneGraph + GroundTruth Solver (Task 1)
          └─▶ ProceduralRenderer (Task 3, Matplotlib/Pillow + DejaVu TTFs)
                 └─▶ PixelOracle (Task 4, model-free RGB/mask/transform checks)
                        └─▶ CounterfactualMutator (Task 5: TWIN + BLANK + MISMATCHED)
                               └─▶ Task6Adapter → Evaluator / Grader / Normalizer
                                      └─▶ Reporter · CLI (prismeval) · Streamlit Dashboard
```

### Five Orthogonal Visual-Reasoning Axes (`5 axes × 3 tiers × 12 = 180 base tasks`)

| Axis | ID | Focus |
| --- | --- | --- |
| `COUNTER_PRIOR_LEGEND` | 1 | Semantic legend reading under counter-prior color bindings |
| `MULTI_PANEL_CROSS_REF` | 2 | Multi-panel cross-reference lookup (peak step → target panel read) |
| `DENSE_OVERLAP_GRID` | 3 | Overlapping multi-series telemetry localization at exact coordinates |
| `NON_TEXTUAL_INFERENCE` | 4 | Label-free multi-step arithmetic inference (`peak_difference`, `average_at_x`, `count_ge_threshold`) |
| `DIRECTED_GRAPH_TRACING` | 5 | Conditional minimum-weight path tracing avoiding forbidden/negated edges |

---

## Verified Benchmark Summary (`base_seed = 20261204`)

Observed counts recorded in [`outputs/metadata/submission_run_metadata.json`](outputs/metadata/submission_run_metadata.json):

- **Test Suite:** **229 passed, 0 failed** (`0` skipped) across 13 test modules.
- **Generated Base Tasks:** `180` (`12` per `(axis, tier)` cell).
- **Pixel Oracle (`PixelOracle`):** **`130 PASS`**, **`50 REJECT`**, **`0 ERROR`** (`reject_rate = 0.2778`, `mismatch_rate = 0.0167`).
  - All `50` rejected cases remain strictly excluded from valid benchmark records and preserved in `rejected_lineage.jsonl` with `benchmark_valid = false`.
- **Counterfactual Mutator (`CounterfactualMutator`):**
  - `130 REAL` + `130 TWIN` + `130 BLANK` + `130 MISMATCHED` = **`520` emitted records** (`benchmark_valid = true`, `VERIFIED_TASK1`).
  - **Control rate:** `50.0%` (`260 / 520` emitted records).
  - **Twin coverage:** `100.0%` of oracle-accepted tasks (`130 / 130`; `72.22%` of 180 base tasks), all verified via Task 1 `verify_twin_contrast(..., require_answer_change=True)`, `PixelOracle`, and localized pixel-difference masks (`pixel_diff_reject_count = 0`).
- **Offline Keyless Mock Evaluation (`1560` records = `520 × 3` mock models):**
  - `mock/perfect-oracle`: `accuracy_real = 1.0`, `accuracy_twin = 1.0`, `accuracy_blank = 0.0`, `accuracy_mismatched = 0.2231`, `counterfactual_consistency = 1.0`, `refusal_rate = 0.25`.
  - `mock/random-guesser`: `accuracy_real = 0.0615`, `accuracy_twin = 0.1231`, `accuracy_blank = 0.1692`, `accuracy_mismatched = 0.1154`.
  - `mock/prior-only`: `accuracy_real = 0.0` across all conditions.

> **Note:** Keyless mock evaluation (`--models mock`) validates the evaluation, normalization, grading, failure taxonomy, reporting, CLI, and dashboard pipeline offline — it is **not** live VLM evaluation. Live model evaluation (`--models live`) requires provider API keys and explicit user authorization (`ready_for_live_eval = false` when no keys are configured).

---

## Quick Start

**Requirements:** Python `3.11+` (verified on Python `3.12.10`).

### 1. Install in a Virtual Environment

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip "setuptools>=68.0"
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
```

Verify installation and bundled DejaVu fonts:

```powershell
.\venv\Scripts\python.exe -m prismeval --help
.\venv\Scripts\python.exe -c "import pathlib; assert len(list(pathlib.Path('factory/assets/fonts').glob('*.ttf'))) == 3"
```

*(Note for Windows hosts with Application Control: use `python -m prismeval` rather than `.\venv\Scripts\prismeval.exe`.)*

### 2. Run the Full Test Suite

```powershell
.\venv\Scripts\python.exe -m pytest -v
```

### 3. Generate Suite, Render, Verify & Run Offline Mock Evaluation

```powershell
# Generate 180 base tasks -> PixelOracle -> Mutator -> export 520 verified EvalCase rows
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
print('Emitted EvalCases:', len(eval_cases), 'Rejected preserved:', len(batch.rejected_lineage))
"

# Run offline keyless mock evaluation, generate reports, inspect logs, launch dashboard
.\venv\Scripts\python.exe -m prismeval eval --cases outputs/cases_manifest.jsonl --models mock --log outputs/evaluation.jsonl --no-resume
.\venv\Scripts\python.exe -m prismeval report --log outputs/evaluation.jsonl --output outputs/reports
.\venv\Scripts\python.exe -m prismeval inspect --log outputs/evaluation.jsonl --model mock/perfect-oracle --condition real --limit 20
.\venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

### 4. Docker (`python:3.12-slim`)

```bash
docker build -t prismeval:0.1.0 .
docker run --rm prismeval:0.1.0 --help
```

*(Note: `Dockerfile` matches the pinned `requirements.txt` and `pyproject.toml` setup verified in a clean local Python 3.12 environment; `docker build`/`docker run` was not executed on the Windows authoring host where Docker is not installed.)*

### 5. Live VLM Evaluation (Only When Authorized)

Check credential readiness safely without exposing secret values:

```powershell
.\venv\Scripts\python.exe -c "from factory.preflight import run_live_eval_preflight; print(run_live_eval_preflight())"
```

Declared live models in [`factory/models_config.py`](factory/models_config.py) (`openai/gpt-4o`, `anthropic/claude-3-7-sonnet-latest`, `gemini/gemini-2.5-flash`) require `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY` / `GOOGLE_API_KEY` set in the environment and explicit `--models live` invocation.

---

## Repository Layout

```text
PrismEval/
├── dashboard/app.py                        # Read-only Streamlit evaluation inspector
├── docs/                                   # Integration contracts, audit reports, run guides
│   ├── REPRODUCIBLE_RUN_GUIDE.md
│   ├── DEMO_WALKTHROUGH.md
│   ├── TASK_8_TASK1_INTEGRATION_REPORT.md
│   └── TASK_9_FINAL_SUBMISSION_AUDIT.md
├── factory/
│   ├── assets/fonts/                       # Bundled DejaVuSans, DejaVuSans-Bold, DejaVuSansMono TTFs
│   ├── scene_graph.py                      # Canonical Task 1 SceneGraph schema & hashing
│   ├── ground_truth.py                     # Deterministic Task 1 solver, distractors & twin contrast
│   ├── variation_engine.py                 # Task 2 deterministic suite generator (180 base tasks)
│   ├── renderer.py                         # Task 3 Matplotlib/Pillow procedural PNG renderer
│   ├── oracle.py                           # Task 4 model-free RGB/geometry/answer-margin pixel oracle
│   ├── mutator.py                          # Task 5 BLANK/MISMATCHED controls & counterfactual TWINs
│   ├── task1_adapter.py                    # RealTask1Adapter + ProvisionalTask1Adapter guard
│   ├── task6_adapter.py                    # Verified Task 2–5 <-> Task 6 CLI/Reporter bridge
│   ├── evaluator.py, grader.py, normalizer.py, eval_schemas.py, models_config.py, reporter.py, preflight.py
├── outputs/metadata/submission_run_metadata.json
├── prismeval/                              # CLI package (`python -m prismeval {eval,report,inspect}`)
├── tests/                                  # 229 unit & end-to-end integration tests
├── Dockerfile
├── pyproject.toml
└── requirements.txt
```

See [`docs/REPRODUCIBLE_RUN_GUIDE.md`](docs/REPRODUCIBLE_RUN_GUIDE.md) and [`docs/DEMO_WALKTHROUGH.md`](docs/DEMO_WALKTHROUGH.md) for detailed step-by-step instructions.
