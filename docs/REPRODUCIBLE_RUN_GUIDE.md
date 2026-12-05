# PrismEval — Reproducible Run Guide

**Supported Python:** Python `3.11+` (verified on **Python `3.12.10`**).

---

## 1. Environment Setup

### Option A: Local Python 3.12 Virtual Environment
```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip "setuptools>=68.0"
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
```

Verify installation (`python -m prismeval` is used instead of `.\venv\Scripts\prismeval.exe`, which can be blocked by Windows Application Control policy) and bundled DejaVu fonts:
```powershell
.\venv\Scripts\python.exe -m prismeval --help
.\venv\Scripts\python.exe -c "import pathlib; assert len(list(pathlib.Path('factory/assets/fonts').glob('*.ttf'))) == 3"
```

### Option B: Docker (Python 3.12-slim)
On a host with Docker installed *(not verified on this Windows host because the `docker` CLI/daemon is not installed)*:
```bash
docker build -t prismeval:0.1.0 .
docker run --rm prismeval:0.1.0 --help
```

---

## 2. Run the Complete Test Suite

```powershell
.\venv\Scripts\python.exe -m pytest -v
```
Expected result: **229 passed, 0 failed** (0 skipped across all 13 test suites covering Task 1 `SceneGraph` + `GroundTruth` + integration, preflight, Task 2 Variation Engine, Task 3 Renderer, Task 4 Pixel Oracle, Task 5 Mutator, evaluator/normalizer, CLI, Reporter, and Task 6 integration).

---

## 3. Generate the 180-Task Suite, Render PNGs, Run Pixel Oracle, Mutator & Verified Export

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
oracle = PixelOracle()
mutator = CounterfactualMutator(renderer=renderer, oracle=oracle)
batch = mutator.process_batch(suite.tasks, manifest.entries, controls_dir=out / 'images' / 'controls', twins_dir=out / 'images' / 'twins', repo_root=Path('.'))
eval_cases, artifacts = export_verified_cases_for_task6(batch, out / 'cases_manifest.jsonl', output_dir=out)
print('Base:', suite.total_cases, 'Accepted:', batch.real_oracle_passed, 'Rejected:', len(batch.rejected_lineage), 'Emitted:', batch.total_emitted_cases, 'Benchmark valid:', batch.benchmark_valid, 'EvalCases:', len(eval_cases))
"
```

Verified deterministic counts (`base_seed = 20261204`, `RealTask1Adapter`):
- **Generated base tasks:** `180` (`5 axes × 3 tiers × 12`).
- **Oracle outcomes:** **`130 PASS`**, **`50 REJECT`**, **`0 ERROR`**.
- **Oracle-accepted vs. rejected separation:**
  - The **`130` oracle-accepted cases** yield `130 REAL`, `130 TWIN`, `130 BLANK`, `130 MISMATCHED` = **`520` emitted records** (`benchmark_valid=true`, `50%` controls, `100%` twin coverage of oracle-accepted tasks / `72.22%` of 180 base tasks), exported to `outputs/cases_manifest.jsonl`.
  - All **`50` oracle-rejected cases** remain strictly excluded from `cases_manifest.jsonl` and are preserved in `outputs/metadata/rejected_lineage.jsonl` with `validation_status="rejected"` and `benchmark_valid=false`.
- **Fail-closed fallback:** Explicit `ProvisionalTask1Adapter()` still enforces `benchmark_valid=false` and blocks `export_verified_cases_for_task6()` whenever Task 1 truth is withheld.

---

## 4. Run Offline Keyless Mock Evaluation, Reports & Dashboard

> **Important:** Keyless mock evaluation (`--models mock`) tests the evaluation pipeline, normalization, grading, failure taxonomy, reporting, CLI, and dashboard deterministically — it is **NOT** live VLM evaluation and makes zero external API calls.

```powershell
# 1. Run keyless mock models across the 520 emitted cases -> 1560 EvalRecord rows (zero API calls, zero cost)
.\venv\Scripts\python.exe -m prismeval eval --cases outputs/cases_manifest.jsonl --models mock --log outputs/evaluation.jsonl --no-resume

# 2. Generate JSON, Markdown, and CSV reports
.\venv\Scripts\python.exe -m prismeval report --log outputs/evaluation.jsonl --output outputs/reports

# 3. Inspect records in terminal
.\venv\Scripts\python.exe -m prismeval inspect --log outputs/evaluation.jsonl --model mock/perfect-oracle --condition real --limit 20

# 4. Launch Streamlit Inspector Dashboard
.\venv\Scripts\python.exe -m streamlit run dashboard/app.py
```
*(Note: Use `.\venv\Scripts\python.exe -m prismeval` rather than `.\venv\Scripts\prismeval.exe`, which may be blocked by Windows Application Control. Similarly, if Application Control blocks local `venv` `pandas` `.pyd` DLLs in interactive Streamlit, launch Streamlit using a system Python environment with dependencies installed.)*

---

## 5. Future Authorized Live VLM Evaluation (Not Run by Default)

1. Check safe credential presence (prints booleans only, never secret values):
   ```powershell
   .\venv\Scripts\python.exe -c "from factory.preflight import run_live_eval_preflight; print(run_live_eval_preflight())"
   ```
2. Set required environment variables in your shell (never commit `.env` files):
   - `OPENAI_API_KEY` (for `openai/gpt-4o`)
   - `ANTHROPIC_API_KEY` (for `anthropic/claude-3-7-sonnet-latest`)
   - `GEMINI_API_KEY` or `GOOGLE_API_KEY` (for `gemini/gemini-2.5-flash`)
3. Only with explicit authorization and budget approval, run:
   ```powershell
   .\venv\Scripts\python.exe -m prismeval eval --cases outputs/cases_manifest.jsonl --models live --log outputs/evaluation_live.jsonl
   ```
