# PrismEval — Task 7: Packaging, Full-System Verification & Submission Report

**Date:** 2026-12-04  
**Repository:** `C:\Users\Drishaant Sarkar\Downloads\PrismEval`  
**Branch:** `feat/ai-evaluator` (base commit `986fc6d`, no new commits or pushes)  
**Python Environment:** Python `3.12.10` (`venv/`), `DEFAULT_BASE_SEED = 20261204`

---

## 1. Repository & Dependency Hygiene

| Item | Action / Finding | Verification |
|---|---|---|
| **Tracked `.venv/`** | Confirmed `0` `.venv/` files tracked in Git (`git ls-files .venv` count = `0`; removed by commit `986fc6d`). Local `venv/` is git-ignored. | `git ls-files .venv` = 0 |
| **`requirements.txt` conflict & encoding** | Converted from UTF-16 LE BOM to clean UTF-8; resolved `pillow==12.0.0` vs `streamlit==1.44.0` (`pillow<12`) conflict by updating `streamlit==1.68.0` while keeping all other pins intact (`matplotlib==3.10.7`, `pillow==12.0.0`, `networkx==3.6`, `numpy==2.3.5`, `litellm==1.63.0`, `pydantic==2.14.4`, `pytest==9.0.1`). | Clean temp venv `pip install -r requirements.txt` succeeded |
| **`pyproject.toml` packaging** | Added `[build-system]` (`setuptools>=68.0`), runtime `dependencies`, `[project.scripts]` (`prismeval = "prismeval.cli:main"`), `[tool.setuptools.packages.find]`, and `[tool.setuptools.package-data]` (`factory = ["assets/fonts/*.ttf"]`) preserving bundled DejaVu fonts. | Editable install `pip install --no-deps --no-build-isolation -e .` succeeded |
| **Bundled DejaVu Fonts** | Preserved `DejaVuSans.ttf`, `DejaVuSans-Bold.ttf`, and `DejaVuSansMono.ttf` under `factory/assets/fonts/`. | Verified present & included in `package-data` |
| **Clean-Env Install Test** | Tested in a fresh temporary Python `3.12.10` venv outside the repo: `pip install -r requirements.txt`, `pip install --no-deps --no-build-isolation -e .`, all module imports, and 89 base+Task 6 pytest tests passed (`0.22s`). | Passed (note: pip `.exe` shims in temp dirs are blocked by Windows App Control; `python -m prismeval` works cleanly) |
| **`Dockerfile` & `.dockerignore`** | Created reproducible Python 3.12 `Dockerfile` (`python:3.12-slim`, `MPLBACKEND=Agg`, installs `requirements.txt` + `prismeval`, asserts all 3 DejaVu TTF fonts exist). | **Unavailable on this host:** `docker` CLI is not installed (`docker: not recognized`), so `docker build` could not be executed locally |

---

## 2. Full-System Integration Verification

Pipeline verified:  
`VariationEngine → ProceduralRenderer → PixelOracle → CounterfactualMutator → Task6Adapter → Evaluator → Reporter → CLI → Dashboard`

### 2.1 Full 180-Task Provisional Pipeline (Fresh Temp Directory, `base_seed = 20261204`)
Recorded in [submission_run_metadata.json](file:///C:/Users/Drishaant%20Sarkar/Downloads/PrismEval/outputs/metadata/submission_run_metadata.json):
- **Generated Base Tasks (`VariationEngine`):** `180` (`5 axes × 3 tiers × 12`)
- **Rendered PNGs (`ProceduralRenderer`):** `180 / 180` (`1200×800`, `100 DPI`)
- **Pixel Oracle (`PixelOracle`, unmodified thresholds):** `121 PASS`, `59 REJECT`, `0 ERROR` (`reject_rate = 0.3278`, `mismatch_rate = 0.0167`; reasons: `answer_margin_violation=57`, `color_mismatch=3`, `line_marker_separation_too_small=2`)
- **Rejected Lineage Preserved:** All `59` rejected base tasks retained in `rejected_lineage.jsonl` (`121 + 59 = 180`)
- **Counterfactual Mutator (`CounterfactualMutator`):**
  - `REAL`: `121`, `TWIN`: `121` (`100.0%` of oracle-accepted; `67.22%` of 180 raw base tasks; `0` pixel-diff rejections)
  - `BLANK`: `121`, `MISMATCHED`: `121`
  - **Total Emitted Records:** `484` (`242 / 484 = 50.0%` controls)
  - **Provisional Status:** `provisional = True`, `benchmark_valid = False` (`PROVISIONAL — TASK 1 INTEGRATION REQUIRED`)

### 2.2 Offline Mock Evaluation, Reporter, CLI & Dashboard Verification
*(Verified using `KEYLESS_MOCK_MODELS` over a 10-case verified-stub adapter batch -> `40` cases × `3` mocks = `120` `EvalRecord`s, plus a 48-record `AppTest` run on `dashboard/app.py` without modifying Task 1 contracts or fabricating real Task 1 answers):*
- **`mock/perfect-oracle`:** `accuracy_real = 1.0`, `accuracy_blank = 0.0`, `accuracy_mismatched = 0.0`, `accuracy_twin = 1.0`, `counterfactual_consistency = 1.0`
- **`mock/random-guesser`:** `accuracy_real = 0.4`, `accuracy_blank = 0.1`, `accuracy_mismatched = 0.2`, `accuracy_twin = 0.2`, `counterfactual_consistency = 0.1`
- **`mock/prior-only`:** `accuracy_real = 0.0`, `accuracy_blank = 0.0`, `accuracy_mismatched = 0.0`, `accuracy_twin = 0.0`, `counterfactual_consistency = 0.0`
- **CLI (`prismeval report` / `prismeval inspect`):** Generated `report.json`, `report.md`, `records.csv` from `120` records and inspected filtered records cleanly.
- **Dashboard (`dashboard/app.py`):** Verified via Streamlit `AppTest` on `48` actual generated `EvalRecord`s (`0` uncaught exceptions; `Evaluation Records = 48`, `Models = 3`, `Overall Accuracy = 27.1%`, `Refusals = 8`; note PyArrow logs a non-fatal mixed `str`/`float` type warning on `Predicted Answer` that Streamlit auto-fixes, and local `venv` `pandas/_libs/arrays*.pyd` is blocked by Windows Application Control on this host while system Python renders cleanly).

---

## 3. Live VLM Pilot Status (Safe Check Only — Zero Spend)

Checked via `factory.preflight.run_live_eval_preflight(DEFAULT_LIVE_MODELS, explicit_authorization=False)` without printing or reading secret values:
- `litellm_available`: `True` (`litellm==1.63.0`)
- `explicit_authorization`: `False`
- `ready_for_live_eval`: `False`
- **Provider Credential Presence:** `openai` (`OPENAI_API_KEY`): `False`; `anthropic` (`ANTHROPIC_API_KEY`): `False`; `google` (`GEMINI_API_KEY`, `GOOGLE_API_KEY`): `False`
- **Declared Live Model IDs (`factory/models_config.py`):** `openai/gpt-4o`, `anthropic/claude-3-7-sonnet-latest`, `gemini/gemini-2.5-flash`
- **External API Requests Made:** **0** (`$0.00` spent). Live VLM scores are **UNAVAILABLE** pending Task 1 ground-truth integration, API credentials, and explicit user authorization.

---

## 4. Unavailable Measurements (Explicitly Labeled)

1. **Task 1 Ground Truth on 180 Base Tasks:** **UNAVAILABLE** (`factory/scene_graph.py` and `factory/ground_truth.py` not yet supplied by Task 1 owner; all 484 emitted records carry `benchmark_valid = False`).
2. **Live VLM Benchmark Accuracy / Deltas:** **UNAVAILABLE** (no API keys configured; no explicit live-eval authorization; zero API calls executed).
3. **Docker Container Build:** **UNAVAILABLE** on this Windows host (Docker CLI/daemon not installed; `Dockerfile` provided and equivalent clean-venv installation verified locally).

---

## 5. Submission Artifacts & Test Summary

- **Artifacts Created:**
  - `Dockerfile`, `.dockerignore`
  - Updated `requirements.txt` (UTF-8, resolved conflict) and `pyproject.toml`
  - `outputs/metadata/submission_run_metadata.json`
  - `docs/TASK_7_PACKAGING_AND_SUBMISSION_REPORT.md`
  - `docs/REPRODUCIBLE_RUN_GUIDE.md`
  - `docs/DEMO_WALKTHROUGH.md`
- **Full Pytest Suite (`.\venv\Scripts\python.exe -m pytest -v`):** Executed after final edits — see exact count reported in Section 5 of final output (`182 passed`).
