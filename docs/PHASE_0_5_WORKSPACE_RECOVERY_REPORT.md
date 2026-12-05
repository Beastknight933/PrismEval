# PrismEval — Phase 0.5 Workspace Recovery Report

**Date:** 2026-12-04  
**Clean Cloned Repository:** `C:\Users\Drishaant Sarkar\Downloads\PrismEval`  
**Preserved Backup Workspace:** `C:\Users\Drishaant Sarkar\Downloads\PrismEval-feat-ai-evaluator\PrismEval-feat-ai-evaluator` (untouched)  
**Target Branch:** `feat/ai-evaluator`

---

## 1. Git Clone Status

- Cloned `https://github.com/palpriyadarshini-pixel/PrismEval.git` into a separate clean directory (`C:\Users\Drishaant Sarkar\Downloads\PrismEval`).
- Original extracted workspace (`C:\Users\Drishaant Sarkar\Downloads\PrismEval-feat-ai-evaluator\PrismEval-feat-ai-evaluator`) was preserved completely intact as a backup.
- Nothing was committed or pushed during this phase.

---

## 2. Branch & Remote Verification

- **Remote `origin` (fetch & push):** `https://github.com/palpriyadarshini-pixel/PrismEval.git`
- **Checked-out Branch:** `feat/ai-evaluator` tracking `origin/feat/ai-evaluator`
- **Remote Branches:**
  - `main` (`486ac4e` — *Initial commit*, contains `.gitattributes`, `requirements.txt`, and a tracked `.venv/` directory from Python 3.11)
  - `feat/ai-evaluator` (`d8ab595` — *Add PrismEval AI evaluation subsystem (schemas, normalizer, grader, evaluator, tests)*, adds `.gitignore`, `pyproject.toml`, `factory/*`, `tests/*`, updates `requirements.txt`)
- **Working Tree Status (`git status`):** Tracked files are completely clean. Only new Phase 0 / 0.5 deliverables (`docs/`, `factory/preflight.py`, `tests/test_preflight.py`) are untracked; `venv/` is properly ignored by `.gitignore`.

---

## 3. Extracted Workspace Comparison & Recovered Files

Comparison between `C:\Users\Drishaant Sarkar\Downloads\PrismEval-feat-ai-evaluator\PrismEval-feat-ai-evaluator` and the clean Git clone (`C:\Users\Drishaant Sarkar\Downloads\PrismEval`, branch `feat/ai-evaluator`):

- **12 tracked files in `feat/ai-evaluator`:**
  - `.gitattributes`, `.gitignore`, `pyproject.toml`, `requirements.txt`, `factory/__init__.py`, `factory/eval_schemas.py`, `factory/evaluator.py`, `factory/grader.py`, `factory/models_config.py`, `factory/normalizer.py`, `tests/test_evaluator.py`, `tests/test_normalizer.py`.
  - **Result:** All 12 files have **100% identical text content** (only LF vs CRLF line-ending differences on Windows checkout due to `.gitattributes` `* text=auto`; `requirements.txt` is UTF-16 LE with BOM `FF FE` and byte-for-byte identical). No remote work needed overwriting, and all evaluation-core files and tests are already present at `origin/feat/ai-evaluator` (`d8ab595`).
- **Files existing ONLY in the extracted workspace:**
  - `docs/IMPLEMENTATION_AUDIT.md` (created during Phase 0 on 2026-12-04 18:32:18).
  - **Action Taken:** Recovered into `C:\Users\Drishaant Sarkar\Downloads\PrismEval\docs\IMPLEMENTATION_AUDIT.md`.

---

## 4. Python Environment

- **`pyproject.toml` constraint:** `requires-python = ">=3.11"`.
- **Selected Python Version:** **Python 3.12.10** (`py -3.12`) — chosen for full binary wheel compatibility across pinned dependencies (`litellm==1.63.0`, `matplotlib==3.10.7`, `numpy==2.3.5`, `pydantic==2.14.4`, `psycopg-binary==3.3.9`).
- **Fresh Virtual Environment:** Created at `C:\Users\Drishaant Sarkar\Downloads\PrismEval\venv` (outside Git-tracked `.venv/` so tracked `.venv/` remains untouched and `git status` stays clean; `venv/` is ignored by `.gitignore`).

---

## 5. Dependency Status

### 5.1 Declared Dependency Conflict Found in `requirements.txt`
- Running `pip install -r requirements.txt` directly fails with `ResolutionImpossible`:
  - `requirements.txt` pins both `pillow==12.0.0` (line 31) and `streamlit==1.44.0` (line 36).
  - `streamlit==1.44.0` declares `pillow<12,>=7.1.0`.
- Also `requirements.txt` is encoded as UTF-16 LE with BOM (`0xFF 0xFE`), causing Git to classify it as binary (`Bin 1036 -> 1398 bytes` in `d8ab595`).
- Leaving `requirements.txt` untouched for now per Phase 0.5 scope; installed all exact pins from lines 1–35 of `requirements.txt` plus `streamlit>=1.44.0` (resolved to `streamlit==1.68.0`, which supports `pillow==12.0.0`).

### 5.2 Verified Installed Package Versions (`venv/`)
| Package | Installed Version | `requirements.txt` Pin | Import Verification |
|---|---|---|---|
| `litellm` | `1.63.0` | `1.63.0` | `import litellm` OK |
| `pydantic` | `2.14.4` | `2.14.4` | `import pydantic` OK |
| `pytest` | `9.0.1` | `9.0.1` | `import pytest` OK |
| `matplotlib` | `3.10.7` | `3.10.7` | `import matplotlib` OK |
| `Pillow` (`PIL`) | `12.0.0` | `12.0.0` | `import PIL` OK |
| `networkx` | `3.6` | `3.6` | `import networkx` OK |
| `numpy` | `2.3.5` | `2.3.5` | `import numpy` OK |
| `streamlit` | `1.68.0` | `1.44.0` (conflict) | `import streamlit` OK |

- Verified all existing package imports: `factory.eval_schemas`, `factory.normalizer`, `factory.grader`, `factory.evaluator`, `factory.models_config`.

---

## 6. Original 82-Test Baseline

- **Command:** `.\venv\Scripts\python.exe -m pytest tests/test_evaluator.py tests/test_normalizer.py -q`
- **Result:** **82 passed in 0.23s** (0 failed, 0 skipped, 0 existing evaluation logic files modified).
- **Extended Check (with safe preflight unit tests):** `.\venv\Scripts\python.exe -m pytest -v` -> **86 passed in 0.25s**.

---

## 7. Task 1 Integration Status

- **Observed Status:** **NOT PROVIDED / NOT IMPLEMENTED** on either `main` or `feat/ai-evaluator`.
  - Missing: `factory/scene_graph.py`, `factory/ground_truth.py`, `SceneGraph`, `solve_scene_graph()`, and example input/output.
  - Existing: `Distractor` and `DistractorCause` already exist in `factory/eval_schemas.py`.
- **Action Taken:** Created proposed discussion contract [TASK_1_INTEGRATION_CONTRACT.md](file:///C:/Users/Drishaant%20Sarkar/Downloads/PrismEval/docs/TASK_1_INTEGRATION_CONTRACT.md) (explicitly marked as **PROPOSED / NOT YET IMPLEMENTED**).

---

## 8. Task 6 Integration Status

- **Observed Status:** **NOT PROVIDED / NOT IMPLEMENTED** on either `main` or `feat/ai-evaluator`.
- **Action Taken:** Documented proposed coordination conventions in [TASK_6_INTEGRATION_CONTRACT.md](file:///C:/Users/Drishaant%20Sarkar/Downloads/PrismEval/docs/TASK_6_INTEGRATION_CONTRACT.md) for agreement with the Task 6 contributor:
  - CLI: `python -m prismeval`
  - Manifest: `outputs/cases_manifest.jsonl`
  - Directories: `outputs/images/`, `outputs/logs/`, `outputs/oracle/`, `outputs/reports/`, `outputs/metadata/`

---

## 9. Benchmark Configuration & Live Evaluation Safety

- **Benchmark Configuration:** Documented in [BENCHMARK_CONFIGURATION.md](file:///C:/Users/Drishaant%20Sarkar/Downloads/PrismEval/docs/BENCHMARK_CONFIGURATION.md):
  - Provisional target: **5 axes × 3 tiers × 12 base tasks = 180 base tasks** (`REAL`) + 180 `BLANK` + 180 `MISMATCHED` + 180 `TWIN` = **720 total `EvalCase` records**.
  - Axis definitions retrieved strictly from `factory/eval_schemas.py` (`AxisId`, `DistractorCause`, `FailureType`) and `tests/test_evaluator.py` (noting no separate prose technical spec file is present in the repo).
  - Base cases, controls, and counterfactual twins remain separately identifiable via `EvalCase.condition`, shared base `task_id` (`ax{axis}_t{tier}_{idx:03d}`), distinct image filenames, and distinct `scene_graph_hash` values.
- **Live Evaluation Safety:** Implemented zero-network, zero-cost validation in [preflight.py](file:///C:/Users/Drishaant%20Sarkar/Downloads/PrismEval/factory/preflight.py) and tested in [test_preflight.py](file:///C:/Users/Drishaant%20Sarkar/Downloads/PrismEval/tests/test_preflight.py):
  - Checks `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and `GEMINI_API_KEY`/`GOOGLE_API_KEY` solely via boolean presence (`bool(val and val.strip())`), never printing or exposing values.
  - Enforces `explicit_authorization=True` before any live run is permitted.
  - Current environment check result: `litellm_available=True`, `explicit_authorization=False`, `openai=False`, `anthropic=False`, `google=False`, `ready_for_live_eval=False`. Zero API calls were made.

---

## 10. Remaining Blockers Before Task 2 Implementation

1. **Task 1 Contract Sign-Off / Code Drop:** Confirm with the Task 1 teammate whether `factory/scene_graph.py` and `factory/ground_truth.py` exist on an unpushed/other branch or whether the proposed schema in `docs/TASK_1_INTEGRATION_CONTRACT.md` is approved as our shared interface.
2. **Task 6 Path & CLI Sign-Off:** Confirm with the Task 6 teammate the proposed `python -m prismeval` CLI and `outputs/` subdirectory conventions in `docs/TASK_6_INTEGRATION_CONTRACT.md`.
3. **External Prose Technical Specification (if any):** Because the repo has no `README.md` or design spec document, confirm exact task templates / difficulty scaling rules for Axes 1–5 if an external technical spec exists outside Git.
4. **Repo Hygiene (`requirements.txt` & tracked `.venv/`):** Agree on resolving the `pillow==12.0.0` vs `streamlit==1.44.0` conflict in `requirements.txt` (and UTF-16 -> UTF-8 encoding) and untracking the non-portable `.venv/` committed in `486ac4e` during Task 7 / repo cleanup.
