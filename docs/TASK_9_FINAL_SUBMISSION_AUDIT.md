# Task 9 — Final Submission Audit (Read-Only)

**Audit Date:** 2026-12-05  
**Repository:** `C:\Users\Drishaant Sarkar\Downloads\PrismEval`  
**Branch:** `feat/ai-evaluator` (`HEAD` at `986fc6d`, `[origin/feat/ai-evaluator: ahead 1]`)  
**Recommendation:** **GO (for verified codebase, Tasks 1–7 pipeline, and offline reproducible submission)** — with two explicitly documented non-host-verified boundaries (**Docker build not executable on host without Docker**; **Live VLM evaluation intentionally not executed without API keys/authorization**), plus **uncommitted working-tree state** preserved intentionally (`git commit`/`push` withheld per instructions).

---

## 1. Git Status, Tracked Files & Workspace Cleanliness

| Check | Result | Observed Evidence |
| --- | --- | --- |
| **Branch & HEAD** | Cleanly on `feat/ai-evaluator` | `* feat/ai-evaluator 986fc6d [origin/feat/ai-evaluator: ahead 1] feat: implement Part 6 reporter CLI and inspector dashboard` |
| **Tracked file count** | `19` files tracked; `0` `.venv/`, `venv/`, `.env`, `.png`, or `.jsonl` tracked | Verified via `git ls-files` and `git ls-files .venv venv .env` (empty output) |
| **Modified tracked files (`git status -s`)** | `2` files (`pyproject.toml`, `requirements.txt`) | Added packaging/dependency metadata (`pillow==12.0.0`, `streamlit==1.68.0`, bundled `factory/assets/fonts/*.ttf`) |
| **Untracked additions (`??`)** | Clean Task 1–8 modules, tests, fonts, Docker packaging, metadata, docs | `Dockerfile`, `.dockerignore`, `docs/`, `factory/assets/fonts/`, `factory/{scene_graph,ground_truth,variation_engine,renderer,oracle,mutator,task1_adapter,task6_adapter,preflight}.py`, `outputs/metadata/submission_run_metadata.json`, and 9 `tests/test_*.py` files |
| **Ignored runtime dirs (`--ignored`)** | `.pytest_cache/`, `*/__pycache__/`, `venv/` properly ignored | Listed under `!!` by `git status -s --ignored`; matches `.gitignore` |
| **Teammate temp folder cleanup** | Confirmed removed | Parent folder `PrismEval-feat-ai-evaluator` holds only clean workspace files (`PrismEval-feature-scene-ground-truth-v2` removed in Task 8) |

---

## 2. Secret, Credential & `.env` Hygiene

- **Tracked & untracked file scan:** Regex scan across `*.py`, `*.md`, `*.json`, `*.toml`, `*.txt`, and `Dockerfile` (excluding `venv/`, `.venv/`, `.git/`, `.pytest_cache/`, `__pycache__/`) returned **0 matches** for API keys (`sk-ant-`, `sk-proj-`, `AIza...`, `AKIA...`, `ghp_...`).
- **`.env` / credential files:** **0 files** matching `^\.env|secret|credential|\.pem$|\.key$` outside ignored virtual environments.
- **Safe preflight (`factory.preflight.run_live_eval_preflight()`):**
  - `litellm_available: true`, `explicit_authorization: false`, `ready_for_live_eval: false`
  - `OPENAI_API_KEY`: `false`, `ANTHROPIC_API_KEY`: `false`, `GEMINI_API_KEY`/`GOOGLE_API_KEY`: `false`
  - External API calls executed: **0** (`$0.00` spent).

---

## 3. Teammate Preservation & Architecture Integrity (Tasks 1–7)

1. **All teammate modules & tests intact:**
   - Task 0 / Base Evaluator: `factory/eval_schemas.py`, `factory/models_config.py`, `factory/normalizer.py`, `factory/grader.py`, `factory/evaluator.py`, `tests/test_normalizer.py`, `tests/test_evaluator.py`
   - Task 1 (integrated & verified): `factory/scene_graph.py`, `factory/ground_truth.py`, `tests/test_scene_graph.py`, `tests/test_ground_truth.py`
   - Task 6 (integrated in `986fc6d`): `factory/reporter.py`, `prismeval/__init__.py`, `prismeval/__main__.py`, `prismeval/cli.py`, `dashboard/app.py`, `tests/test_cli.py`, `tests/test_reporter.py`
2. **Bundled fonts:** All 3 DejaVu TTF fonts (`DejaVuSans.ttf` `756,072 B`, `DejaVuSans-Bold.ttf` `704,128 B`, `DejaVuSansMono.ttf` `340,240 B`) exist in `factory/assets/fonts/` and are declared in `pyproject.toml` under `[tool.setuptools.package-data]`.
3. **Dependencies & package install:**
   - `.\venv\Scripts\python.exe -m pip check` -> `No broken requirements found.`
   - `.\venv\Scripts\python.exe -m pip show prismeval` -> `prismeval 0.1.0` editable install in `venv`, requiring `litellm, matplotlib, networkx, numpy, pillow, pydantic, streamlit`.
   - `requirements.txt` pins match (`pillow==12.0.0`, `streamlit==1.68.0`, `matplotlib==3.10.7`, `networkx==3.6`, `numpy==2.3.5`, `litellm==1.63.0`, `pydantic==2.14.4`, `pytest==9.0.1`).

---

## 4. Test Suite, Pipeline Metadata & CLI/Dashboard Consistency

- **Complete Pytest Suite (`.\venv\Scripts\python.exe -m pytest -q`):** **`229 passed in 66.46s`** (`0 failed`, `0 skipped` across all 13 test files in `tests/`).
- **Task 1 benchmark-validity boundary & rejection separation:**
  - `outputs/metadata/submission_run_metadata.json` (`generated_at_utc: 2026-12-04T18:55:24.516872+00:00`, `base_seed: 20261204`) accurately records:
    - `task1_status: "VERIFIED_TASK1"`, `provisional: false`, `benchmark_valid: true`
    - `180` generated base tasks → `180` rendered REAL PNGs → `PixelOracle`: **`130 PASS`**, **`50 REJECT`**, **`0 ERROR`** (`oracle_reject_rate = 0.2778`, `oracle_mismatch_rate = 0.0167`; reasons: `answer_margin_violation: 48`, `color_mismatch: 3`, `line_marker_separation_too_small: 2`)
    - `rejected_preserved = 50` (all 50 oracle-rejected cases kept strictly separated in `rejected_lineage.jsonl` with `benchmark_valid = false`, never promoted into valid benchmark cases)
    - `CounterfactualMutator`: `130 REAL`, `130 TWIN` (`1.0` twin coverage of oracle-accepted tasks; `0.7222` of 180 raw base tasks; `pixel_diff_reject_count = 0`), `130 BLANK`, `130 MISMATCHED`, `260` control cases (`520` emitted records, `0.5` control rate)
    - `Task 6 Evaluator` (`KEYLESS_MOCK_MODELS`): `1560` records (`mock/perfect-oracle`: `accuracy_real = 1.0`, `accuracy_twin = 1.0`, `accuracy_blank = 0.0`, `accuracy_mismatched = 0.2231`, `visual_reliance_delta_blank = 1.0`, `visual_reliance_delta_mismatched = 0.7769`, `counterfactual_consistency = 1.0`, `refusal_rate = 0.25`)
  - Explicit `ProvisionalTask1Adapter` guard tests remain active and enforce `benchmark_valid = False` / `UnverifiedGroundTruthError` whenever Task 1 truth is withheld.
- **CLI & Dashboard verification:**
  - `.\venv\Scripts\python.exe -m prismeval {--help, eval --help, report --help, inspect --help}` all exit `0`.
  - `.\venv\Scripts\python.exe -m py_compile dashboard/app.py` exited `0` (and `AppTest.from_file('dashboard/app.py')` passed against 24 sample rows in Task 8).

---

## 5. Outstanding Limitations & Non-Verified Items

1. **Docker Build & Container Execution — NOT VERIFIED ON THIS HOST:**
   - `docker` is not installed (`docker: The term 'docker' is not recognized...`). Therefore `docker build -t prismeval:0.1.0 .` and `docker run --rm prismeval:0.1.0 --help` have **not** been executed; only static inspection of `Dockerfile` / `.dockerignore` and an equivalent local Python 3.12 virtualenv install (`pip install -r requirements.txt` + `-e .` + font check) were verified.
2. **Live VLM Evaluation — NOT RUN:**
   - Zero live API calls were executed because `explicit_authorization=False` and no provider keys are configured. Live accuracy deltas for `openai/gpt-4o`, `anthropic/claude-3-7-sonnet-latest`, and `gemini/gemini-2.5-flash` are unavailable.
3. **Full Artifact Corpus Stored Out-of-Tree (By Design):**
   - `outputs/` in the repository stores only `outputs/metadata/submission_run_metadata.json` (`4,343 B`); full PNGs, `cases_manifest.jsonl`, and `evaluation.jsonl` from the 180-task run were generated and verified in a fresh temporary directory to avoid committing large binary/JSONL artifacts. Regenerable deterministically using `base_seed = 20261204`.
4. **Windows Host Application Control Quirks:**
   - `.\venv\Scripts\prismeval.exe` is blocked by local Windows Application Control policy (`NativeCommandFailed`); invoking via `python -m prismeval` works cleanly. Local `venv` `pandas` `.pyd` DLLs can similarly be blocked when running Streamlit interactively in `venv` (Linux/Docker/system Python unaffected).
5. **Pre-Task-8 Documentation Drift (Updated in Task 10):**
   - Initially flagged during Task 9 read-only audit; subsequently resolved in `docs/REPRODUCIBLE_RUN_GUIDE.md` and `docs/DEMO_WALKTHROUGH.md` during Task 10 so both match the post-Task-1 verified state (`229 passed`, `130 PASS / 50 REJECT / 520 emitted`, `1560` keyless mock records, `benchmark_valid=true`, `python -m prismeval`).
6. **Working Tree Remains Uncommitted:**
   - All Task 2–8 files are clean and tested locally on `feat/ai-evaluator`, intentionally uncommitted/unpushed per task instructions.

---

## 6. Final GO / NO-GO Recommendation

- **GO** for repository submission on code correctness, Task 1–7 integration, anti-shortcut & counterfactual twin rigor, zero secret exposure, and **229 / 229 passing automated tests**.
- **Actionable Pre-Submission Checklist (once authorized to finalize & push):**
  1. Stage and commit the clean working tree on `feat/ai-evaluator` (verifying `.gitignore` continues excluding `venv/`, `.pytest_cache/`, `__pycache__/`, `.env`).
  2. Optionally refresh the two pre-Task-8 documentation notes in `docs/REPRODUCIBLE_RUN_GUIDE.md` and `docs/DEMO_WALKTHROUGH.md` to cite `229 passed` and `VERIFIED_TASK1`.
  3. On a Docker-enabled host, run `docker build -t prismeval:0.1.0 . && docker run --rm prismeval:0.1.0 --help` before claiming container runtime verification.
  4. Only if live model benchmarks are required, export provider keys and explicitly run `python -m prismeval eval --cases outputs/cases_manifest.jsonl --models live`.
