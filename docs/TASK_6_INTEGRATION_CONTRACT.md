# Proposed Task 6 Integration Contract: Reporter, CLI & Inspector UI

> **STATUS: PROPOSED / REQUIRES TEAMMATE AGREEMENT.**  
> Task 6 (`Reporter, CLI and Inspector UI`) is not yet present in `main` (`486ac4e`) or `feat/ai-evaluator` (`d8ab595`). This document records proposed workspace conventions so Tasks 2–5 and Task 7 align cleanly with Task 6.

---

## 1. Proposed CLI & Package Entrypoint

- **Module invocation:** `python -m prismeval` (requires a `prismeval/` thin package or `factory/__main__.py` + console script mapping in `pyproject.toml`; to be agreed with Task 6).
- **Proposed Subcommands:**
  - `python -m prismeval generate` — Runs Tasks 1–5 to generate `outputs/cases_manifest.jsonl`, `outputs/images/`, `outputs/metadata/`, and `outputs/oracle/`.
  - `python -m prismeval eval` — Runs `factory.evaluator.Evaluator` (defaulting to keyless mocks unless `--live` and explicit authorization are provided) writing to `outputs/logs/`.
  - `python -m prismeval report` — Runs Task 6 reporter over `outputs/logs/` + `outputs/cases_manifest.jsonl`, writing to `outputs/reports/`.
  - `python -m prismeval inspect` — Launches Task 6 Streamlit Inspector UI over `outputs/`.
  - `python -m prismeval preflight` — Runs safe credential-presence & dependency checks (`factory.preflight`) with zero network calls.

---

## 2. Proposed `outputs/` Directory Layout

Note: `.gitignore` explicitly instructs `# keep outputs/ committed per PrismEval spec`.

| Artifact Type | Proposed Path | Format & Producer |
|---|---|---|
| **Task Manifest** | `outputs/cases_manifest.jsonl` | JSONL, one `EvalCase.model_dump_json()` per line (`factory.eval_schemas.EvalCase`). Produced by Task 5 pipeline. |
| **Rendered Images** | `outputs/images/<task_id>_<condition>.png` | Deterministic PNGs (`real`, `blank`, `mismatched`, `twin`). Produced by Task 3 / Task 5. `EvalCase.image_path` stores portable POSIX relative path (`outputs/images/...png`). |
| **Evaluation Logs** | `outputs/logs/<run_name>.jsonl` | Append-only JSONL of `EvalRecord.model_dump_json()` produced by `Evaluator.run_evaluation()`. |
| **Pixel Oracle & Guardrail Audits** | `outputs/oracle/oracle_report.jsonl` (or `.json`) | Per-case Task 4 pixel-route verification & geometric guardrail results (`GuardrailReport`). |
| **Evaluation Reports** | `outputs/reports/<run_name>_summary.json`, `<run_name>_report.md` | Aggregated `RunSummary` JSON + Markdown/chart artifacts produced by Task 6 Reporter. |
| **Render & Generation Metadata** | `outputs/metadata/<task_id>_<condition>.json` (or `scene_metadata.jsonl`) | `SceneGraph` + `RenderMetadata` (bounding boxes, swatch colors, counterfactual diff summary) for Task 4 verification and Task 6 Inspector UI overlays. |

---

## 3. Data Contracts Already Frozen in `factory/eval_schemas.py`

Task 6 Reporter and Inspector UI can rely directly on these existing Pydantic v2 models:
- `EvalCase` (manifest rows)
- `EvalRecord` (JSONL log rows)
- `RunSummary` (aggregated metrics from `factory.grader.summarize_model_records`)
- `AxisId`, `DifficultyTier`, `EvalCondition`, `AnswerType`, `DistractorCause`, `FailureType`

---

## 4. Alignment Questions for Task 6 Contributor
1. Do you agree to `python -m prismeval` as the primary CLI entrypoint (and if so, do you prefer a `prismeval/__main__.py` wrapper calling `factory.cli:main`)?
2. Confirm the exact manifest path (`outputs/cases_manifest.jsonl`) and whether Inspector UI expects repo-relative POSIX `image_path` strings resolved against the repository root.
3. Confirm whether Task 6 Reporter will read `outputs/logs/*.jsonl` + `outputs/cases_manifest.jsonl` directly or also consume a pre-saved `RunSummary` JSON file under `outputs/reports/`.
