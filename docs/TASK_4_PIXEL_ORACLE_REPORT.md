# PrismEval — Task 4 Implementation Report: Independent Pixel Oracle

**Date:** 2026-12-04  
**Repository:** `C:\Users\Drishaant Sarkar\Downloads\PrismEval`  
**Branch:** `feat/ai-evaluator`  
**Status:** Implemented (`factory/oracle.py`), tested across valid & corrupted PNGs, and audited on the full 180-case Task 2+3 suite. Task 1 provisional status (`PROVISIONAL — TASK 1 INTEGRATION REQUIRED`, `benchmark_valid = False`) remains preserved.

---

## 1. Architecture

`factory/oracle.py` implements a deterministic, model-free `PixelOracle` using **Pillow** and **NumPy** (plus **NetworkX** for graph reachability) with zero VLM/LLM or evaluator calls:

1. **Pre-Validation (`_load_png_rgb`):**
   - Verifies PNG file readability, image dimensions `(width_px, height_px)`, manifest transform/element presence, and task identity alignment. Missing, corrupted, or dimension-mismatched artifacts return **`OracleOutcome.ERROR`** (`INVALID_IMAGE_OR_MANIFEST`).
   - Computes PNG SHA-256 (`sha256_matches_manifest`) and optionally enforces it via `OracleThresholds.enforce_manifest_sha256`.
2. **Coordinate & Geometry Checks (`_check_transforms`, `_check_geometry_and_labels`):**
   - Verifies non-degenerate `PanelTransform` scales (`y_scale < 0`), round-trip precision (`<= 1e-4`), and consistency against `axes_bbox_px`.
   - Checks canvas clipping (`ELEMENT_CLIPPED`), label overlap (`LABEL_OVERLAP` across titles, legend labels, edge labels, and nodes), and structural bbox collisions (`BBOX_COLLISION` across bars, nodes, and legend boxes).
3. **Chart Verifier — Axes 1–4 (`_verify_chart` & `_check_answer_margin_and_separation`):**
   - Samples actual PNG RGB pixels inside legend swatches (`ELEMENT_NOT_VISIBLE` / `COLOR_MISMATCH`).
   - Scans vertical pixel columns at bar centers via `PanelTransform` to recover actual rendered bar heights (`VALUE_MISMATCH`, `COLOR_MISMATCH`, `ELEMENT_NOT_VISIBLE`).
   - Samples circular pixel neighborhoods around plotted line/scatter marks to verify mark presence, color match, and pixel-derived data coordinates.
   - Enforces minimum marker separation and the **Answer-Margin Rule**: answer separation must exceed both `3 × configured tolerance` (for numeric tasks / non-zero `abs_tol`) and `4 pixels` (`ANSWER_MARGIN_VIOLATION`).
4. **Directed-Graph Verifier — Axis 5 (`_verify_directed_graph`):**
   - Detects node border rings (`#2E7D32` start, `#222222` standard) in actual PNG RGB neighborhoods (`MISSING_NODE`).
   - Scans candidate smooth Bezier corridors between node centers for expected edge colors (`#D62728` negated, `#1F77B4` standard) (`MISSING_EDGE`).
   - Constructs a `networkx.DiGraph` strictly from **pixel-detected nodes and pixel-detected edges** and verifies a simple path of `target_hops` exists from `start_node` (`GRAPH_DISCONNECTED`).
5. **Outcomes & Telemetry (`OracleBatchReport`):**
   - Every case resolves explicitly to `PASS`, `REJECT`, or `ERROR` with machine-readable `RejectionReason` diagnostics.
   - `summarize_oracle_results` aggregates `reject_rate` and `mismatch_rate` globally, by `AxisId`, by `DifficultyTier`, and by `(Axis, Tier)` cell.

---

## 2. Configurable Thresholds (`OracleThresholds`)

| Parameter | Default | Meaning |
|---|---:|---|
| `canvas_margin_px` | `4.0` | Allowed stroke overhang beyond `[0, width] × [0, height]` before `ELEMENT_CLIPPED` |
| `color_tolerance_rgb` | `55.0` | Euclidean RGB tolerance for anti-aliased marks/edges |
| `min_element_pixels` | `2` | Minimum foreground/color-matched pixels per chart element |
| `max_bbox_iou_collision` | `0.05` | Maximum IoU for bars, nodes, and legend-vs-axes collisions |
| `max_label_overlap_iou` | `0.02` | Maximum IoU among titles, legend labels, edge labels, and nodes |
| `min_marker_separation_px` | `3.0` | Minimum pixel separation between target marker and competitors |
| `transform_roundtrip_tol_px` | `0.5` | Maximum pixel-to-data round-trip error |
| `axes_bbox_consistency_tol_px` | `3.0` | Maximum corner error between `PanelTransform` and `axes_bbox_px` |
| `bar_value_tol_px` | `6.0` | Maximum vertical pixel discrepancy on bar height recovery |
| `answer_margin_tol_multiplier` | `3.0` | Minimum multiplier over configured tolerance (`3 × tol`) |
| `answer_margin_min_px` | `4.0` | Minimum answer separation in pixels (`> 4.0 px`) |
| `graph_edge_corridor_half_width_px` | `7` | Half-width of Bezier corridor scanned for graph edges |
| `graph_edge_min_coverage` | `0.25` | Minimum arc sample coverage for `MISSING_EDGE` check |
| `enforce_manifest_sha256` | `False` | Optional strict SHA-256 lock (`True` returns `ERROR` on tampered PNGs) |

---

## 3. Actual Rejection & Mismatch Telemetry Across 180 Generated Tasks

Evaluated across all `5 axes × 3 tiers × 12 base tasks = 180` rendered PNGs (`DEFAULT_BASE_SEED = 20261204`):

- **Overall:** `121 PASS`, `59 REJECT`, `0 ERROR` (`reject_rate = 0.3278`, `mismatch_rate = 0.0167`)
- **Rejection Reasons:**
  - `answer_margin_violation`: **57** (cases where stochastic Task 2 values placed competing series/peaks/thresholds within `<= 3×tol` or `<= 4px`)
  - `color_mismatch`: **3** (`ax1_t3_003`, `ax1_t3_009`, `ax1_t3_010`, where overlapping Axis 1 Tier 3 curves occluded an earlier marker)
  - `line_marker_separation_too_small`: **2** (Axis 3 dense grid target points within `<= 3px` of another series)

### Breakdown by Axis & Tier

| Axis | Total | Pass | Reject | Error | Reject Rate | Mismatch Rate |
|---|---:|---:|---:|---:|---:|---:|
| `1: COUNTER_PRIOR_LEGEND` | 36 | 21 | 15 | 0 | `0.4167` | `0.0833` |
| `2: MULTI_PANEL_CROSS_REF` | 36 | 27 | 9 | 0 | `0.2500` | `0.0000` |
| `3: DENSE_OVERLAP_GRID` | 36 | 16 | 20 | 0 | `0.5556` | `0.0000` |
| `4: NON_TEXTUAL_INFERENCE` | 36 | 21 | 15 | 0 | `0.4167` | `0.0000` |
| `5: DIRECTED_GRAPH_TRACING` | 36 | 36 | 0 | 0 | `0.0000` | `0.0000` |

| Tier | Total | Pass | Reject | Error | Reject Rate | Mismatch Rate |
|---|---:|---:|---:|---:|---:|---:|
| `1: TIER_1` | 60 | 48 | 12 | 0 | `0.2000` | `0.0000` |
| `2: TIER_2` | 60 | 37 | 23 | 0 | `0.3833` | `0.0000` |
| `3: TIER_3` | 60 | 36 | 24 | 0 | `0.4000` | `0.0500` |

*(Every one of the 15 `(Axis, Tier)` cells produced multiple passing tasks; rejection filtering in downstream Task 5 / pipeline will enforce that only `PASS` tasks enter verified manifests or regenerate rejected seeds.)*

---

## 4. Documented Compatibility Fix in Task 3

During Task 4's initial 180-task audit, `33/36` Axis 5 directed-graph diagrams failed `LABEL_OVERLAP` because Task 3 placed all edge condition pills blindly at `t = 0.5` along Bezier midpoints.
- **Compatibility Fix (`factory/renderer.py` `_render_directed_graph_figure`):** Added deterministic `(rad, t)` candidate scoring over `t ∈ {0.5, 0.36, 0.64, 0.28, 0.72}` and curvature signs so edge pills avoid node circles and previously placed edge pills. Re-running the audit reduced Axis 5 `LABEL_OVERLAP` rejections from `33/36` to `0/36` without relaxing any oracle threshold.

---

## 5. Limitations

1. **Provisional Ground Truth:** Passing Task 4 confirms visual legibility, pixel-to-spec consistency, and answer-margin separation only; Task 1 (`solve_scene_graph()`) is still required before marking `benchmark_valid = True`.
2. **Chart-Type Scope:** Pixel-height recovery covers grouped `"bar"` charts and point-neighborhood color verification covers `"line"`/`"scatter"` charts; `"heatmap"` is not yet generated or verified.
3. **Dense Line Occlusion:** On dense Tier 3 line charts, later-drawn lines crossing directly through an earlier series' marker can trigger `COLOR_MISMATCH` in that marker's local patch (observed on 3/36 Axis 1 cases).

---

## 6. Files Changed & Test Results

- **Added:** `factory/oracle.py`, `tests/test_oracle.py`, `docs/TASK_4_PIXEL_ORACLE_REPORT.md`
- **Compatibility Update:** `factory/renderer.py` (Axis 5 deterministic edge-label collision avoidance)
- **Untouched:** `factory/eval_schemas.py`, `factory/evaluator.py`, `factory/grader.py`, `factory/normalizer.py`, `factory/models_config.py`, `factory/task1_adapter.py`, `factory/variation_engine.py`, `tests/test_evaluator.py`, `tests/test_normalizer.py`. Nothing committed or pushed.
- **Full Test Suite (`.\venv\Scripts\python.exe -m pytest -v`):** **163 passed in 10.43s** (82 original + 4 preflight + 33 Task 2 + 22 Task 3 + 22 Task 4 tests).
