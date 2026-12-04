"""Comprehensive tests for Task 4 (Independent Pixel Oracle)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from factory.eval_schemas import AxisId, DifficultyTier
from factory.oracle import (
    OracleOutcome,
    OracleThresholds,
    PixelOracle,
    RejectionReason,
)
from factory.renderer import ProceduralRenderer
from factory.task1_adapter import VERIFIED_BANNER
from factory.variation_engine import ALL_AXES, ALL_TIERS, VariationEngine, VariationEngineConfig

# First clean passing index per (AxisId, DifficultyTier) cell under DEFAULT_BASE_SEED.
_CLEAN_INDEX_BY_CELL: dict[tuple[AxisId, DifficultyTier], int] = {
    (AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_1): 4,
    (AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_2): 2,
    (AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_3): 2,
    (AxisId.MULTI_PANEL_CROSS_REF, DifficultyTier.TIER_1): 2,
    (AxisId.MULTI_PANEL_CROSS_REF, DifficultyTier.TIER_2): 1,
    (AxisId.MULTI_PANEL_CROSS_REF, DifficultyTier.TIER_3): 1,
    (AxisId.DENSE_OVERLAP_GRID, DifficultyTier.TIER_1): 1,
    (AxisId.DENSE_OVERLAP_GRID, DifficultyTier.TIER_2): 2,
    (AxisId.DENSE_OVERLAP_GRID, DifficultyTier.TIER_3): 3,
    (AxisId.NON_TEXTUAL_INFERENCE, DifficultyTier.TIER_1): 1,
    (AxisId.NON_TEXTUAL_INFERENCE, DifficultyTier.TIER_2): 1,
    (AxisId.NON_TEXTUAL_INFERENCE, DifficultyTier.TIER_3): 1,
    (AxisId.DIRECTED_GRAPH_TRACING, DifficultyTier.TIER_1): 1,
    (AxisId.DIRECTED_GRAPH_TRACING, DifficultyTier.TIER_2): 1,
    (AxisId.DIRECTED_GRAPH_TRACING, DifficultyTier.TIER_3): 1,
}


def _paint_rect(png_path: Path, x0: float, y0: float, x1: float, y1: float, rgb: tuple[int, int, int]) -> None:
    with Image.open(png_path) as im:
        canvas = im.convert("RGB")
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([int(x0), int(y0), int(x1), int(y1)], fill=rgb)
        canvas.save(png_path, format="PNG")


@pytest.mark.parametrize("axis", ALL_AXES)
@pytest.mark.parametrize("tier", ALL_TIERS)
def test_valid_pngs_pass_for_all_five_axes_and_three_tiers(
    tmp_path: Path, axis: AxisId, tier: DifficultyTier
):
    engine = VariationEngine()
    renderer = ProceduralRenderer()
    oracle = PixelOracle()

    idx = _CLEAN_INDEX_BY_CELL[(axis, tier)]
    spec = engine.generate_case(axis=axis, tier=tier, index=idx)
    png_path = tmp_path / f"{spec.task_id}_real.png"
    entry = renderer.render_task(spec, png_path)

    res = oracle.verify_case(entry, spec)
    assert res.outcome == OracleOutcome.PASS, f"{spec.task_id} rejected: {res.diagnostics}"
    assert res.rejection_reasons == []
    assert res.has_mismatch is False
    assert res.provisional is False
    assert res.benchmark_valid is True
    assert res.integration_status == VERIFIED_BANNER


def test_corrupted_chart_missing_mark_altered_color_and_value_mismatch(tmp_path: Path):
    engine = VariationEngine()
    renderer = ProceduralRenderer()
    oracle = PixelOracle()

    # Axis 4 bar chart (index=1 is bar)
    spec = engine.generate_case(AxisId.NON_TEXTUAL_INFERENCE, DifficultyTier.TIER_1, index=1)
    png_path = tmp_path / "bar.png"
    entry = renderer.render_task(spec, png_path)
    first_bar = next(el for el in entry.elements if el.kind == "bar")

    # 1. Missing mark (erase bar in PNG with white)
    missing_png = tmp_path / "missing_bar.png"
    missing_png.write_bytes(png_path.read_bytes())
    _paint_rect(
        missing_png,
        first_bar.bbox_px.x0 - 4,
        first_bar.bbox_px.y0 - 4,
        first_bar.bbox_px.x1 + 4,
        first_bar.bbox_px.y1 + 4,
        (255, 255, 255),
    )
    entry_missing = entry.model_copy(update={"image_path": str(missing_png)})
    res_missing = oracle.verify_case(entry_missing, spec)
    assert res_missing.outcome == OracleOutcome.REJECT
    assert RejectionReason.ELEMENT_NOT_VISIBLE in res_missing.rejection_reasons

    # 2. Altered color (recolor bar in PNG to magenta)
    color_png = tmp_path / "recolor_bar.png"
    color_png.write_bytes(png_path.read_bytes())
    _paint_rect(
        color_png,
        first_bar.bbox_px.x0 + 1,
        first_bar.bbox_px.y0 + 1,
        first_bar.bbox_px.x1 - 1,
        first_bar.bbox_px.y1 - 1,
        (255, 0, 255),
    )
    entry_color = entry.model_copy(update={"image_path": str(color_png)})
    res_color = oracle.verify_case(entry_color, spec)
    assert res_color.outcome == OracleOutcome.REJECT
    assert RejectionReason.COLOR_MISMATCH in res_color.rejection_reasons
    assert res_color.has_mismatch is True

    # 3. Value mismatch (shorten bar top by 30 pixels while preserving lower part)
    short_png = tmp_path / "short_bar.png"
    short_png.write_bytes(png_path.read_bytes())
    _paint_rect(
        short_png,
        first_bar.bbox_px.x0 - 2,
        first_bar.bbox_px.y0 - 2,
        first_bar.bbox_px.x1 + 2,
        first_bar.bbox_px.y0 + 30,
        (255, 255, 255),
    )
    entry_short = entry.model_copy(update={"image_path": str(short_png)})
    res_short = oracle.verify_case(entry_short, spec)
    assert res_short.outcome == OracleOutcome.REJECT
    assert RejectionReason.VALUE_MISMATCH in res_short.rejection_reasons
    assert res_short.has_mismatch is True


def test_corrupted_graph_missing_edge_and_shifted_or_missing_node(tmp_path: Path):
    engine = VariationEngine()
    renderer = ProceduralRenderer()
    oracle = PixelOracle()

    spec = engine.generate_case(AxisId.DIRECTED_GRAPH_TRACING, DifficultyTier.TIER_1, index=1)
    png_path = tmp_path / "graph.png"
    entry = renderer.render_task(spec, png_path)
    assert oracle.verify_case(entry, spec).outcome == OracleOutcome.PASS

    # 1. Missing node (paint white over N0 start node in PNG)
    missing_node_png = tmp_path / "missing_node.png"
    missing_node_png.write_bytes(png_path.read_bytes())
    n0 = next(el for el in entry.elements if el.element_id == "graph_main::node::N0")
    _paint_rect(
        missing_node_png,
        n0.bbox_px.x0 - 15,
        n0.bbox_px.y0 - 15,
        n0.bbox_px.x1 + 15,
        n0.bbox_px.y1 + 15,
        (255, 255, 255),
    )
    res_node = oracle.verify_case(
        entry.model_copy(update={"image_path": str(missing_node_png)}), spec
    )
    assert res_node.outcome == OracleOutcome.REJECT
    assert RejectionReason.MISSING_NODE in res_node.rejection_reasons
    assert RejectionReason.GRAPH_DISCONNECTED in res_node.rejection_reasons
    assert res_node.has_mismatch is True

    # 2. Missing edge (paint white over N0->N1 corridor without erasing node rings)
    missing_edge_png = tmp_path / "missing_edge.png"
    missing_edge_png.write_bytes(png_path.read_bytes())
    n1 = next(el for el in entry.elements if el.element_id == "graph_main::node::N1")
    cx0, cy0 = n0.bbox_px.center
    cx1, cy1 = n1.bbox_px.center
    mid_x = (cx0 + cx1) / 2.0
    _paint_rect(
        missing_edge_png,
        mid_x - 80,
        min(cy0, cy1) - 100,
        mid_x + 80,
        max(cy0, cy1) + 100,
        (255, 255, 255),
    )
    res_edge = oracle.verify_case(
        entry.model_copy(update={"image_path": str(missing_edge_png)}), spec
    )
    assert res_edge.outcome == OracleOutcome.REJECT
    assert RejectionReason.MISSING_EDGE in res_edge.rejection_reasons
    assert res_edge.has_mismatch is True


def test_clipping_collisions_and_transform_inconsistency_rejected(tmp_path: Path):
    engine = VariationEngine()
    renderer = ProceduralRenderer()
    oracle = PixelOracle()

    spec = engine.generate_case(AxisId.NON_TEXTUAL_INFERENCE, DifficultyTier.TIER_1, index=1)
    png_path = tmp_path / "geom.png"
    entry = renderer.render_task(spec, png_path)

    # 1. Element clipped beyond canvas bounds
    clipped = entry.model_copy(deep=True)
    clipped.elements[0].bbox_px.x1 = 1260.0
    res_clip = oracle.verify_case(clipped, spec)
    assert res_clip.outcome == OracleOutcome.REJECT
    assert RejectionReason.ELEMENT_CLIPPED in res_clip.rejection_reasons

    # 2. Label overlap (duplicate legend_label overlapping another legend_label)
    overlap = entry.model_copy(deep=True)
    labels = [el for el in overlap.elements if el.kind == "legend_label"]
    assert len(labels) >= 2
    labels[1].bbox_px = labels[0].bbox_px.model_copy(deep=True)
    res_ov = oracle.verify_case(overlap, spec)
    assert res_ov.outcome == OracleOutcome.REJECT
    assert RejectionReason.LABEL_OVERLAP in res_ov.rejection_reasons

    # 3. Structural bbox collision (bar colliding with bar)
    collide = entry.model_copy(deep=True)
    bars = [el for el in collide.elements if el.kind == "bar"]
    bars[1].bbox_px = bars[0].bbox_px.model_copy(deep=True)
    res_col = oracle.verify_case(collide, spec)
    assert res_col.outcome == OracleOutcome.REJECT
    assert RejectionReason.BBOX_COLLISION in res_col.rejection_reasons

    # 4. Transform inconsistency
    bad_tf = entry.model_copy(deep=True)
    bad_tf.pixel_to_data[0].x_scale *= 1.5
    res_tf = oracle.verify_case(bad_tf, spec)
    assert res_tf.outcome == OracleOutcome.REJECT
    assert RejectionReason.TRANSFORM_INCONSISTENT in res_tf.rejection_reasons


def test_answer_margin_rule_boundary_3x_tol_and_4px(tmp_path: Path):
    engine = VariationEngine()
    renderer = ProceduralRenderer()
    oracle = PixelOracle()

    # Build Axis 3 case where we explicitly control separation at target_x
    base_spec = engine.generate_case(AxisId.DENSE_OVERLAP_GRID, DifficultyTier.TIER_1, index=1)

    # Case A: Passes (> 3 * tol AND > 4 px). rel_tol=0.02, y_target=50 -> 3*tol=3.0; sep=4.0 (>3.0)
    spec_pass = base_spec.model_copy(deep=True)
    series = spec_pass.structured_spec["panels"][0]["series"]
    x_idx = series[0]["x_values"].index(spec_pass.structured_spec["query_params"]["target_x"])
    target_lbl = spec_pass.structured_spec["query_params"]["target_series"]
    for i, sr in enumerate(series):
        sr["y_values"][x_idx] = 50.0 if sr["label"] == target_lbl else 56.0 + i
    spec_pass = spec_pass.model_copy(update={"abs_tol": 1.0, "rel_tol": 0.02})
    entry_pass = renderer.render_task(spec_pass, tmp_path / "margin_pass.png")
    assert oracle.verify_case(entry_pass, spec_pass).outcome == OracleOutcome.PASS

    # Case B: Fails 3 * configured tolerance rule (data_sep = 3.5 <= 3 * 1.5 = 4.5), even though > 4 px!
    spec_tol_fail = spec_pass.model_copy(deep=True)
    for i, sr in enumerate(spec_tol_fail.structured_spec["panels"][0]["series"]):
        sr["y_values"][x_idx] = 50.0 if sr["label"] == target_lbl else 53.5 + i
    spec_tol_fail = spec_tol_fail.model_copy(update={"abs_tol": 1.5, "rel_tol": 0.02})
    entry_tol_fail = renderer.render_task(spec_tol_fail, tmp_path / "margin_tol_fail.png")
    res_tol = oracle.verify_case(entry_tol_fail, spec_tol_fail)
    assert res_tol.outcome == OracleOutcome.REJECT
    assert RejectionReason.ANSWER_MARGIN_VIOLATION in res_tol.rejection_reasons

    # Case C: Fails 4 px rule (data_sep = 0.25 -> <4px), even with tiny tolerance (abs_tol=0.01)!
    spec_px_fail = spec_pass.model_copy(deep=True)
    for i, sr in enumerate(spec_px_fail.structured_spec["panels"][0]["series"]):
        sr["y_values"][x_idx] = 50.0 if sr["label"] == target_lbl else 50.25 + 0.1 * i
    spec_px_fail = spec_px_fail.model_copy(update={"abs_tol": 0.01, "rel_tol": 0.001})
    entry_px_fail = renderer.render_task(spec_px_fail, tmp_path / "margin_px_fail.png")
    res_px = oracle.verify_case(entry_px_fail, spec_px_fail)
    assert res_px.outcome == OracleOutcome.REJECT
    assert RejectionReason.ANSWER_MARGIN_VIOLATION in res_px.rejection_reasons


def test_determinism_and_repeated_verification(tmp_path: Path):
    engine = VariationEngine()
    renderer = ProceduralRenderer()
    oracle = PixelOracle()

    spec = engine.generate_case(AxisId.MULTI_PANEL_CROSS_REF, DifficultyTier.TIER_2, index=1)
    entry = renderer.render_task(spec, tmp_path / "det.png")

    r1 = oracle.verify_case(entry, spec)
    r2 = oracle.verify_case(entry, spec)
    assert r1.model_dump_json() == r2.model_dump_json()


def test_invalid_manifest_and_image_error_handling(tmp_path: Path):
    engine = VariationEngine()
    renderer = ProceduralRenderer()
    oracle = PixelOracle()

    spec = engine.generate_case(AxisId.NON_TEXTUAL_INFERENCE, DifficultyTier.TIER_1, index=1)
    png_path = tmp_path / "valid.png"
    entry = renderer.render_task(spec, png_path)

    # 1. Missing PNG file -> ERROR
    res_missing = oracle.verify_case(
        entry.model_copy(update={"image_path": str(tmp_path / "nope.png")}), spec
    )
    assert res_missing.outcome == OracleOutcome.ERROR
    assert RejectionReason.INVALID_IMAGE_OR_MANIFEST in res_missing.rejection_reasons

    # 2. Corrupt PNG bytes -> ERROR
    bad_png = tmp_path / "corrupt.png"
    bad_png.write_bytes(b"not-a-real-png-header")
    res_corrupt = oracle.verify_case(entry.model_copy(update={"image_path": str(bad_png)}), spec)
    assert res_corrupt.outcome == OracleOutcome.ERROR

    # 3. Wrong PNG dimensions -> ERROR
    wrong_dim_png = tmp_path / "wrong_dim.png"
    Image.new("RGB", (640, 480), color=(255, 255, 255)).save(wrong_dim_png, format="PNG")
    res_dim = oracle.verify_case(entry.model_copy(update={"image_path": str(wrong_dim_png)}), spec)
    assert res_dim.outcome == OracleOutcome.ERROR

    # 4. Strict SHA-256 enforcement mode -> ERROR on modified PNG
    strict_oracle = PixelOracle(OracleThresholds(enforce_manifest_sha256=True))
    _paint_rect(png_path, 10, 10, 20, 20, (0, 0, 0))
    res_sha = strict_oracle.verify_case(entry, spec)
    assert res_sha.outcome == OracleOutcome.ERROR

    # 5. Task ID mismatch -> ERROR
    other_spec = engine.generate_case(AxisId.NON_TEXTUAL_INFERENCE, DifficultyTier.TIER_1, index=2)
    res_id = oracle.verify_case(entry, other_spec)
    assert res_id.outcome == OracleOutcome.ERROR


def test_batch_report_tracks_reject_and_mismatch_rates_and_isolation(tmp_path: Path):
    engine = VariationEngine()
    renderer = ProceduralRenderer()
    oracle = PixelOracle()

    tasks = [
        engine.generate_case(axis, DifficultyTier.TIER_1, _CLEAN_INDEX_BY_CELL[(axis, DifficultyTier.TIER_1)])
        for axis in ALL_AXES
    ]
    manifest = renderer.render_suite(tasks, tmp_path / "imgs")
    report = oracle.verify_batch(manifest.entries, {t.task_id: t for t in tasks})

    assert report.total_checked == 5
    assert report.pass_count == 5
    assert report.reject_count == 0
    assert report.error_count == 0
    assert report.reject_rate == 0.0
    assert report.mismatch_rate == 0.0
    assert set(report.by_axis.keys()) == {1, 2, 3, 4, 5}
    assert set(report.by_tier.keys()) == {1}
    assert report.provisional is False
    assert report.benchmark_valid is True

    # Verify strict isolation from evaluator/VLM/mutator modules
    forbidden = (
        "litellm",
        "streamlit",
        "factory.evaluator",
        "factory.grader",
        "factory.normalizer",
        "factory.anti_shortcut",
    )
    root = Path(__file__).resolve().parent.parent
    tree = ast.parse((root / "factory" / "oracle.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden)
