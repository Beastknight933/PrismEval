"""Tests for Task 3 (Procedural Visual Renderer)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from PIL import Image

from factory.eval_schemas import AxisId, DifficultyTier
from factory.renderer import (
    DEFAULT_FONT_BOLD,
    DEFAULT_FONT_MONO,
    DEFAULT_FONT_REGULAR,
    MissingFontError,
    ProceduralRenderer,
    RenderManifest,
    RenderManifestEntry,
    RendererConfig,
    RenderValidationError,
    UnsupportedAxisError,
)
from factory.task1_adapter import VERIFIED_BANNER
from factory.variation_engine import ALL_AXES, ALL_TIERS, VariationEngine, VariationEngineConfig


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def test_bundled_dejavu_fonts_exist():
    assert DEFAULT_FONT_REGULAR.is_file()
    assert DEFAULT_FONT_BOLD.is_file()
    assert DEFAULT_FONT_MONO.is_file()


@pytest.mark.parametrize("axis", ALL_AXES)
@pytest.mark.parametrize("tier", ALL_TIERS)
def test_render_all_five_axes_and_three_tiers(tmp_path: Path, axis: AxisId, tier: DifficultyTier):
    engine = VariationEngine()
    spec = engine.generate_case(axis=axis, tier=tier, index=1, base_seed=2026)
    renderer = ProceduralRenderer()
    out_png = tmp_path / f"{spec.task_id}_real.png"

    entry = renderer.render_task(spec, out_png)

    assert out_png.is_file()
    assert entry.task_id == spec.task_id
    assert entry.axis == axis
    assert entry.tier == tier
    assert entry.seed == spec.seed
    assert entry.width_px == 1200
    assert entry.height_px == 800
    assert entry.dpi == 100
    assert len(entry.image_sha256) == 64
    assert entry.provisional is False
    assert entry.benchmark_valid is True
    assert entry.integration_status == VERIFIED_BANNER
    assert entry.pixel_to_data
    assert entry.elements

    # Verify image readability & dimensions via Pillow.
    with Image.open(out_png) as im:
        assert im.size == (1200, 800)

    # All recorded visual elements stay inside the canvas (small 2px stroke tolerance).
    for elem in entry.elements:
        assert elem.bbox_px.width >= 0.0
        assert elem.bbox_px.height >= 0.0
        assert elem.bbox_px.is_within_canvas(1200, 800, margin=4.0), (
            f"Element out of canvas bounds: {elem.element_id} -> {elem.bbox_px}"
        )


def test_deterministic_image_hashes_and_seed_variation(tmp_path: Path):
    engine = VariationEngine()
    renderer = ProceduralRenderer()

    spec_a1 = engine.generate_case(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_2, 1, base_seed=101)
    spec_a2 = engine.generate_case(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_2, 1, base_seed=101)
    spec_b = engine.generate_case(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_2, 1, base_seed=202)

    e_a1 = renderer.render_task(spec_a1, tmp_path / "a1.png")
    e_a2 = renderer.render_task(spec_a2, tmp_path / "a2.png")
    e_b = renderer.render_task(spec_b, tmp_path / "b.png")

    assert e_a1.image_sha256 == e_a2.image_sha256
    assert (tmp_path / "a1.png").read_bytes() == (tmp_path / "a2.png").read_bytes()
    assert e_a1.image_sha256 != e_b.image_sha256


def test_coordinate_transform_and_bbox_pixel_accuracy(tmp_path: Path):
    engine = VariationEngine()
    renderer = ProceduralRenderer()

    # Axis 4 bar chart (index=1 uses chart_kind="bar")
    spec = engine.generate_case(AxisId.NON_TEXTUAL_INFERENCE, DifficultyTier.TIER_1, index=1, base_seed=77)
    out_png = tmp_path / "bar_transform.png"
    entry = renderer.render_task(spec, out_png)

    tf = entry.pixel_to_data[0]
    bars = [e for e in entry.elements if e.kind == "bar"]
    assert bars

    with Image.open(out_png) as im:
        rgb = im.convert("RGB")
        for bar in bars[:4]:
            assert bar.data_coords is not None
            dx, dy = bar.data_coords
            # Round-trip pixel <-> data transform
            px, py = tf.data_to_pixel(dx, dy)
            rx, ry = tf.pixel_to_data(px, py)
            assert rx == pytest.approx(dx, abs=1e-6)
            assert ry == pytest.approx(dy, abs=1e-6)

            # Sample inside the bar center and verify pixel color matches bar.color_hex
            cx, cy = bar.bbox_px.center
            sampled = rgb.getpixel((int(round(cx)), int(round(cy))))
            expected = _hex_to_rgb(bar.color_hex)
            assert all(abs(sampled[c] - expected[c]) <= 10 for c in range(3)), (
                f"Expected bar color {expected}, got {sampled} at {(cx, cy)}"
            )


def test_manifest_roundtrip_serialization_and_sample_of_180_suite(tmp_path: Path):
    engine = VariationEngine()
    suite = engine.generate_suite(VariationEngineConfig(base_seed=20261204, cases_per_cell=12))
    assert suite.total_cases == 180

    # Stratified sample across all 180 tasks: 2 per (axis, tier) = 30 tasks covering every cell.
    sampled = [t for t in suite.tasks if t.case_index in (1, 12)]
    assert len(sampled) == 30

    renderer = ProceduralRenderer()
    images_dir = tmp_path / "images"
    manifest_path = tmp_path / "render_manifest.jsonl"
    manifest = renderer.render_suite(
        tasks=sampled,
        images_dir=images_dir,
        manifest_jsonl_path=manifest_path,
        repo_root=tmp_path,
    )

    assert manifest.total_rendered == 30
    assert manifest.provisional is False
    assert manifest.benchmark_valid is True
    assert manifest_path.is_file()

    reloaded = RenderManifest.load_jsonl(manifest_path)
    assert len(reloaded) == 30
    assert all(isinstance(r, RenderManifestEntry) for r in reloaded)
    assert all((tmp_path / r.image_path).is_file() for r in reloaded)
    assert all(r.provisional is False and r.benchmark_valid is True for r in reloaded)


def test_missing_font_raises_explicit_error(tmp_path: Path):
    missing_path = tmp_path / "NonExistentFont.ttf"
    cfg = RendererConfig(font_regular_path=str(missing_path))
    with pytest.raises(MissingFontError, match="font missing"):
        ProceduralRenderer(cfg)


def test_malformed_and_unsupported_specifications_rejected(tmp_path: Path):
    engine = VariationEngine()
    renderer = ProceduralRenderer()

    # 1. Axis 4 with show_value_labels=True must be rejected explicitly
    spec_ax4 = engine.generate_case(AxisId.NON_TEXTUAL_INFERENCE, DifficultyTier.TIER_1, 1)
    bad_ax4 = spec_ax4.model_copy(deep=True)
    bad_ax4.structured_spec["panels"][0]["show_value_labels"] = True
    with pytest.raises(RenderValidationError, match="show_value_labels=True"):
        renderer.render_task(bad_ax4, tmp_path / "bad_ax4.png")

    # 2. Invalid color hex
    bad_color = spec_ax4.model_copy(deep=True)
    bad_color.structured_spec["panels"][0]["series"][0]["color_hex"] = "not-a-color"
    with pytest.raises(RenderValidationError, match="Invalid hex color"):
        renderer.render_task(bad_color, tmp_path / "bad_color.png")

    # 3. Mismatched x_values / y_values lengths
    bad_len = spec_ax4.model_copy(deep=True)
    bad_len.structured_spec["panels"][0]["series"][0]["y_values"] = [1.0]
    with pytest.raises(RenderValidationError, match="length mismatch"):
        renderer.render_task(bad_len, tmp_path / "bad_len.png")

    # 4. Unsupported chart_kind
    bad_kind = spec_ax4.model_copy(deep=True)
    bad_kind.structured_spec["panels"][0]["chart_kind"] = "pie_3d"
    with pytest.raises(RenderValidationError, match="Unsupported chart_kind"):
        renderer.render_task(bad_kind, tmp_path / "bad_kind.png")

    # 5. Axis 2 with fewer than 2 panels
    spec_ax2 = engine.generate_case(AxisId.MULTI_PANEL_CROSS_REF, DifficultyTier.TIER_1, 1)
    bad_ax2 = spec_ax2.model_copy(deep=True)
    bad_ax2.structured_spec["panels"] = bad_ax2.structured_spec["panels"][:1]
    with pytest.raises(RenderValidationError, match="at least 2 panels"):
        renderer.render_task(bad_ax2, tmp_path / "bad_ax2.png")

    # 6. Axis 5 edge pointing to nonexistent node
    spec_ax5 = engine.generate_case(AxisId.DIRECTED_GRAPH_TRACING, DifficultyTier.TIER_1, 1)
    bad_ax5 = spec_ax5.model_copy(deep=True)
    bad_ax5.structured_spec["edges"].append({"source": "N0", "target": "GHOST_NODE"})
    with pytest.raises(RenderValidationError, match="unknown node"):
        renderer.render_task(bad_ax5, tmp_path / "bad_ax5.png")

    # 7. Unsupported AxisId via object bypass
    bad_axis = spec_ax4.model_copy(update={"axis": 99})
    with pytest.raises(UnsupportedAxisError, match="Unsupported axis"):
        renderer.render_task(bad_axis, tmp_path / "bad_axis.png")


def test_renderer_isolated_from_oracle_mutator_and_evaluator():
    forbidden = (
        "litellm",
        "streamlit",
        "factory.evaluator",
        "factory.grader",
        "factory.normalizer",
        "factory.pixel_oracle",
        "factory.anti_shortcut",
    )
    root = Path(__file__).resolve().parent.parent
    tree = ast.parse((root / "factory" / "renderer.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden)
