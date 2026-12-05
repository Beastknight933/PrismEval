"""Task 4: Independent Model-Free Pixel Oracle & Visual Guardrails for PrismEval.

Performs deterministic pixel-level verification of Task 3 rendered PNGs against
Task 2 structured specifications and render manifests without calling any VLM/LLM
or modifying Task 1 provisional ground-truth validity status.

Architecture:
- Common geometry & transform checks (canvas clipping, bbox collisions, label overlap,
  affine pixel-to-data consistency).
- Chart verifier (Axes 1–4): pixel color matching on legend swatches, bars, and data
  markers; pixel-to-data value recovery; line/marker separation; answer-margin rule.
- Directed-graph verifier (Axis 5): pixel node-ring detection, pixel edge-corridor
  tracing, and pixel-verified reachability/connectivity checks.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

import networkx as nx
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from factory.eval_schemas import AxisId, DifficultyTier
from factory.renderer import (
    BoundingBoxPx,
    PanelTransform,
    PlottedElementBBox,
    RenderManifestEntry,
)
from factory.task1_adapter import PROVISIONAL_BANNER
from factory.variation_engine import ProvisionalTaskSpec


class OracleOutcome(str, Enum):
    """Explicit verification outcome for one rendered case."""

    PASS = "PASS"
    REJECT = "REJECT"
    ERROR = "ERROR"


class RejectionReason(str, Enum):
    """Machine-readable diagnostic codes for Pixel Oracle rejections and errors."""

    ELEMENT_CLIPPED = "element_clipped"
    ELEMENT_NOT_VISIBLE = "element_not_visible"
    BBOX_COLLISION = "bbox_collision"
    LABEL_OVERLAP = "label_overlap"
    LINE_MARKER_SEPARATION_TOO_SMALL = "line_marker_separation_too_small"
    TRANSFORM_INCONSISTENT = "transform_inconsistent"
    COLOR_MISMATCH = "color_mismatch"
    VALUE_MISMATCH = "value_mismatch"
    ANSWER_MARGIN_VIOLATION = "answer_margin_violation"
    MISSING_NODE = "missing_node"
    MISSING_EDGE = "missing_edge"
    GRAPH_DISCONNECTED = "graph_disconnected"
    INVALID_IMAGE_OR_MANIFEST = "invalid_image_or_manifest"


_MISMATCH_REASONS = frozenset(
    {
        RejectionReason.COLOR_MISMATCH,
        RejectionReason.VALUE_MISMATCH,
        RejectionReason.TRANSFORM_INCONSISTENT,
        RejectionReason.MISSING_NODE,
        RejectionReason.MISSING_EDGE,
    }
)


class OracleThresholds(BaseModel):
    """Configurable, documented thresholds for pixel-oracle verification."""

    canvas_margin_px: float = 4.0
    color_tolerance_rgb: float = 55.0
    min_element_pixels: int = 2
    max_bbox_iou_collision: float = 0.05
    max_label_overlap_iou: float = 0.02
    min_marker_separation_px: float = 3.0
    transform_roundtrip_tol_px: float = 0.5
    axes_bbox_consistency_tol_px: float = 3.0
    bar_value_tol_px: float = 6.0
    point_search_radius_px: int = 7
    answer_margin_tol_multiplier: float = 3.0
    answer_margin_min_px: float = 4.0
    graph_node_search_radius_px: int = 34
    graph_edge_corridor_half_width_px: int = 7
    graph_edge_min_coverage: float = 0.25
    enforce_manifest_sha256: bool = False


class OracleDiagnostic(BaseModel):
    """Single machine-readable rejection or warning detail."""

    reason: RejectionReason
    element_id: str = ""
    message: str
    measured: float | str | None = None
    threshold: float | str | None = None


class OracleResult(BaseModel):
    """Verification outcome and diagnostics for a single rendered image."""

    task_id: str
    axis: AxisId
    tier: DifficultyTier
    seed: int
    image_path: str
    outcome: OracleOutcome
    rejection_reasons: list[RejectionReason] = Field(default_factory=list)
    diagnostics: list[OracleDiagnostic] = Field(default_factory=list)
    has_mismatch: bool = False
    sha256_matches_manifest: bool | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    integration_status: str = PROVISIONAL_BANNER
    provisional: bool = True
    benchmark_valid: bool = False


class OracleBatchReport(BaseModel):
    """Aggregated Pixel Oracle rejection and mismatch rates across axes and tiers."""

    total_checked: int
    pass_count: int
    reject_count: int
    error_count: int
    reject_rate: float
    mismatch_rate: float
    by_axis: dict[int, dict[str, Any]]
    by_tier: dict[int, dict[str, Any]]
    by_axis_tier: dict[str, dict[str, Any]]
    rejection_reason_counts: dict[str, int]
    integration_status: str = PROVISIONAL_BANNER
    provisional: bool = True
    benchmark_valid: bool = False
    results: list[OracleResult]

    def save_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [r.model_dump_json() for r in self.results]
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Geometry & Color Helpers
# ---------------------------------------------------------------------------
def _hex_to_rgb(hex_color: str) -> np.ndarray:
    h = hex_color.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32)


def _bbox_intersection_area(a: BoundingBoxPx, b: BoundingBoxPx) -> float:
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def _bbox_iou(a: BoundingBoxPx, b: BoundingBoxPx) -> float:
    inter = _bbox_intersection_area(a, b)
    if inter <= 0.0:
        return 0.0
    area_a = max(a.width * a.height, 1e-9)
    area_b = max(b.width * b.height, 1e-9)
    union = area_a + area_b - inter
    return inter / max(union, 1e-9)


def _crop_slice(
    arr: np.ndarray, x0: float, y0: float, x1: float, y1: float, pad: int = 0
) -> tuple[np.ndarray, int, int]:
    h, w = arr.shape[:2]
    ix0 = max(0, int(math.floor(x0)) - pad)
    iy0 = max(0, int(math.floor(y0)) - pad)
    ix1 = min(w, int(math.ceil(x1)) + pad)
    iy1 = min(h, int(math.ceil(y1)) + pad)
    if ix1 <= ix0 or iy1 <= iy0:
        return arr[0:0, 0:0], ix0, iy0
    return arr[iy0:iy1, ix0:ix1], ix0, iy0


def _color_match_mask(patch: np.ndarray, hex_color: str, tol_rgb: float) -> np.ndarray:
    if patch.size == 0:
        return np.zeros((0, 0), dtype=bool)
    target = _hex_to_rgb(hex_color)
    diff = np.linalg.norm(patch.astype(np.float32) - target, axis=-1)
    return diff <= tol_rgb


def _non_white_mask(patch: np.ndarray, bg_threshold: int = 242) -> np.ndarray:
    if patch.size == 0:
        return np.zeros((0, 0), dtype=bool)
    return np.any(patch < bg_threshold, axis=-1)


# ---------------------------------------------------------------------------
# Pixel Oracle Verifier
# ---------------------------------------------------------------------------
class PixelOracle:
    """Deterministic, model-free PNG verifier consuming Task 2 specs + Task 3 manifests."""

    def __init__(self, thresholds: OracleThresholds | None = None) -> None:
        self.thresholds = thresholds or OracleThresholds()

    def _resolve_image_path(self, entry: RenderManifestEntry, repo_root: Path | None) -> Path:
        p = Path(entry.image_path)
        if not p.is_absolute() and repo_root is not None:
            return repo_root / p
        return p

    def _load_png_rgb(
        self, entry: RenderManifestEntry, img_path: Path
    ) -> tuple[np.ndarray | None, bool | None, list[OracleDiagnostic]]:
        diags: list[OracleDiagnostic] = []
        if not img_path.is_file():
            diags.append(
                OracleDiagnostic(
                    reason=RejectionReason.INVALID_IMAGE_OR_MANIFEST,
                    message=f"Image file not found: {str(img_path)!r}",
                )
            )
            return None, None, diags

        raw_bytes = img_path.read_bytes()
        sha_actual = hashlib.sha256(raw_bytes).hexdigest()
        sha_ok = sha_actual == entry.image_sha256
        if self.thresholds.enforce_manifest_sha256 and not sha_ok:
            diags.append(
                OracleDiagnostic(
                    reason=RejectionReason.INVALID_IMAGE_OR_MANIFEST,
                    message="PNG SHA-256 does not match manifest entry.",
                    measured=sha_actual,
                    threshold=entry.image_sha256,
                )
            )
            return None, sha_ok, diags

        try:
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                arr = np.asarray(rgb, dtype=np.uint8)
        except Exception as exc:
            diags.append(
                OracleDiagnostic(
                    reason=RejectionReason.INVALID_IMAGE_OR_MANIFEST,
                    message=f"Failed to decode PNG: {exc}",
                )
            )
            return None, sha_ok, diags

        h, w = arr.shape[:2]
        if (w, h) != (entry.width_px, entry.height_px):
            diags.append(
                OracleDiagnostic(
                    reason=RejectionReason.INVALID_IMAGE_OR_MANIFEST,
                    message=f"PNG dimensions {(w, h)} differ from manifest {(entry.width_px, entry.height_px)}.",
                    measured=f"{w}x{h}",
                    threshold=f"{entry.width_px}x{entry.height_px}",
                )
            )
            return None, sha_ok, diags

        if not entry.pixel_to_data or not entry.elements:
            diags.append(
                OracleDiagnostic(
                    reason=RejectionReason.INVALID_IMAGE_OR_MANIFEST,
                    message="Manifest entry missing pixel_to_data transforms or elements.",
                )
            )
            return None, sha_ok, diags

        return arr, sha_ok, diags

    def _check_transforms(self, entry: RenderManifestEntry) -> list[OracleDiagnostic]:
        diags: list[OracleDiagnostic] = []
        th = self.thresholds
        for tf in entry.pixel_to_data:
            if abs(tf.x_scale) < 1e-9 or abs(tf.y_scale) < 1e-9 or tf.y_scale >= 0:
                diags.append(
                    OracleDiagnostic(
                        reason=RejectionReason.TRANSFORM_INCONSISTENT,
                        element_id=tf.panel_id,
                        message=f"Invalid PanelTransform scales: x_scale={tf.x_scale}, y_scale={tf.y_scale}.",
                    )
                )
                continue

            x0, x1 = tf.data_xlim
            y0, y1 = tf.data_ylim
            for dx, dy in ((x0, y0), (x1, y1), ((x0 + x1) / 2.0, (y0 + y1) / 2.0)):
                px, py = tf.data_to_pixel(dx, dy)
                rx, ry = tf.pixel_to_data(px, py)
                if abs(rx - dx) > 1e-4 or abs(ry - dy) > 1e-4:
                    diags.append(
                        OracleDiagnostic(
                            reason=RejectionReason.TRANSFORM_INCONSISTENT,
                            element_id=tf.panel_id,
                            message="Round-trip pixel_to_data mismatch.",
                            measured=max(abs(rx - dx), abs(ry - dy)),
                            threshold=1e-4,
                        )
                    )
                    break

            tl_px, tl_py = tf.data_to_pixel(x0, y1)
            br_px, br_py = tf.data_to_pixel(x1, y0)
            ax_bb = tf.axes_bbox_px
            err = max(
                abs(tl_px - ax_bb.x0),
                abs(tl_py - ax_bb.y0),
                abs(br_px - ax_bb.x1),
                abs(br_py - ax_bb.y1),
            )
            if err > th.axes_bbox_consistency_tol_px:
                diags.append(
                    OracleDiagnostic(
                        reason=RejectionReason.TRANSFORM_INCONSISTENT,
                        element_id=tf.panel_id,
                        message="Axes bounds inconsistent with PanelTransform corners.",
                        measured=round(err, 3),
                        threshold=th.axes_bbox_consistency_tol_px,
                    )
                )
        return diags

    def _check_geometry_and_labels(
        self, entry: RenderManifestEntry
    ) -> list[OracleDiagnostic]:
        diags: list[OracleDiagnostic] = []
        th = self.thresholds

        for el in entry.elements:
            if not el.bbox_px.is_within_canvas(
                entry.width_px, entry.height_px, margin=th.canvas_margin_px
            ):
                diags.append(
                    OracleDiagnostic(
                        reason=RejectionReason.ELEMENT_CLIPPED,
                        element_id=el.element_id,
                        message=f"Element bbox {el.bbox_px} exceeds canvas ({entry.width_px}x{entry.height_px}).",
                    )
                )

        # Label overlap checks (title, legend_label, edge_label vs each other; edge_label vs node)
        label_elems = [
            el for el in entry.elements if el.kind in {"title", "legend_label", "edge_label"}
        ]
        for i in range(len(label_elems)):
            for j in range(i + 1, len(label_elems)):
                a, b = label_elems[i], label_elems[j]
                iou = _bbox_iou(a.bbox_px, b.bbox_px)
                if iou > th.max_label_overlap_iou:
                    diags.append(
                        OracleDiagnostic(
                            reason=RejectionReason.LABEL_OVERLAP,
                            element_id=f"{a.element_id} <> {b.element_id}",
                            message=f"Label overlap detected (IoU={iou:.3f}).",
                            measured=round(iou, 4),
                            threshold=th.max_label_overlap_iou,
                        )
                    )

        # Structural collisions: nodes vs nodes, nodes vs edge_labels, bars vs bars, legend_box vs axes
        nodes = [el for el in entry.elements if el.kind == "node"]
        edge_labels = [el for el in entry.elements if el.kind == "edge_label"]
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                iou = _bbox_iou(nodes[i].bbox_px, nodes[j].bbox_px)
                if iou > th.max_bbox_iou_collision:
                    diags.append(
                        OracleDiagnostic(
                            reason=RejectionReason.BBOX_COLLISION,
                            element_id=f"{nodes[i].element_id} <> {nodes[j].element_id}",
                            message=f"Graph node bounding boxes collide (IoU={iou:.3f}).",
                            measured=round(iou, 4),
                            threshold=th.max_bbox_iou_collision,
                        )
                    )
        for nd in nodes:
            for lbl in edge_labels:
                iou = _bbox_iou(nd.bbox_px, lbl.bbox_px)
                if iou > th.max_label_overlap_iou:
                    diags.append(
                        OracleDiagnostic(
                            reason=RejectionReason.LABEL_OVERLAP,
                            element_id=f"{nd.element_id} <> {lbl.element_id}",
                            message=f"Edge label overlaps graph node (IoU={iou:.3f}).",
                            measured=round(iou, 4),
                            threshold=th.max_label_overlap_iou,
                        )
                    )

        bars = [el for el in entry.elements if el.kind == "bar"]
        for i in range(len(bars)):
            for j in range(i + 1, len(bars)):
                if bars[i].panel_id != bars[j].panel_id:
                    continue
                iou = _bbox_iou(bars[i].bbox_px, bars[j].bbox_px)
                if iou > th.max_bbox_iou_collision:
                    diags.append(
                        OracleDiagnostic(
                            reason=RejectionReason.BBOX_COLLISION,
                            element_id=f"{bars[i].element_id} <> {bars[j].element_id}",
                            message=f"Bar bounding boxes collide (IoU={iou:.3f}).",
                            measured=round(iou, 4),
                            threshold=th.max_bbox_iou_collision,
                        )
                    )

        axes_by_panel = {el.panel_id: el for el in entry.elements if el.kind == "axes"}
        for leg in [el for el in entry.elements if el.kind == "legend_box"]:
            ax_el = axes_by_panel.get(leg.panel_id)
            if ax_el is not None:
                iou = _bbox_iou(leg.bbox_px, ax_el.bbox_px)
                if iou > th.max_bbox_iou_collision:
                    diags.append(
                        OracleDiagnostic(
                            reason=RejectionReason.BBOX_COLLISION,
                            element_id=leg.element_id,
                            message=f"Legend overlaps plot axes (IoU={iou:.3f}).",
                            measured=round(iou, 4),
                            threshold=th.max_bbox_iou_collision,
                        )
                    )

        return diags

    def _verify_chart(
        self,
        rgb: np.ndarray,
        entry: RenderManifestEntry,
        spec: ProvisionalTaskSpec,
    ) -> tuple[list[OracleDiagnostic], dict[str, Any]]:
        diags: list[OracleDiagnostic] = []
        th = self.thresholds
        tf_by_panel = {tf.panel_id: tf for tf in entry.pixel_to_data}

        # 1. Verify legend swatches & labels are visible and color-accurate in PNG.
        swatches = [el for el in entry.elements if el.kind == "legend_swatch"]
        for sw in swatches:
            patch, _, _ = _crop_slice(rgb, sw.bbox_px.x0, sw.bbox_px.y0, sw.bbox_px.x1, sw.bbox_px.y1, pad=2)
            non_bg = _non_white_mask(patch)
            if int(np.sum(non_bg)) < th.min_element_pixels:
                diags.append(
                    OracleDiagnostic(
                        reason=RejectionReason.ELEMENT_NOT_VISIBLE,
                        element_id=sw.element_id,
                        message="Legend swatch not visible in rendered PNG.",
                        measured=int(np.sum(non_bg)),
                        threshold=th.min_element_pixels,
                    )
                )
            elif sw.color_hex:
                matched = _color_match_mask(patch, sw.color_hex, th.color_tolerance_rgb)
                if int(np.sum(matched)) < th.min_element_pixels:
                    diags.append(
                        OracleDiagnostic(
                            reason=RejectionReason.COLOR_MISMATCH,
                            element_id=sw.element_id,
                            message=f"Legend swatch color mismatch for expected {sw.color_hex}.",
                            measured=int(np.sum(matched)),
                            threshold=th.min_element_pixels,
                        )
                    )

        # 2. Verify bar elements independently from pixel columns + pixel-to-data transform.
        bars = [el for el in entry.elements if el.kind == "bar"]
        recovered_values: dict[str, float] = {}
        for bar in bars:
            tf = tf_by_panel[bar.panel_id]
            assert bar.data_coords is not None
            dx, dy = bar.data_coords
            px_c, py_expected_top = tf.data_to_pixel(dx, dy)
            _, py_base = tf.data_to_pixel(dx, max(0.0, tf.data_ylim[0]))
            y_lo_scan = min(py_expected_top, py_base)
            y_hi_scan = max(py_expected_top, py_base)

            strip, _, iy0 = _crop_slice(
                rgb,
                px_c - 2.0,
                max(tf.axes_bbox_px.y0, y_lo_scan - 15.0),
                px_c + 2.0,
                min(tf.axes_bbox_px.y1, y_hi_scan + 4.0),
            )
            non_bg = _non_white_mask(strip)
            if int(np.sum(non_bg)) < th.min_element_pixels:
                diags.append(
                    OracleDiagnostic(
                        reason=RejectionReason.ELEMENT_NOT_VISIBLE,
                        element_id=bar.element_id,
                        message="Bar pixels missing from rendered PNG.",
                    )
                )
                continue
            matched = _color_match_mask(strip, bar.color_hex, th.color_tolerance_rgb)
            ys_hit = np.where(np.any(matched, axis=1))[0]
            if ys_hit.size == 0:
                diags.append(
                    OracleDiagnostic(
                        reason=RejectionReason.COLOR_MISMATCH,
                        element_id=bar.element_id,
                        message=f"Bar color mismatch at {bar.element_id} (expected {bar.color_hex}).",
                    )
                )
                continue

            measured_py_top = float(iy0 + int(ys_hit.min()))
            _, measured_val = tf.pixel_to_data(px_c, measured_py_top)
            recovered_values[bar.element_id] = round(measured_val, 3)
            if abs(measured_py_top - py_expected_top) > th.bar_value_tol_px:
                diags.append(
                    OracleDiagnostic(
                        reason=RejectionReason.VALUE_MISMATCH,
                        element_id=bar.element_id,
                        message=f"Bar pixel height implies y={measured_val:.2f}, expected y={dy:.2f}.",
                        measured=round(abs(measured_py_top - py_expected_top), 2),
                        threshold=th.bar_value_tol_px,
                    )
                )

        # 3. Verify line/scatter data points independently in pixel neighborhoods.
        points = [el for el in entry.elements if el.kind == "point"]
        points_by_panel_x: dict[tuple[str, float], list[tuple[PlottedElementBBox, float, float]]] = defaultdict(list)
        for pt in points:
            tf = tf_by_panel[pt.panel_id]
            assert pt.data_coords is not None
            dx, dy = pt.data_coords
            px, py = tf.data_to_pixel(dx, dy)
            r = th.point_search_radius_px
            patch, ix0, iy0 = _crop_slice(rgb, px - r, py - r, px + r, py + r)
            non_bg = _non_white_mask(patch)
            if int(np.sum(non_bg)) < th.min_element_pixels:
                diags.append(
                    OracleDiagnostic(
                        reason=RejectionReason.ELEMENT_NOT_VISIBLE,
                        element_id=pt.element_id,
                        message="Data point mark missing in rendered PNG.",
                    )
                )
            else:
                matched = _color_match_mask(patch, pt.color_hex, th.color_tolerance_rgb)
                if int(np.sum(matched)) < th.min_element_pixels:
                    diags.append(
                        OracleDiagnostic(
                            reason=RejectionReason.COLOR_MISMATCH,
                            element_id=pt.element_id,
                            message=f"Data point color mismatch (expected {pt.color_hex}).",
                        )
                    )
                else:
                    my, mx = np.where(matched)
                    cx = float(ix0 + np.mean(mx))
                    cy = float(iy0 + np.mean(my))
                    _, val_y = tf.pixel_to_data(cx, cy)
                    recovered_values[pt.element_id] = round(val_y, 3)

            points_by_panel_x[(pt.panel_id, dx)].append((pt, px, py))

        # 4. Minimum marker/line separation & Answer-Margin Rule checks.
        margin_diags, margin_metrics = self._check_answer_margin_and_separation(
            spec=spec,
            tf_by_panel=tf_by_panel,
            points_by_panel_x=points_by_panel_x,
        )
        diags.extend(margin_diags)
        return diags, {"recovered_count": len(recovered_values), **margin_metrics}

    def _check_answer_margin_and_separation(
        self,
        spec: ProvisionalTaskSpec,
        tf_by_panel: dict[str, PanelTransform],
        points_by_panel_x: dict[tuple[str, float], list[tuple[PlottedElementBBox, float, float]]],
    ) -> tuple[list[OracleDiagnostic], dict[str, Any]]:
        """Enforce line/marker separation and Answer-Margin Rule (> 3*tol and > 4 px)."""
        diags: list[OracleDiagnostic] = []
        th = self.thresholds
        s = spec.structured_spec
        q = s.get("query_params", {})
        panels_by_id = {p["panel_id"]: p for p in s.get("panels", [])}

        # Line/marker separation check at target_x (or across distinct bars/points).
        min_sep_px: float | None = None
        if spec.axis == AxisId.DENSE_OVERLAP_GRID:
            target_x = float(q["target_x"])
            target_series = str(q["target_series"])
            panel_id = "dense_grid"
            panel = panels_by_id[panel_id]
            tf = tf_by_panel[panel_id]
            x_idx = panel["series"][0]["x_values"].index(q["target_x"])
            y_target = next(
                float(sr["y_values"][x_idx])
                for sr in panel["series"]
                if sr["label"] == target_series
            )
            others = [
                float(sr["y_values"][x_idx])
                for sr in panel["series"]
                if sr["label"] != target_series
            ]
            data_sep = min(abs(y_target - oy) for oy in others)
            px_sep = data_sep * abs(tf.y_scale)
            min_sep_px = px_sep
            tol_req = th.answer_margin_tol_multiplier * max(spec.abs_tol, spec.rel_tol * abs(y_target))
            if px_sep <= th.min_marker_separation_px:
                diags.append(
                    OracleDiagnostic(
                        reason=RejectionReason.LINE_MARKER_SEPARATION_TOO_SMALL,
                        element_id=f"{panel_id}::x={target_x}",
                        message=f"Target marker pixel separation {px_sep:.2f}px <= {th.min_marker_separation_px}px.",
                        measured=round(px_sep, 3),
                        threshold=th.min_marker_separation_px,
                    )
                )
            if data_sep <= tol_req or px_sep <= th.answer_margin_min_px:
                diags.append(
                    OracleDiagnostic(
                        reason=RejectionReason.ANSWER_MARGIN_VIOLATION,
                        element_id=f"{panel_id}::x={target_x}",
                        message=(
                            f"Axis 3 answer margin too narrow: data_sep={data_sep:.3f} (req>{tol_req:.3f}), "
                            f"px_sep={px_sep:.2f}px (req>{th.answer_margin_min_px}px)."
                        ),
                        measured=round(min(data_sep, px_sep), 3),
                        threshold=round(max(tol_req, th.answer_margin_min_px), 3),
                    )
                )

        elif spec.axis == AxisId.COUNTER_PRIOR_LEGEND:
            panel = panels_by_id["main"]
            tf = tf_by_panel["main"]
            op = q.get("op")
            if op == "first_to_reach_threshold":
                thresh = float(q["threshold"])
                # Check separation from threshold at each series value to prevent threshold boundary ambiguity.
                margins_px = [
                    abs(float(y) - thresh) * abs(tf.y_scale)
                    for sr in panel["series"]
                    for y in sr["y_values"]
                ]
                min_sep_px = min(margins_px) if margins_px else 0.0
                if min_sep_px <= th.answer_margin_min_px:
                    diags.append(
                        OracleDiagnostic(
                            reason=RejectionReason.ANSWER_MARGIN_VIOLATION,
                            element_id="main::threshold",
                            message=f"Point lies within {min_sep_px:.2f}px of threshold (req > {th.answer_margin_min_px}px).",
                            measured=round(min_sep_px, 3),
                            threshold=th.answer_margin_min_px,
                        )
                    )
            elif op == "argmax_at_x":
                vals = sorted((float(sr["y_values"][-1]) for sr in panel["series"]), reverse=True)
                data_sep = vals[0] - vals[1]
                px_sep = data_sep * abs(tf.y_scale)
                min_sep_px = px_sep
                tol_req = th.answer_margin_tol_multiplier * spec.abs_tol
                if (tol_req > 0.0 and data_sep <= tol_req) or px_sep <= th.answer_margin_min_px:
                    diags.append(
                        OracleDiagnostic(
                            reason=RejectionReason.ANSWER_MARGIN_VIOLATION,
                            element_id="main::argmax",
                            message=f"Top-2 separation too small: data_sep={data_sep:.3f}, px_sep={px_sep:.2f}px.",
                            measured=round(px_sep, 3),
                            threshold=th.answer_margin_min_px,
                        )
                    )

        elif spec.axis == AxisId.MULTI_PANEL_CROSS_REF:
            ref_pid = q["reference_panel"]
            ref_sid = q["reference_series"]
            ref_panel = panels_by_id[ref_pid]
            tf_ref = tf_by_panel[ref_pid]
            sr = next(x for x in ref_panel["series"] if x["label"] == ref_sid)
            vals = sorted((float(v) for v in sr["y_values"]), reverse=True)
            data_sep = vals[0] - vals[1]
            px_sep = data_sep * abs(tf_ref.y_scale)
            min_sep_px = px_sep
            tol_req = th.answer_margin_tol_multiplier * max(spec.abs_tol, spec.rel_tol * abs(vals[0]))
            if data_sep <= tol_req or px_sep <= th.answer_margin_min_px:
                diags.append(
                    OracleDiagnostic(
                        reason=RejectionReason.ANSWER_MARGIN_VIOLATION,
                        element_id=f"{ref_pid}::peak",
                        message=f"Reference peak separation too small: data_sep={data_sep:.3f}, px_sep={px_sep:.2f}px.",
                        measured=round(px_sep, 3),
                        threshold=th.answer_margin_min_px,
                    )
                )

        elif spec.axis == AxisId.NON_TEXTUAL_INFERENCE:
            panel = panels_by_id["inference_panel"]
            tf = tf_by_panel["inference_panel"]
            sr_a = panel["series"][0]
            sr_b = panel["series"][1]
            op = q.get("op", "peak_difference")
            pair_seps = [abs(float(a) - float(b)) for a, b in zip(sr_a["y_values"], sr_b["y_values"])]
            min_pair_px = min(pair_seps) * abs(tf.y_scale) if pair_seps else 0.0
            if op == "count_ge_threshold":
                thresh = float(q["threshold"])
                margins_px = [abs(float(y) - thresh) * abs(tf.y_scale) for y in sr_a["y_values"]]
                min_thresh_px = min(margins_px) if margins_px else 0.0
                min_sep_px = min(min_thresh_px, min_pair_px)
                if min_thresh_px <= th.answer_margin_min_px:
                    diags.append(
                        OracleDiagnostic(
                            reason=RejectionReason.ANSWER_MARGIN_VIOLATION,
                            element_id="inference_panel::threshold",
                            message=(
                                f"Series A point within {min_thresh_px:.2f}px of threshold "
                                f"(req > {th.answer_margin_min_px}px)."
                            ),
                            measured=round(min_thresh_px, 3),
                            threshold=th.answer_margin_min_px,
                        )
                    )
            elif op == "average_at_x":
                min_sep_px = min_pair_px
            else:
                vals_a = sorted((float(v) for v in sr_a["y_values"]), reverse=True)
                peak_sep_px = (vals_a[0] - vals_a[1]) * abs(tf.y_scale)
                min_sep_px = min(peak_sep_px, min_pair_px)
                tol_req = th.answer_margin_tol_multiplier * max(
                    spec.abs_tol, spec.rel_tol * max(vals_a[0], 1.0)
                )
                if peak_sep_px <= th.answer_margin_min_px or (vals_a[0] - vals_a[1]) <= tol_req:
                    diags.append(
                        OracleDiagnostic(
                            reason=RejectionReason.ANSWER_MARGIN_VIOLATION,
                            element_id="inference_panel::peak_gap",
                            message=f"Peak separation insufficient: data={vals_a[0]-vals_a[1]:.3f}, px={peak_sep_px:.2f}px.",
                            measured=round(peak_sep_px, 3),
                            threshold=th.answer_margin_min_px,
                        )
                    )

        return diags, {"min_answer_separation_px": round(min_sep_px, 3) if min_sep_px is not None else None}

    def _verify_directed_graph(
        self,
        rgb: np.ndarray,
        entry: RenderManifestEntry,
        spec: ProvisionalTaskSpec,
    ) -> tuple[list[OracleDiagnostic], dict[str, Any]]:
        diags: list[OracleDiagnostic] = []
        th = self.thresholds
        s = spec.structured_spec
        tf = entry.pixel_to_data[0]

        node_pos_data: dict[str, list[float]] = entry.visual_metadata.get("node_positions_data", {})
        node_elems = {el.label: el for el in entry.elements if el.kind == "node"}

        detected_nodes: set[str] = set()
        node_centers_px: dict[str, tuple[float, float]] = {}

        # 1. Independent node border ring & interior detection in RGB PNG.
        for node in s["nodes"]:
            nid = str(node["node_id"])
            is_start = bool(node.get("is_start", False))
            expected_border = "#2E7D32" if is_start else "#222222"

            if nid in node_pos_data:
                px, py = tf.data_to_pixel(node_pos_data[nid][0], node_pos_data[nid][1])
            elif nid in node_elems:
                px, py = node_elems[nid].bbox_px.center
            else:
                diags.append(
                    OracleDiagnostic(
                        reason=RejectionReason.MISSING_NODE,
                        element_id=nid,
                        message=f"Node {nid} missing from manifest geometry.",
                    )
                )
                continue

            node_centers_px[nid] = (px, py)
            r = th.graph_node_search_radius_px
            patch, _, _ = _crop_slice(rgb, px - r, py - r, px + r, py + r)
            matched = _color_match_mask(patch, expected_border, th.color_tolerance_rgb)
            if int(np.sum(matched)) < 12:
                diags.append(
                    OracleDiagnostic(
                        reason=RejectionReason.MISSING_NODE,
                        element_id=f"node::{nid}",
                        message=f"Node {nid} border ring not detected at expected pixel position ({px:.1f}, {py:.1f}).",
                        measured=int(np.sum(matched)),
                        threshold=12,
                    )
                )
            else:
                detected_nodes.add(nid)

        # 2. Independent pixel edge corridor detection along candidate Bezier arcs.
        detected_edges: list[tuple[str, str, bool]] = []
        for edge in s["edges"]:
            src, dst = str(edge["source"]), str(edge["target"])
            is_neg = bool(edge.get("is_negated", False))
            expected_color = "#D62728" if is_neg else "#1F77B4"

            if src not in node_centers_px or dst not in node_centers_px:
                diags.append(
                    OracleDiagnostic(
                        reason=RejectionReason.MISSING_EDGE,
                        element_id=f"edge::{src}->{dst}",
                        message="Edge endpoints missing.",
                    )
                )
                continue

            p0 = np.array(node_centers_px[src], dtype=np.float32)
            p2 = np.array(node_centers_px[dst], dtype=np.float32)
            best_cov = 0.0
            hw = th.graph_edge_corridor_half_width_px

            # Evaluate candidate arc curvatures corresponding to renderer arc3 geometry.
            for rad in (0.0, 0.08, -0.08, 0.22, -0.22):
                ctrl = 0.5 * (p0 + p2) + rad * np.array([-(p2[1] - p0[1]), (p2[0] - p0[0])], dtype=np.float32)
                hits = 0
                samples = 0
                for t in np.linspace(0.22, 0.78, 17):
                    pt = ((1 - t) ** 2) * p0 + 2 * (1 - t) * t * ctrl + (t ** 2) * p2
                    patch, _, _ = _crop_slice(rgb, pt[0] - hw, pt[1] - hw, pt[0] + hw, pt[1] + hw)
                    samples += 1
                    if int(np.sum(_color_match_mask(patch, expected_color, th.color_tolerance_rgb))) > 0:
                        hits += 1
                cov = hits / max(samples, 1)
                if cov > best_cov:
                    best_cov = cov

            if best_cov < th.graph_edge_min_coverage:
                diags.append(
                    OracleDiagnostic(
                        reason=RejectionReason.MISSING_EDGE,
                        element_id=f"edge::{src}->{dst}",
                        message=f"Edge {src}->{dst} ({expected_color}) not detected in PNG (cov={best_cov:.2f}).",
                        measured=round(best_cov, 3),
                        threshold=th.graph_edge_min_coverage,
                    )
                )
            else:
                detected_edges.append((src, dst, is_neg))

        # 3. Verify pixel-detected graph connectivity from start_node over target_hops.
        start_node = str(s.get("start_node", ""))
        target_hops = int(s.get("target_hops", 1))
        g = nx.DiGraph()
        g.add_nodes_from(detected_nodes)
        for src, dst, _ in detected_edges:
            if src in detected_nodes and dst in detected_nodes:
                g.add_edge(src, dst)

        reachable_at_hops = False
        if start_node in g:
            lengths = nx.single_source_shortest_path_length(g, start_node)
            # Also check any simple path of exact length target_hops exists in pixel-detected graph.
            for target_nid in detected_nodes:
                if target_nid == start_node:
                    continue
                for path in nx.all_simple_paths(g, start_node, target_nid, cutoff=target_hops):
                    if len(path) - 1 == target_hops:
                        reachable_at_hops = True
                        break
                if reachable_at_hops:
                    break

        if not reachable_at_hops:
            diags.append(
                OracleDiagnostic(
                    reason=RejectionReason.GRAPH_DISCONNECTED,
                    element_id=start_node,
                    message=f"No pixel-verified path of {target_hops} hops found from {start_node}.",
                )
            )

        return diags, {
            "detected_nodes": len(detected_nodes),
            "expected_nodes": len(s["nodes"]),
            "detected_edges": len(detected_edges),
            "expected_edges": len(s["edges"]),
            "reachable_at_target_hops": reachable_at_hops,
        }

    def verify_case(
        self,
        entry: RenderManifestEntry,
        spec: ProvisionalTaskSpec,
        repo_root: Path | None = None,
    ) -> OracleResult:
        """Verify one rendered image + manifest entry against its task specification."""
        if entry.task_id != spec.task_id or entry.axis != spec.axis or entry.tier != spec.tier:
            diag = OracleDiagnostic(
                reason=RejectionReason.INVALID_IMAGE_OR_MANIFEST,
                message=(
                    f"Manifest/spec identity mismatch: entry=({entry.task_id}, {entry.axis}, {entry.tier}) "
                    f"!= spec=({spec.task_id}, {spec.axis}, {spec.tier})."
                ),
            )
            return OracleResult(
                task_id=spec.task_id,
                axis=spec.axis,
                tier=spec.tier,
                seed=spec.seed,
                image_path=entry.image_path,
                outcome=OracleOutcome.ERROR,
                rejection_reasons=[RejectionReason.INVALID_IMAGE_OR_MANIFEST],
                diagnostics=[diag],
                has_mismatch=False,
                integration_status=spec.integration_status,
                provisional=not spec.benchmark_valid,
                benchmark_valid=spec.benchmark_valid,
            )

        img_path = self._resolve_image_path(entry, repo_root)
        rgb, sha_ok, load_diags = self._load_png_rgb(entry, img_path)
        if rgb is None:
            return OracleResult(
                task_id=spec.task_id,
                axis=spec.axis,
                tier=spec.tier,
                seed=spec.seed,
                image_path=entry.image_path,
                outcome=OracleOutcome.ERROR,
                rejection_reasons=[d.reason for d in load_diags],
                diagnostics=load_diags,
                has_mismatch=False,
                sha256_matches_manifest=sha_ok,
                integration_status=spec.integration_status,
                provisional=not spec.benchmark_valid,
                benchmark_valid=spec.benchmark_valid,
            )

        diags: list[OracleDiagnostic] = []
        diags.extend(self._check_transforms(entry))
        diags.extend(self._check_geometry_and_labels(entry))

        if spec.axis == AxisId.DIRECTED_GRAPH_TRACING:
            domain_diags, metrics = self._verify_directed_graph(rgb, entry, spec)
        else:
            domain_diags, metrics = self._verify_chart(rgb, entry, spec)
        diags.extend(domain_diags)

        reasons = list(dict.fromkeys(d.reason for d in diags))
        has_mismatch = any(r in _MISMATCH_REASONS for r in reasons)
        outcome = OracleOutcome.PASS if not reasons else OracleOutcome.REJECT

        return OracleResult(
            task_id=spec.task_id,
            axis=spec.axis,
            tier=spec.tier,
            seed=spec.seed,
            image_path=entry.image_path,
            outcome=outcome,
            rejection_reasons=reasons,
            diagnostics=diags,
            has_mismatch=has_mismatch,
            sha256_matches_manifest=sha_ok,
            metrics=metrics,
            integration_status=spec.integration_status,
            provisional=not spec.benchmark_valid,
            benchmark_valid=spec.benchmark_valid,
        )

    def verify_batch(
        self,
        entries: Sequence[RenderManifestEntry],
        specs_by_id: dict[str, ProvisionalTaskSpec],
        repo_root: Path | None = None,
    ) -> OracleBatchReport:
        """Verify a batch of rendered images and aggregate reject & mismatch rates by axis/tier."""
        results: list[OracleResult] = []
        for entry in entries:
            spec = specs_by_id.get(entry.task_id)
            if spec is None:
                results.append(
                    OracleResult(
                        task_id=entry.task_id,
                        axis=entry.axis,
                        tier=entry.tier,
                        seed=entry.seed,
                        image_path=entry.image_path,
                        outcome=OracleOutcome.ERROR,
                        rejection_reasons=[RejectionReason.INVALID_IMAGE_OR_MANIFEST],
                        diagnostics=[
                            OracleDiagnostic(
                                reason=RejectionReason.INVALID_IMAGE_OR_MANIFEST,
                                message=f"No matching ProvisionalTaskSpec for task_id={entry.task_id!r}.",
                            )
                        ],
                        integration_status=entry.integration_status,
                        provisional=entry.provisional,
                        benchmark_valid=entry.benchmark_valid,
                    )
                )
                continue
            results.append(self.verify_case(entry, spec, repo_root=repo_root))

        return summarize_oracle_results(results)


def _bucket_stats(bucket: list[OracleResult]) -> dict[str, Any]:
    n = len(bucket)
    if n == 0:
        return {"total": 0, "pass": 0, "reject": 0, "error": 0, "reject_rate": 0.0, "mismatch_rate": 0.0}
    p = sum(1 for r in bucket if r.outcome == OracleOutcome.PASS)
    rej = sum(1 for r in bucket if r.outcome == OracleOutcome.REJECT)
    err = sum(1 for r in bucket if r.outcome == OracleOutcome.ERROR)
    mis = sum(1 for r in bucket if r.has_mismatch)
    return {
        "total": n,
        "pass": p,
        "reject": rej,
        "error": err,
        "reject_rate": round(rej / n, 4),
        "mismatch_rate": round(mis / n, 4),
    }


def summarize_oracle_results(results: Sequence[OracleResult]) -> OracleBatchReport:
    """Compute aggregate oracle reject rate and mismatch rate by axis and tier."""
    by_axis_map: dict[int, list[OracleResult]] = defaultdict(list)
    by_tier_map: dict[int, list[OracleResult]] = defaultdict(list)
    by_cell_map: dict[str, list[OracleResult]] = defaultdict(list)
    reason_counts: Counter[str] = Counter()

    for res in results:
        by_axis_map[res.axis.value].append(res)
        by_tier_map[res.tier.value].append(res)
        by_cell_map[f"axis_{res.axis.value}_tier_{res.tier.value}"].append(res)
        for reason in res.rejection_reasons:
            reason_counts[reason.value] += 1

    total = len(results)
    p = sum(1 for r in results if r.outcome == OracleOutcome.PASS)
    rej = sum(1 for r in results if r.outcome == OracleOutcome.REJECT)
    err = sum(1 for r in results if r.outcome == OracleOutcome.ERROR)
    mis = sum(1 for r in results if r.has_mismatch)
    all_valid = bool(results) and all(r.benchmark_valid for r in results)

    return OracleBatchReport(
        total_checked=total,
        pass_count=p,
        reject_count=rej,
        error_count=err,
        reject_rate=round(rej / total, 4) if total else 0.0,
        mismatch_rate=round(mis / total, 4) if total else 0.0,
        by_axis={ax: _bucket_stats(b) for ax, b in sorted(by_axis_map.items())},
        by_tier={tr: _bucket_stats(b) for tr, b in sorted(by_tier_map.items())},
        by_axis_tier={k: _bucket_stats(b) for k, b in sorted(by_cell_map.items())},
        rejection_reason_counts=dict(sorted(reason_counts.items())),
        integration_status="VERIFIED_TASK1" if all_valid else PROVISIONAL_BANNER,
        provisional=not all_valid,
        benchmark_valid=all_valid,
        results=list(results),
    )
