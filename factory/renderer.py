"""Task 3: Deterministic Procedural Visual Renderer for PrismEval.

Renders Task 2 `ProvisionalTaskSpec` definitions into reproducible PNG images
using Matplotlib (Agg canvas) and Pillow with bundled DejaVu fonts, and produces
structured render manifests with pixel-to-data transforms and bounding boxes for
Task 4 verification.

Strict boundaries:
- Does not implement Task 4 (Pixel Oracle / Guardrails) or Task 5 (Controls / Twins).
- Does not modify Task 1 provisional status or mark unverified cases benchmark-valid.
- Rejects unsupported or malformed specifications explicitly (never substitutes visuals).
"""

from __future__ import annotations

import hashlib
import io
import math
import re
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import networkx as nx
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from matplotlib.ticker import AutoMinorLocator, MaxNLocator
from PIL import Image
from pydantic import BaseModel, Field, field_validator

from factory.eval_schemas import AxisId, DifficultyTier
from factory.task1_adapter import PROVISIONAL_BANNER
from factory.variation_engine import ProvisionalTaskSpec

_FONTS_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
DEFAULT_FONT_REGULAR = _FONTS_DIR / "DejaVuSans.ttf"
DEFAULT_FONT_BOLD = _FONTS_DIR / "DejaVuSans-Bold.ttf"
DEFAULT_FONT_MONO = _FONTS_DIR / "DejaVuSansMono.ttf"

_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_SUPPORTED_CHART_KINDS = {"line", "bar", "scatter"}


class RendererError(RuntimeError):
    """Base error for Task 3 deterministic rendering."""


class MissingFontError(RendererError, FileNotFoundError):
    """Raised when a required bundled font file cannot be found."""


class RenderValidationError(RendererError, ValueError):
    """Raised when a task specification is malformed or violates axis constraints."""


class UnsupportedAxisError(RenderValidationError):
    """Raised when an unsupported AxisId is passed to the renderer."""


class RendererConfig(BaseModel):
    """Deterministic canvas, DPI, and bundled font configuration."""

    width_px: int = Field(default=1200, ge=320, le=4096)
    height_px: int = Field(default=800, ge=240, le=4096)
    dpi: int = Field(default=100, ge=50, le=300)
    background_color: str = "#FFFFFF"
    font_regular_path: str = str(DEFAULT_FONT_REGULAR)
    font_bold_path: str = str(DEFAULT_FONT_BOLD)
    font_mono_path: str = str(DEFAULT_FONT_MONO)

    @field_validator("background_color")
    @classmethod
    def _validate_bg(cls, value: str) -> str:
        if not _HEX_COLOR_RE.match(value):
            raise ValueError(f"background_color must be #RRGGBB hex, got {value!r}.")
        return value


class BoundingBoxPx(BaseModel):
    """Top-left-origin image pixel bounding box: 0 <= x0 <= x1, 0 <= y0 <= y1."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)

    def is_within_canvas(self, width_px: int, height_px: int, margin: float = 0.0) -> bool:
        return (
            self.x0 >= -margin
            and self.y0 >= -margin
            and self.x1 <= width_px + margin
            and self.y1 <= height_px + margin
        )


class PanelTransform(BaseModel):
    """Affine transform between data coordinates and top-left image pixel coordinates."""

    panel_id: str
    axes_bbox_px: BoundingBoxPx
    data_xlim: tuple[float, float]
    data_ylim: tuple[float, float]
    x_scale: float
    x_offset: float
    y_scale: float
    y_offset: float

    def data_to_pixel(self, dx: float, dy: float) -> tuple[float, float]:
        return (self.x_scale * dx + self.x_offset, self.y_scale * dy + self.y_offset)

    def pixel_to_data(self, px: float, py: float) -> tuple[float, float]:
        if abs(self.x_scale) < 1e-12 or abs(self.y_scale) < 1e-12:
            raise RendererError("Degenerate zero-scale PanelTransform.")
        return ((px - self.x_offset) / self.x_scale, (py - self.y_offset) / self.y_scale)


class PlottedElementBBox(BaseModel):
    """Bounding box and metadata for a single rendered visual element."""

    element_id: str
    kind: str
    panel_id: str
    label: str = ""
    color_hex: str = ""
    bbox_px: BoundingBoxPx
    data_coords: tuple[float, float] | None = None


class RenderManifestEntry(BaseModel):
    """Structured render manifest record for one rendered image."""

    task_id: str
    axis: AxisId
    tier: DifficultyTier
    seed: int
    image_path: str
    image_sha256: str
    width_px: int
    height_px: int
    dpi: int
    pixel_to_data: list[PanelTransform]
    elements: list[PlottedElementBBox]
    visual_metadata: dict[str, Any] = Field(default_factory=dict)
    integration_status: str = PROVISIONAL_BANNER
    provisional: bool = True
    benchmark_valid: bool = False


class RenderManifest(BaseModel):
    """Batch manifest produced by `ProceduralRenderer.render_suite()`."""

    total_rendered: int
    integration_status: str = PROVISIONAL_BANNER
    provisional: bool = True
    benchmark_valid: bool = False
    entries: list[RenderManifestEntry]

    def save_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [entry.model_dump_json() for entry in self.entries]
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load_jsonl(cls, path: Path) -> list[RenderManifestEntry]:
        entries: list[RenderManifestEntry] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                entries.append(RenderManifestEntry.model_validate_json(stripped))
        return entries


def _resolve_fonts(cfg: RendererConfig) -> tuple[FontProperties, FontProperties, FontProperties]:
    """Load bundled DejaVu fonts strictly without silent fallback."""
    paths = [
        ("regular", Path(cfg.font_regular_path)),
        ("bold", Path(cfg.font_bold_path)),
        ("mono", Path(cfg.font_mono_path)),
    ]
    for role, path in paths:
        if not path.is_file():
            raise MissingFontError(
                f"Required bundled {role} font missing at {str(path)!r}. "
                "Silent font fallback is disabled."
            )
    return (
        FontProperties(fname=str(paths[0][1])),
        FontProperties(fname=str(paths[1][1])),
        FontProperties(fname=str(paths[2][1])),
    )


def _validate_hex_color(value: Any, context: str) -> str:
    if not isinstance(value, str) or not _HEX_COLOR_RE.match(value):
        raise RenderValidationError(f"Invalid hex color in {context}: {value!r}")
    return value


def _validate_panel_spec(panel: Any, axis: AxisId, idx: int) -> None:
    if not isinstance(panel, dict):
        raise RenderValidationError(f"Panel[{idx}] must be a dict.")
    for req in ("panel_id", "title", "series"):
        if req not in panel:
            raise RenderValidationError(f"Panel[{idx}] missing required field {req!r}.")
    if axis == AxisId.NON_TEXTUAL_INFERENCE and panel.get("show_value_labels", False) is True:
        raise RenderValidationError(
            "Axis 4 (NON_TEXTUAL_INFERENCE) forbids show_value_labels=True."
        )
    series_list = panel["series"]
    if not isinstance(series_list, list) or not series_list:
        raise RenderValidationError(f"Panel[{idx}] must contain a non-empty 'series' list.")
    for s_idx, series in enumerate(series_list):
        if not isinstance(series, dict):
            raise RenderValidationError(f"Panel[{idx}].series[{s_idx}] must be a dict.")
        for req in ("series_id", "label", "color_hex", "x_values", "y_values"):
            if req not in series:
                raise RenderValidationError(
                    f"Panel[{idx}].series[{s_idx}] missing required field {req!r}."
                )
        _validate_hex_color(series["color_hex"], f"Panel[{idx}].series[{s_idx}].color_hex")
        x_vals = series["x_values"]
        y_vals = series["y_values"]
        if not isinstance(x_vals, list) or not isinstance(y_vals, list) or not x_vals:
            raise RenderValidationError(
                f"Panel[{idx}].series[{s_idx}] must have non-empty x_values and y_values lists."
            )
        if len(x_vals) != len(y_vals):
            raise RenderValidationError(
                f"Panel[{idx}].series[{s_idx}] length mismatch: len(x_values)={len(x_vals)} != len(y_values)={len(y_vals)}."
            )
        for y in y_vals:
            if isinstance(y, bool) or not isinstance(y, (int, float)) or not math.isfinite(float(y)):
                raise RenderValidationError(
                    f"Panel[{idx}].series[{s_idx}] contains non-finite numeric y value: {y!r}."
                )


def validate_task_spec(spec: ProvisionalTaskSpec) -> None:
    """Explicitly reject malformed or unsupported task specifications."""
    try:
        axis = AxisId(spec.axis)
    except ValueError as exc:
        raise UnsupportedAxisError(f"Unsupported axis: {spec.axis!r}") from exc
    try:
        DifficultyTier(spec.tier)
    except ValueError as exc:
        raise RenderValidationError(f"Unsupported difficulty tier: {spec.tier!r}") from exc

    s = spec.structured_spec
    if not isinstance(s, dict):
        raise RenderValidationError("structured_spec must be a dictionary.")

    if axis == AxisId.DIRECTED_GRAPH_TRACING:
        nodes = s.get("nodes")
        edges = s.get("edges")
        if not isinstance(nodes, list) or len(nodes) < 2:
            raise RenderValidationError("Axis 5 requires at least 2 nodes in structured_spec['nodes'].")
        if not isinstance(edges, list) or not edges:
            raise RenderValidationError("Axis 5 requires non-empty structured_spec['edges'].")
        node_ids: set[str] = set()
        for n_idx, node in enumerate(nodes):
            if not isinstance(node, dict) or "node_id" not in node or "label" not in node:
                raise RenderValidationError(f"Axis 5 node[{n_idx}] missing node_id or label.")
            node_ids.add(str(node["node_id"]))
        for e_idx, edge in enumerate(edges):
            if not isinstance(edge, dict) or "source" not in edge or "target" not in edge:
                raise RenderValidationError(f"Axis 5 edge[{e_idx}] missing source or target.")
            if str(edge["source"]) not in node_ids or str(edge["target"]) not in node_ids:
                raise RenderValidationError(
                    f"Axis 5 edge[{e_idx}] references unknown node: {edge['source']} -> {edge['target']}."
                )
        return

    panels = s.get("panels")
    if not isinstance(panels, list) or not panels:
        raise RenderValidationError(f"Axis {axis.value} requires a non-empty 'panels' list.")
    if axis == AxisId.MULTI_PANEL_CROSS_REF and len(panels) < 2:
        raise RenderValidationError("Axis 2 (MULTI_PANEL_CROSS_REF) requires at least 2 panels.")

    default_kind = s.get("chart_kind", "line")
    for idx, panel in enumerate(panels):
        _validate_panel_spec(panel, axis, idx)
        kind = panel.get("chart_kind", default_kind)
        if kind not in _SUPPORTED_CHART_KINDS:
            raise RenderValidationError(f"Unsupported chart_kind {kind!r} in panel[{idx}].")


def _disp_bbox_to_px(x0: float, y0: float, x1: float, y1: float, height_px: int) -> BoundingBoxPx:
    """Convert Matplotlib bottom-origin display bbox to top-left image pixel bbox."""
    return BoundingBoxPx(
        x0=round(float(x0), 2),
        y0=round(float(height_px) - float(y1), 2),
        x1=round(float(x1), 2),
        y1=round(float(height_px) - float(y0), 2),
    )


def _compute_panel_transform(ax: Axes, panel_id: str, renderer: Any, height_px: int) -> PanelTransform:
    """Compute exact affine pixel-to-data transform from Matplotlib Axes."""
    ax_disp = ax.get_window_extent(renderer=renderer)
    axes_bbox = _disp_bbox_to_px(ax_disp.x0, ax_disp.y0, ax_disp.x1, ax_disp.y1, height_px)

    p0_disp = ax.transData.transform((0.0, 0.0))
    p1_disp = ax.transData.transform((1.0, 1.0))

    x_scale = float(p1_disp[0] - p0_disp[0])
    x_offset = float(p0_disp[0])
    # Flip Y from bottom-origin display coords to top-left image pixel coords.
    p0_py = float(height_px) - float(p0_disp[1])
    p1_py = float(height_px) - float(p1_disp[1])
    y_scale = float(p1_py - p0_py)
    y_offset = p0_py

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    return PanelTransform(
        panel_id=panel_id,
        axes_bbox_px=axes_bbox,
        data_xlim=(round(float(xlim[0]), 6), round(float(xlim[1]), 6)),
        data_ylim=(round(float(ylim[0]), 6), round(float(ylim[1]), 6)),
        x_scale=x_scale,
        x_offset=x_offset,
        y_scale=y_scale,
        y_offset=y_offset,
    )


def _data_point_bbox(
    ax: Axes, dx: float, dy: float, half_px: float, height_px: int
) -> BoundingBoxPx:
    disp_x, disp_y = ax.transData.transform((dx, dy))
    px = float(disp_x)
    py = float(height_px) - float(disp_y)
    return BoundingBoxPx(
        x0=round(px - half_px, 2),
        y0=round(py - half_px, 2),
        x1=round(px + half_px, 2),
        y1=round(py + half_px, 2),
    )


def _format_xy_axis_ticks(
    ax: Axes,
    x_values: Sequence[Any],
    is_dense: bool,
    font_reg: FontProperties,
    font_bold: FontProperties,
) -> list[float]:
    """Configure readable X/Y ticks and return numeric x-positions."""
    if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in x_values):
        x_nums = [float(x) for x in x_values]
        if is_dense:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        else:
            ax.set_xticks(x_nums)
    else:
        x_nums = [float(i) for i in range(len(x_values))]
        ax.set_xticks(x_nums)
        ax.set_xticklabels([str(x) for x in x_values], fontproperties=font_reg, fontsize=9)

    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontproperties(font_reg)
        lbl.set_fontsize(9 if not is_dense else 8)
    ax.title.set_fontproperties(font_bold)
    ax.xaxis.label.set_fontproperties(font_reg)
    ax.yaxis.label.set_fontproperties(font_reg)
    return x_nums


def _plot_xy_panel(
    ax: Axes,
    panel: dict[str, Any],
    chart_kind: str,
    axis: AxisId,
    query_params: dict[str, Any],
    font_reg: FontProperties,
    font_bold: FontProperties,
    ylim_override: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Draw a single XY panel (line/bar/scatter) and return deferred artist handles."""
    series_list: list[dict[str, Any]] = panel["series"]
    legend_order: list[int] | None = panel.get("legend_order")
    is_dense = axis == AxisId.DENSE_OVERLAP_GRID

    first_x = series_list[0]["x_values"]
    x_nums = _format_xy_axis_ticks(ax, first_x, is_dense, font_reg, font_bold)

    if ylim_override is not None:
        y_lo, y_hi = float(ylim_override[0]), float(ylim_override[1])
    else:
        all_y = [float(y) for s in series_list for y in s["y_values"]]
        y_min = panel.get("y_min")
        y_max = panel.get("y_max")
        y_lo = float(y_min) if y_min is not None else (0.0 if min(all_y) >= 0 else min(all_y) - 8.0)
        y_hi = float(y_max) if y_max is not None else max(all_y) + 10.0
        if y_hi <= y_lo:
            y_hi = y_lo + 10.0

        if axis == AxisId.COUNTER_PRIOR_LEGEND and query_params.get("op") == "first_to_reach_threshold":
            thresh = float(query_params["threshold"])
            y_lo = min(y_lo, thresh - 5.0)
            y_hi = max(y_hi, thresh + 8.0)

    ax.set_ylim(y_lo, y_hi)
    ax.set_title(str(panel["title"]), fontproperties=font_bold, fontsize=11, pad=8)
    ax.set_xlabel(str(panel.get("x_label", "")), fontproperties=font_reg, fontsize=10)
    ax.set_ylabel(str(panel.get("y_label", "")), fontproperties=font_reg, fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if is_dense:
        density = int(panel.get("grid_density", 1))
        ax.yaxis.set_minor_locator(AutoMinorLocator(density + 1))
        ax.grid(True, which="major", linestyle="-", linewidth=0.7, alpha=0.55, color="#888888")
        ax.grid(True, which="minor", linestyle=":", linewidth=0.5, alpha=0.4, color="#BBBBBB")
    else:
        ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.45, color="#B0B0B0")

    plotted_bars: list[tuple[str, str, str, Rectangle, float, float]] = []
    plotted_points: list[tuple[str, str, str, list[tuple[float, float]]]] = []

    if chart_kind == "bar":
        n_s = len(series_list)
        total_w = 0.78
        bar_w = total_w / n_s
        x_arr = np.asarray(x_nums, dtype=float)
        for s_idx, s in enumerate(series_list):
            offset = (s_idx - (n_s - 1) / 2.0) * bar_w
            xs = x_arr + offset
            ys = [float(v) for v in s["y_values"]]
            rects = ax.bar(
                xs,
                ys,
                width=bar_w * 0.92,
                color=s["color_hex"],
                edgecolor="#222222",
                linewidth=0.6,
                label=s["label"],
                zorder=3,
            )
            for rect, dx, dy in zip(rects, xs, ys):
                plotted_bars.append(
                    (s["series_id"], s["label"], s["color_hex"], rect, float(dx), float(dy))
                )
        ax.set_xlim(min(x_nums) - 0.65, max(x_nums) + 0.65)
    else:
        if len(x_nums) > 1:
            pad_x = (max(x_nums) - min(x_nums)) * 0.04
            ax.set_xlim(min(x_nums) - pad_x, max(x_nums) + pad_x)
        for s in series_list:
            ys = [float(v) for v in s["y_values"]]
            marker = s.get("marker") or "o"
            linestyle = s.get("linestyle", "solid") if chart_kind == "line" else "none"
            ax.plot(
                x_nums,
                ys,
                color=s["color_hex"],
                linestyle=linestyle,
                linewidth=1.8 if is_dense else 2.2,
                marker=marker,
                markersize=4.5 if is_dense else 6.0,
                label=s["label"],
                zorder=3,
            )
            plotted_points.append(
                (s["series_id"], s["label"], s["color_hex"], list(zip(x_nums, ys)))
            )

    if axis == AxisId.COUNTER_PRIOR_LEGEND and query_params.get("op") == "first_to_reach_threshold":
        thresh = float(query_params["threshold"])
        ax.axhline(thresh, color="#444444", linestyle="--", linewidth=1.2, zorder=2)
        ax.text(
            ax.get_xlim()[0],
            thresh,
            f" threshold={thresh:g}",
            va="bottom",
            ha="left",
            fontproperties=font_reg,
            fontsize=8,
            color="#333333",
            bbox={"facecolor": "#FFFFFF", "alpha": 0.75, "edgecolor": "none", "pad": 1.0},
        )

    handles, labels = ax.get_legend_handles_labels()
    if legend_order and len(legend_order) == len(handles):
        handles = [handles[i] for i in legend_order]
        labels = [labels[i] for i in legend_order]

    legend = ax.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        frameon=True,
        facecolor="#FAFAFA",
        edgecolor="#CCCCCC",
        prop=font_reg,
        fontsize=8 if len(labels) >= 5 else 9,
    )

    return {
        "panel_id": panel["panel_id"],
        "ax": ax,
        "legend": legend,
        "bars": plotted_bars,
        "points": plotted_points,
        "legend_bindings": {s["label"]: s["color_hex"] for s in series_list},
    }


def _extract_xy_elements(
    panel_info: dict[str, Any],
    renderer: Any,
    height_px: int,
) -> tuple[list[PlottedElementBBox], PanelTransform]:
    """Extract bounding boxes and affine transform after `fig.canvas.draw()`."""
    ax: Axes = panel_info["ax"]
    panel_id: str = panel_info["panel_id"]
    transform = _compute_panel_transform(ax, panel_id, renderer, height_px)
    elements: list[PlottedElementBBox] = [
        PlottedElementBBox(
            element_id=f"{panel_id}::axes",
            kind="axes",
            panel_id=panel_id,
            label=panel_id,
            bbox_px=transform.axes_bbox_px,
        )
    ]

    title_bb = ax.title.get_window_extent(renderer=renderer)
    elements.append(
        PlottedElementBBox(
            element_id=f"{panel_id}::title",
            kind="title",
            panel_id=panel_id,
            label=ax.get_title(),
            bbox_px=_disp_bbox_to_px(title_bb.x0, title_bb.y0, title_bb.x1, title_bb.y1, height_px),
        )
    )

    legend = panel_info["legend"]
    leg_frame = legend.get_window_extent(renderer=renderer)
    elements.append(
        PlottedElementBBox(
            element_id=f"{panel_id}::legend",
            kind="legend_box",
            panel_id=panel_id,
            bbox_px=_disp_bbox_to_px(leg_frame.x0, leg_frame.y0, leg_frame.x1, leg_frame.y1, height_px),
        )
    )
    bindings: dict[str, str] = panel_info["legend_bindings"]
    for idx, (patch, txt) in enumerate(zip(legend.get_patches() or legend.legend_handles, legend.get_texts())):
        lbl_str = txt.get_text()
        color_hex = bindings.get(lbl_str, "")
        txt_bb = txt.get_window_extent(renderer=renderer)
        elements.append(
            PlottedElementBBox(
                element_id=f"{panel_id}::legend_label::{idx}",
                kind="legend_label",
                panel_id=panel_id,
                label=lbl_str,
                color_hex=color_hex,
                bbox_px=_disp_bbox_to_px(txt_bb.x0, txt_bb.y0, txt_bb.x1, txt_bb.y1, height_px),
            )
        )
        if hasattr(patch, "get_window_extent"):
            sw_bb = patch.get_window_extent(renderer=renderer)
            elements.append(
                PlottedElementBBox(
                    element_id=f"{panel_id}::legend_swatch::{idx}",
                    kind="legend_swatch",
                    panel_id=panel_id,
                    label=lbl_str,
                    color_hex=color_hex,
                    bbox_px=_disp_bbox_to_px(sw_bb.x0, sw_bb.y0, sw_bb.x1, sw_bb.y1, height_px),
                )
            )

    for b_idx, (sid, lbl, color_hex, rect, dx, dy) in enumerate(panel_info["bars"]):
        bb = rect.get_window_extent(renderer=renderer)
        elements.append(
            PlottedElementBBox(
                element_id=f"{panel_id}::bar::{sid}::{b_idx}",
                kind="bar",
                panel_id=panel_id,
                label=lbl,
                color_hex=color_hex,
                bbox_px=_disp_bbox_to_px(bb.x0, bb.y0, bb.x1, bb.y1, height_px),
                data_coords=(dx, dy),
            )
        )

    for sid, lbl, color_hex, pts in panel_info["points"]:
        for p_idx, (dx, dy) in enumerate(pts):
            elements.append(
                PlottedElementBBox(
                    element_id=f"{panel_id}::point::{sid}::{p_idx}",
                    kind="point",
                    panel_id=panel_id,
                    label=lbl,
                    color_hex=color_hex,
                    bbox_px=_data_point_bbox(ax, dx, dy, half_px=5.0, height_px=height_px),
                    data_coords=(dx, dy),
                )
            )

    return elements, transform


def _render_directed_graph_figure(
    fig: Figure,
    spec: ProvisionalTaskSpec,
    font_reg: FontProperties,
    font_bold: FontProperties,
    font_mono: FontProperties,
    height_px: int,
) -> tuple[list[PanelTransform], list[PlottedElementBBox], dict[str, Any]]:
    """Render Axis 5 directed graph using deterministic layered layout."""
    s = spec.structured_spec
    nodes_raw: list[dict[str, Any]] = s["nodes"]
    edges_raw: list[dict[str, Any]] = s["edges"]

    graph = nx.DiGraph()
    for node in nodes_raw:
        graph.add_node(node["node_id"], **node)
    for edge in edges_raw:
        graph.add_edge(edge["source"], edge["target"], **edge)

    by_layer: dict[int, list[dict[str, Any]]] = {}
    for node in nodes_raw:
        by_layer.setdefault(int(node.get("layer", 0)), []).append(node)

    max_layer = max(by_layer.keys()) if by_layer else 1
    pos: dict[str, tuple[float, float]] = {}
    for layer_idx, layer_nodes in sorted(by_layer.items()):
        count = len(layer_nodes)
        for pos_idx, node in enumerate(layer_nodes):
            x_coord = float(layer_idx) * 2.2
            # Center vertically around 0 with deterministic stagger.
            y_coord = (count - 1) / 2.0 - float(pos_idx)
            y_coord = y_coord * 1.6 + (0.18 if layer_idx % 2 == 1 else 0.0)
            pos[node["node_id"]] = (x_coord, y_coord)

    ax = fig.add_axes([0.05, 0.08, 0.90, 0.82])
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 1.2, max(xs) + 1.2)
    ax.set_ylim(min(ys) - 1.5, max(ys) + 1.5)
    ax.axis("off")
    title_text = ax.set_title(
        f"Directed Graph Trace ({spec.task_id} | Target Hops: {s.get('target_hops', '?')})",
        fontproperties=font_bold,
        fontsize=12,
        pad=10,
    )

    def _bezier_pt(x0: float, y0: float, x1: float, y1: float, rad: float, t: float) -> tuple[float, float]:
        cx = 0.5 * (x0 + x1) + rad * (y1 - y0)
        cy = 0.5 * (y0 + y1) - rad * (x1 - x0)
        bx = ((1 - t) ** 2) * x0 + 2 * (1 - t) * t * cx + (t ** 2) * x1
        by = ((1 - t) ** 2) * y0 + 2 * (1 - t) * t * cy + (t ** 2) * y1
        return bx, by

    edge_label_artists: list[tuple[str, str, Any]] = []
    placed_label_centers: list[tuple[float, float]] = []
    node_centers_data = list(pos.values())
    seen_pair_offsets: dict[tuple[str, str], int] = {}
    for e_idx, edge in enumerate(edges_raw):
        src, dst = edge["source"], edge["target"]
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        pair_key = (min(src, dst), max(src, dst))
        count_seen = seen_pair_offsets.get(pair_key, 0)
        seen_pair_offsets[pair_key] = count_seen + 1

        is_neg = bool(edge.get("is_negated", False))
        # Curve skip-layer or multi-edges to prevent overlap through intermediate nodes.
        layer_diff = abs(int(graph.nodes[dst].get("layer", 0)) - int(graph.nodes[src].get("layer", 0)))
        base_rad = 0.24 * (1 if (e_idx + count_seen) % 2 == 0 else -1) if layer_diff > 1 or count_seen > 0 else 0.10

        # Choose deterministic (rad, t) minimizing overlap with nodes and previously placed edge pills.
        best_choice = (base_rad, 0.5)
        best_score = -1.0
        for cand_rad in (base_rad, -base_rad, base_rad * 1.4, -base_rad * 1.4):
            for cand_t in (0.5, 0.36, 0.64, 0.28, 0.72):
                mx_c, my_c = _bezier_pt(x0, y0, x1, y1, cand_rad, cand_t)
                min_node_dist = min(
                    math.hypot((mx_c - nx_p) * 0.65, my_c - ny_p) for nx_p, ny_p in node_centers_data
                )
                min_lbl_dist = (
                    min(math.hypot((mx_c - lx) * 0.55, (my_c - ly) * 1.1) for lx, ly in placed_label_centers)
                    if placed_label_centers
                    else 99.0
                )
                # Penalize positions too close to node circles or existing label pills.
                score = min(min_node_dist, min_lbl_dist)
                if min_node_dist >= 0.45 and min_lbl_dist >= 0.55:
                    best_choice = (cand_rad, cand_t)
                    best_score = score
                    break
                if score > best_score:
                    best_score = score
                    best_choice = (cand_rad, cand_t)
            else:
                continue
            break

        rad, label_t = best_choice
        color_hex = "#D62728" if is_neg else "#1F77B4"
        linestyle = "--" if is_neg else "-"

        arrow = FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=8,head_width=5",
            linewidth=1.8,
            linestyle=linestyle,
            color=color_hex,
            shrinkA=22,
            shrinkB=22,
            zorder=2,
        )
        ax.add_patch(arrow)

        mx, my = _bezier_pt(x0, y0, x1, y1, rad, label_t)
        placed_label_centers.append((mx, my))
        cond_lbl = str(edge.get("condition_label", ""))
        prefix = "! " if is_neg else ""
        pill = f"{prefix}{cond_lbl} ({edge.get('weight', 1)})".strip()
        txt = ax.text(
            mx,
            my,
            pill,
            ha="center",
            va="center",
            fontproperties=font_mono,
            fontsize=7.0,
            color="#8B0000" if is_neg else "#111111",
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "#FFF3F3" if is_neg else "#F4F8FB",
                "edgecolor": color_hex,
                "linewidth": 0.8,
            },
            zorder=4,
        )
        edge_label_artists.append((f"{src}->{dst}", color_hex, txt))

    node_artists: list[tuple[str, str, Circle, tuple[float, float]]] = []
    for node in nodes_raw:
        nid = node["node_id"]
        nx_pos, ny_pos = pos[nid]
        is_start = bool(node.get("is_start", False))
        fill = "#E8F5E9" if is_start else "#FFFFFF"
        border = "#2E7D32" if is_start else "#222222"
        circle = Circle((nx_pos, ny_pos), radius=0.28, facecolor=fill, edgecolor=border, linewidth=2.2 if is_start else 1.6, zorder=5)
        ax.add_patch(circle)
        lbl_str = f"{node['label']}\nSTART" if is_start else str(node["label"])
        ax.text(
            nx_pos,
            ny_pos,
            lbl_str,
            ha="center",
            va="center",
            fontproperties=font_bold,
            fontsize=9 if not is_start else 8,
            color="#111111",
            zorder=6,
        )
        node_artists.append((nid, border, circle, (nx_pos, ny_pos)))

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()

    transform = _compute_panel_transform(ax, "graph_main", renderer, height_px)
    elements: list[PlottedElementBBox] = [
        PlottedElementBBox(
            element_id="graph_main::axes",
            kind="axes",
            panel_id="graph_main",
            label="graph_main",
            bbox_px=transform.axes_bbox_px,
        )
    ]
    t_bb = title_text.get_window_extent(renderer=renderer)
    elements.append(
        PlottedElementBBox(
            element_id="graph_main::title",
            kind="title",
            panel_id="graph_main",
            label=title_text.get_text(),
            bbox_px=_disp_bbox_to_px(t_bb.x0, t_bb.y0, t_bb.x1, t_bb.y1, height_px),
        )
    )
    for nid, border_hex, circle, coords in node_artists:
        bb = circle.get_window_extent(renderer=renderer)
        elements.append(
            PlottedElementBBox(
                element_id=f"graph_main::node::{nid}",
                kind="node",
                panel_id="graph_main",
                label=nid,
                color_hex=border_hex,
                bbox_px=_disp_bbox_to_px(bb.x0, bb.y0, bb.x1, bb.y1, height_px),
                data_coords=coords,
            )
        )
    for e_key, color_hex, txt in edge_label_artists:
        bb = txt.get_window_extent(renderer=renderer)
        elements.append(
            PlottedElementBBox(
                element_id=f"graph_main::edge_label::{e_key}",
                kind="edge_label",
                panel_id="graph_main",
                label=txt.get_text(),
                color_hex=color_hex,
                bbox_px=_disp_bbox_to_px(bb.x0, bb.y0, bb.x1, bb.y1, height_px),
            )
        )

    visual_meta = {
        "axis_name": AxisId.DIRECTED_GRAPH_TRACING.name,
        "node_positions_data": pos,
        "node_count": len(nodes_raw),
        "edge_count": len(edges_raw),
        "max_layer": max_layer,
        "negated_edges": [f"{e['source']}->{e['target']}" for e in edges_raw if e.get("is_negated")],
    }
    return [transform], elements, visual_meta


class ProceduralRenderer:
    """Deterministic Matplotlib + Pillow renderer for Task 2 task specifications."""

    def __init__(self, config: RendererConfig | None = None) -> None:
        self.config = config or RendererConfig()
        self._font_reg, self._font_bold, self._font_mono = _resolve_fonts(self.config)

    def render_task(
        self,
        spec: ProvisionalTaskSpec,
        output_path: Path,
        repo_root: Path | None = None,
        panel_ylims_override: dict[str, tuple[float, float]] | None = None,
    ) -> RenderManifestEntry:
        """Validate, deterministically render to PNG, verify via Pillow, and return manifest entry."""
        # Re-check font availability so runtime deletions fail loudly rather than falling back.
        self._font_reg, self._font_bold, self._font_mono = _resolve_fonts(self.config)
        validate_task_spec(spec)

        cfg = self.config
        fig = Figure(
            figsize=(cfg.width_px / cfg.dpi, cfg.height_px / cfg.dpi),
            dpi=cfg.dpi,
            facecolor=cfg.background_color,
        )
        try:
            transforms: list[PanelTransform] = []
            elements: list[PlottedElementBBox] = []
            visual_meta: dict[str, Any] = {}

            if spec.axis == AxisId.DIRECTED_GRAPH_TRACING:
                transforms, elements, visual_meta = _render_directed_graph_figure(
                    fig=fig,
                    spec=spec,
                    font_reg=self._font_reg,
                    font_bold=self._font_bold,
                    font_mono=self._font_mono,
                    height_px=cfg.height_px,
                )
            else:
                s = spec.structured_spec
                panels: list[dict[str, Any]] = s["panels"]
                default_kind = s.get("chart_kind", "line")
                query_params = s.get("query_params", {})
                n_panels = len(panels)

                if n_panels == 1:
                    ax = fig.add_axes([0.08, 0.12, 0.68, 0.78])
                    p0 = panels[0]
                    panel_infos = [
                        _plot_xy_panel(
                            ax,
                            p0,
                            p0.get("chart_kind", default_kind),
                            spec.axis,
                            query_params,
                            self._font_reg,
                            self._font_bold,
                            ylim_override=(
                                panel_ylims_override.get(p0["panel_id"])
                                if panel_ylims_override
                                else None
                            ),
                        )
                    ]
                else:
                    cols = 2
                    rows = math.ceil(n_panels / cols)
                    panel_infos = []
                    # Explicit deterministic subplot geometry leaving room on right of each panel for legend.
                    left_margins = [0.06, 0.54]
                    panel_w = 0.31
                    top_start = 0.90
                    row_gap = 0.09
                    panel_h = (0.78 - row_gap * (rows - 1)) / rows
                    for idx, panel in enumerate(panels):
                        r = idx // cols
                        c = idx % cols
                        bottom = top_start - (r + 1) * panel_h - r * row_gap
                        ax = fig.add_axes([left_margins[c], bottom, panel_w, panel_h])
                        panel_infos.append(
                            _plot_xy_panel(
                                ax,
                                panel,
                                panel.get("chart_kind", default_kind),
                                spec.axis,
                                query_params,
                                self._font_reg,
                                self._font_bold,
                                ylim_override=(
                                    panel_ylims_override.get(panel["panel_id"])
                                    if panel_ylims_override
                                    else None
                                ),
                            )
                        )

                canvas = FigureCanvasAgg(fig)
                canvas.draw()
                renderer = canvas.get_renderer()
                for info in panel_infos:
                    p_elems, p_tf = _extract_xy_elements(info, renderer, cfg.height_px)
                    elements.extend(p_elems)
                    transforms.append(p_tf)

                visual_meta = {
                    "axis_name": spec.axis.name,
                    "panel_count": n_panels,
                    "show_value_labels": all(
                        bool(p.get("show_value_labels", False)) for p in panels
                    ),
                    "legend_bindings": {
                        info["panel_id"]: info["legend_bindings"] for info in panel_infos
                    },
                }

            buf = io.BytesIO()
            fig.savefig(
                buf,
                format="png",
                dpi=cfg.dpi,
                facecolor=cfg.background_color,
                metadata={"Software": "PrismEval-Renderer"},
            )
            png_bytes = buf.getvalue()
        finally:
            fig.clear()
            del fig

        # Verify image dimensions & decode integrity via Pillow.
        with Image.open(io.BytesIO(png_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(png_bytes)) as img_check:
            actual_w, actual_h = img_check.size
            if (actual_w, actual_h) != (cfg.width_px, cfg.height_px):
                raise RendererError(
                    f"Rendered dimensions {(actual_w, actual_h)} do not match configured {(cfg.width_px, cfg.height_px)}."
                )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(png_bytes)
        sha256_hex = hashlib.sha256(png_bytes).hexdigest()

        if repo_root is not None:
            try:
                stored_path = output_path.resolve().relative_to(repo_root.resolve()).as_posix()
            except ValueError:
                stored_path = output_path.as_posix()
        else:
            stored_path = output_path.as_posix()

        visual_meta["font_regular"] = Path(cfg.font_regular_path).name
        visual_meta["font_bold"] = Path(cfg.font_bold_path).name
        visual_meta["font_mono"] = Path(cfg.font_mono_path).name

        return RenderManifestEntry(
            task_id=spec.task_id,
            axis=spec.axis,
            tier=spec.tier,
            seed=spec.seed,
            image_path=stored_path,
            image_sha256=sha256_hex,
            width_px=cfg.width_px,
            height_px=cfg.height_px,
            dpi=cfg.dpi,
            pixel_to_data=transforms,
            elements=elements,
            visual_metadata=visual_meta,
            integration_status=spec.integration_status,
            provisional=not spec.benchmark_valid,
            benchmark_valid=spec.benchmark_valid,
        )

    def render_suite(
        self,
        tasks: Sequence[ProvisionalTaskSpec],
        images_dir: Path,
        manifest_jsonl_path: Path | None = None,
        repo_root: Path | None = None,
    ) -> RenderManifest:
        """Render a sequence of Task 2 specifications and optionally persist manifest JSONL."""
        entries: list[RenderManifestEntry] = []
        for spec in tasks:
            img_path = images_dir / f"{spec.task_id}_real.png"
            entry = self.render_task(spec, output_path=img_path, repo_root=repo_root)
            entries.append(entry)

        all_valid = bool(entries) and all(e.benchmark_valid for e in entries)
        manifest = RenderManifest(
            total_rendered=len(entries),
            integration_status="VERIFIED_TASK1" if all_valid else PROVISIONAL_BANNER,
            provisional=not all_valid,
            benchmark_valid=all_valid,
            entries=entries,
        )
        if manifest_jsonl_path is not None:
            manifest.save_jsonl(manifest_jsonl_path)
        return manifest
