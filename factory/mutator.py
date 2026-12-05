"""Task 5: Anti-Shortcut Controls & Counterfactual Mutator for PrismEval.

Consumes Task 2 (`ProvisionalTaskSpec`), Task 3 (`ProceduralRenderer`), and Task 4
(`PixelOracle`) to produce:
- BLANK anti-shortcut controls (task-relevant visual info removed; evaluation structure intact)
- MISMATCHED anti-shortcut controls (paired with unrelated compatible Axis/Tier REAL visual)
- Counterfactual TWINs (exactly one semantically relevant source field mutated, with
  localized pixel-difference verification and Task 4 PixelOracle validation on both REAL & TWIN)

Strict boundaries:
- Never modifies original REAL PNG files on disk.
- Never fabricates Task 1 ground truth or marks provisional cases `benchmark_valid=True`.
- Never weakens Task 4 `OracleThresholds`.
- Prevents answer leakage through filenames, metadata, labels, or prompts.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from factory.eval_schemas import AxisId, DifficultyTier, EvalCase, EvalCondition
from factory.oracle import OracleOutcome, PixelOracle
from factory.renderer import (
    BoundingBoxPx,
    ProceduralRenderer,
    RenderManifestEntry,
)
from factory.scene_graph import SceneGraph
from factory.task1_adapter import (
    PROVISIONAL_BANNER,
    VERIFIED_BANNER,
    ProvisionalTask1Adapter,
    RealTask1Adapter,
    Task1Port,
    get_default_task1_adapter,
    require_verified_resolution,
)
from factory.variation_engine import ProvisionalTaskSpec


class MutatorError(RuntimeError):
    """Base error for Task 5 control and counterfactual mutation."""


class ValidationStatus(str, Enum):
    """Explicit lineage status separating provisional, verified, and rejected cases."""

    PROVISIONAL_ORACLE_VERIFIED = "provisional_oracle_verified"
    TASK1_VERIFIED = "task1_verified"
    REJECTED = "rejected"


class MutatorConfig(BaseModel):
    """Configuration for Task 5 anti-shortcut control and twin generation."""

    base_seed: int = 20261205
    pixel_diff_channel_threshold: int = 12
    min_changed_pixels: int = 15
    max_changed_area_ratio: float = 0.18
    min_localized_fraction: float = 0.85
    localization_pad_px: float = 28.0


class PixelDiffReport(BaseModel):
    """Localized pixel-difference verification between REAL and TWIN images."""

    passed: bool
    changed_pixel_count: int
    total_pixels: int
    changed_area_ratio: float
    localized_fraction: float
    expected_region_px: BoundingBoxPx
    rejection_reason: str | None = None


class EmittedCaseRecord(BaseModel):
    """One emitted evaluation unit (REAL, TWIN, BLANK, or MISMATCHED) with explicit validity."""

    task_id: str
    condition: EvalCondition
    axis: AxisId
    tier: DifficultyTier
    seed: int
    question: str
    image_path: str
    image_sha256: str
    choices: list[str] | dict[str, str] | None = None
    donor_task_id: str | None = None
    mismatched_image_answer: float | int | str | None = None
    validation_status: ValidationStatus
    provisional: bool = True
    benchmark_valid: bool = False
    integration_status: str = PROVISIONAL_BANNER
    spec: ProvisionalTaskSpec | None = Field(default=None, exclude=True)

    def to_verified_eval_case(self) -> EvalCase:
        """Convert to `EvalCase` ONLY after Task 1 verifies ground truth."""
        if self.spec is None or self.spec.ground_truth_resolution is None:
            raise MutatorError(
                f"{PROVISIONAL_BANNER}: cannot emit EvalCase without Task 1 resolution."
            )
        resolved = require_verified_resolution(self.spec.ground_truth_resolution)
        return EvalCase(
            task_id=self.task_id,
            seed=self.seed,
            axis=self.axis,
            tier=self.tier,
            condition=self.condition,
            question=self.question,
            image_path=self.image_path,
            answer_type=resolved.answer_type,
            ground_truth=resolved.ground_truth,  # type: ignore[arg-type]
            unit=resolved.unit,
            abs_tol=resolved.abs_tol,
            rel_tol=resolved.rel_tol,
            choices=resolved.choices,
            distractors=resolved.distractors,
            prior_answer=resolved.prior_answer,
            mismatched_image_answer=self.mismatched_image_answer,
            scene_graph_hash=resolved.scene_graph_hash or self.spec.spec_hash,
        )


class CounterfactualLineageRecord(BaseModel):
    """Lineage and audit record linking one REAL base case to its TWIN, BLANK, and MISMATCHED."""

    task_id: str
    axis: AxisId
    tier: DifficultyTier
    seed: int
    changed_field: str | None = None
    old_value: Any = None
    new_value: Any = None
    real_image_path: str
    twin_image_path: str | None = None
    blank_image_path: str | None = None
    mismatched_image_path: str | None = None
    mismatched_donor_task_id: str | None = None
    real_oracle_outcome: OracleOutcome
    twin_oracle_outcome: OracleOutcome | None = None
    pixel_diff: PixelDiffReport | None = None
    validation_status: ValidationStatus
    rejection_note: str | None = None
    provisional: bool = True
    benchmark_valid: bool = False
    integration_status: str = PROVISIONAL_BANNER


class MutatorBatchResult(BaseModel):
    """Summary and emitted dataset produced by `CounterfactualMutator.process_batch()`."""

    total_real_input: int
    real_oracle_passed: int
    real_oracle_rejected: int
    twin_count: int
    twin_coverage_rate: float
    blank_count: int
    mismatched_count: int
    control_count: int
    total_emitted_cases: int
    control_rate: float
    control_denominator_description: str = (
        "control_count (BLANK + MISMATCHED) divided by total_emitted_cases "
        "(REAL + TWIN + BLANK + MISMATCHED)"
    )
    oracle_reject_count: int
    pixel_diff_reject_count: int
    integration_status: str = PROVISIONAL_BANNER
    provisional: bool = True
    benchmark_valid: bool = False
    emitted_cases: list[EmittedCaseRecord]
    lineage: list[CounterfactualLineageRecord]
    rejected_lineage: list[CounterfactualLineageRecord]


def _derive_seed(base_seed: int, task_id: str, tag: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{task_id}:{tag}".encode("utf-8")).hexdigest()
    return int(digest[:15], 16)


def _portable_path(path: Path, repo_root: Path | None) -> str:
    if repo_root is not None:
        try:
            return path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            pass
    return path.as_posix()


def _recompute_spec_hash(spec: ProvisionalTaskSpec) -> str:
    material = json.dumps(
        {
            "task_id": spec.task_id,
            "axis": spec.axis.value,
            "tier": spec.tier.value,
            "seed": spec.seed,
            "question": spec.question,
            "answer_type": spec.answer_type.value,
            "structured_spec": spec.structured_spec,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


# ---------------------------------------------------------------------------
# Single-Field Counterfactual Mutation Generators
# ---------------------------------------------------------------------------
def _apply_single_field_mutation(
    real_spec: ProvisionalTaskSpec,
    real_entry: RenderManifestEntry,
    attempt: int = 0,
) -> tuple[ProvisionalTaskSpec, str, Any, Any, BoundingBoxPx]:
    """Mutate EXACTLY ONE semantically relevant source field and return localized bbox."""
    twin = real_spec.model_copy(deep=True)
    s = twin.structured_spec
    rng = random.Random(_derive_seed(real_spec.seed, real_spec.task_id, f"twin:{attempt}"))
    tf_by_panel = {tf.panel_id: tf for tf in real_entry.pixel_to_data}

    if real_spec.axis == AxisId.DIRECTED_GRAPH_TRACING:
        edges = s["edges"]
        start_node = str(s.get("start_node", "N0"))
        # Order edges so negated/start-outgoing/backbone edges are tested first to shift path target.
        priority_indices = [
            i
            for i, e in enumerate(edges)
            if e.get("is_negated") or e.get("source") == start_node or e.get("condition_label") == "PASS"
        ]
        seen_priority = set(priority_indices)
        ordered_indices = priority_indices + [i for i in range(len(edges)) if i not in seen_priority]
        start_offset = rng.randrange(len(ordered_indices)) if attempt == 0 else 0
        edge_idx = ordered_indices[(attempt + start_offset) % len(ordered_indices)]
        old_val = bool(edges[edge_idx]["is_negated"])
        new_val = not old_val
        edges[edge_idx]["is_negated"] = new_val
        changed_field = f"structured_spec.edges[{edge_idx}].is_negated"

        src, dst = edges[edge_idx]["source"], edges[edge_idx]["target"]
        node_elems = {el.label: el for el in real_entry.elements if el.kind == "node"}
        n_src = node_elems[src].bbox_px
        n_dst = node_elems[dst].bbox_px
        edge_lbl = next(
            (el.bbox_px for el in real_entry.elements if el.element_id == f"graph_main::edge_label::{src}->{dst}"),
            None,
        )
        xs = [n_src.x0, n_src.x1, n_dst.x0, n_dst.x1]
        ys = [n_src.y0, n_src.y1, n_dst.y0, n_dst.y1]
        if edge_lbl is not None:
            xs.extend([edge_lbl.x0, edge_lbl.x1])
            ys.extend([edge_lbl.y0, edge_lbl.y1])
        # Account for curved Bezier arc bulge perpendicular to src->dst.
        dx_px = n_dst.center[0] - n_src.center[0]
        dy_px = n_dst.center[1] - n_src.center[1]
        arc_pad = 0.40 * (abs(dx_px) + abs(dy_px)) + 30.0
        region = BoundingBoxPx(
            x0=max(0.0, min(xs) - arc_pad),
            y0=max(0.0, min(ys) - arc_pad),
            x1=min(float(real_entry.width_px), max(xs) + arc_pad),
            y1=min(float(real_entry.height_px), max(ys) + arc_pad),
        )
        return _finalize_twin(twin), changed_field, old_val, new_val, region

    # Chart axes (Axes 1-4): preserve panel y-limits from REAL so unrelated elements stay pixel-locked.
    panels = s["panels"]
    if real_spec.axis == AxisId.MULTI_PANEL_CROSS_REF:
        q = s["query_params"]
        ref_pid = q["reference_panel"]
        ref_series_lbl = q["reference_series"]
        ref_panel = next(p for p in panels if p["panel_id"] == ref_pid)
        ref_sr = next(sr for sr in ref_panel["series"] if sr["label"] == ref_series_lbl)
        x_idx = int(np.argmax(ref_sr["y_values"]))

        target_pid = q["target_panel"]
        target_series_lbl = q["target_series"]
        p_idx = next(i for i, p in enumerate(panels) if p["panel_id"] == target_pid)
        panel = panels[p_idx]
        s_idx = next(i for i, sr in enumerate(panel["series"]) if sr["label"] == target_series_lbl)
    elif real_spec.axis == AxisId.DENSE_OVERLAP_GRID:
        p_idx = 0
        panel = panels[0]
        q = s["query_params"]
        s_idx = next(i for i, sr in enumerate(panel["series"]) if sr["label"] == q["target_series"])
        x_idx = panel["series"][s_idx]["x_values"].index(q["target_x"])
    elif real_spec.axis == AxisId.NON_TEXTUAL_INFERENCE:
        p_idx = 0
        panel = panels[0]
        q = s["query_params"]
        op = q.get("op", "peak_difference")
        sr_a = panel["series"][0]["y_values"]
        if op == "average_at_x":
            x_idx = panel["series"][0]["x_values"].index(q["target_x"])
            s_idx = 1 if attempt % 2 == 0 else 0
        elif op == "count_ge_threshold":
            thresh = float(q["threshold"])
            tf = tf_by_panel[panel["panel_id"]]
            y_lo, y_hi = tf.data_ylim
            s_idx = 0
            # Pick a point in Series A (flipping it cleanly across threshold changes the count by +/-1).
            x_idx = attempt % len(sr_a)
            old_v = float(sr_a[x_idx])
            all_x_others = [
                float(sr["y_values"][x_idx]) for i, sr in enumerate(panel["series"]) if i != s_idx
            ]
            target_low = max(y_lo + 3.0, thresh - 10.0)
            target_high = min(y_hi - 3.0, thresh + 10.0)
            new_v = round(target_low if old_v >= thresh else target_high, 1)
            # Nudge away from overlapping sibling series at x_idx while keeping side of threshold.
            if any(abs(new_v - ov) < 5.0 for ov in all_x_others):
                alt_shift = -4.0 if old_v >= thresh else 4.0
                cand_v = round(min(y_hi - 2.5, max(y_lo + 2.5, new_v + alt_shift)), 1)
                if (cand_v >= thresh) != (old_v >= thresh):
                    new_v = cand_v
            panel["series"][s_idx]["y_values"][x_idx] = new_v
            changed_field = f"structured_spec.panels[{p_idx}].series[{s_idx}].y_values[{x_idx}]"
            region = _chart_point_region(
                panel,
                s_idx,
                x_idx,
                old_v,
                new_v,
                tf,
                real_entry,
                default_chart_kind=s.get("chart_kind", "line"),
            )
            return _finalize_twin(twin), changed_field, old_v, new_v, region
        else:
            peak_idx = int(np.argmax(sr_a))
            s_idx = 1  # Mutate Series B so Series A's peak position/range stays intact.
            x_idx = peak_idx
    else:
        # Axis 1: COUNTER_PRIOR_LEGEND
        p_idx = 0
        panel = panels[0]
        q = s["query_params"]
        if q.get("op") == "first_to_reach_threshold":
            thresh = float(q["threshold"])
            tf = tf_by_panel[panel["panel_id"]]
            y_lo, y_hi = tf.data_ylim
            first_crossings = [
                next((xi for xi, yv in enumerate(sr["y_values"]) if float(yv) >= thresh), None)
                for sr in panel["series"]
            ]
            best_idx = min(c for c in first_crossings if c is not None)
            winner_idx = first_crossings.index(best_idx)
            non_winners = [i for i in range(len(panel["series"])) if i != winner_idx]
            if best_idx >= 1 and non_winners:
                s_idx = non_winners[attempt % len(non_winners)]
                x_idx = max(0, best_idx - 1 - (attempt // len(non_winners)) % best_idx)
                old_v = float(panel["series"][s_idx]["y_values"][x_idx])
                new_v = round(min(y_hi - 2.0, thresh + 8.5), 1)
            else:
                # Winner crosses at step 0: try lowering winner_idx[0] if another series crosses.
                s_idx = winner_idx
                x_idx = 0
                old_v = float(panel["series"][s_idx]["y_values"][x_idx])
                new_v = round(max(y_lo + 2.0, thresh - 8.5), 1)
            panel["series"][s_idx]["y_values"][x_idx] = new_v
            changed_field = f"structured_spec.panels[{p_idx}].series[{s_idx}].y_values[{x_idx}]"
            region = _chart_point_region(
                panel,
                s_idx,
                x_idx,
                old_v,
                new_v,
                tf,
                real_entry,
                default_chart_kind=s.get("chart_kind", "line"),
            )
            return _finalize_twin(twin), changed_field, old_v, new_v, region
        else:
            # argmax_at_x: deterministically flip winner within preserved y_lim
            x_idx = len(panel["series"][0]["y_values"]) - 1
            tf = tf_by_panel[panel["panel_id"]]
            y_lo, y_hi = tf.data_ylim
            last_vals = [float(sr["y_values"][x_idx]) for sr in panel["series"]]
            winner_idx = int(np.argmax(last_vals))
            winner_val = last_vals[winner_idx]
            sorted_vals = sorted(last_vals, reverse=True)
            runner_up_val = sorted_vals[1] if len(sorted_vals) > 1 else winner_val - 10.0
            non_winners = [i for i in range(len(panel["series"])) if i != winner_idx]
            if winner_val + 8.0 <= y_hi - 2.0 and non_winners and attempt % 2 == 0:
                s_idx = non_winners[(attempt // 2) % len(non_winners)]
                old_v = float(panel["series"][s_idx]["y_values"][x_idx])
                new_v = round(min(y_hi - 2.0, winner_val + 9.0), 1)
            else:
                s_idx = winner_idx
                old_v = winner_val
                new_v = round(max(y_lo + 2.0, runner_up_val - 9.0), 1)
            panel["series"][s_idx]["y_values"][x_idx] = new_v
            changed_field = f"structured_spec.panels[{p_idx}].series[{s_idx}].y_values[{x_idx}]"
            region = _chart_point_region(
                panel,
                s_idx,
                x_idx,
                old_v,
                new_v,
                tf,
                real_entry,
                default_chart_kind=s.get("chart_kind", "line"),
            )
            return _finalize_twin(twin), changed_field, old_v, new_v, region

    panel = panels[p_idx]
    tf = tf_by_panel[panel["panel_id"]]
    y_lo, y_hi = tf.data_ylim

    old_val = float(panel["series"][s_idx]["y_values"][x_idx])
    all_x_others = [
        float(sr["y_values"][x_idx])
        for i, sr in enumerate(panel["series"])
        if i != s_idx
    ]

    # Pick deterministic target inside [y_lo + 4, y_hi - 4] separated from old_val & others.
    span = y_hi - y_lo
    candidates = [
        round(y_lo + 0.22 * span, 2),
        round(y_hi - 0.22 * span, 2),
        round(y_lo + 0.72 * span, 2),
        round(y_lo + 0.35 * span, 2),
        round(y_lo + 0.15 * span, 2),
        round(y_hi - 0.15 * span, 2),
        round(y_lo + 0.55 * span, 2),
        round(y_lo + 0.45 * span, 2),
    ]
    shifted = [c for c in candidates if abs(c - old_val) >= max(10.0, 0.12 * span)]
    chosen = (
        shifted[attempt % len(shifted)]
        if shifted
        else max(candidates, key=lambda c: abs(c - old_val))
    )
    rotated = candidates[attempt % len(candidates) :] + candidates[: attempt % len(candidates)]
    for cand in rotated:
        if abs(cand - old_val) >= max(10.0, 0.12 * span) and all(
            abs(cand - ov) >= 6.0 for ov in all_x_others
        ):
            chosen = cand
            break

    panel["series"][s_idx]["y_values"][x_idx] = chosen
    changed_field = f"structured_spec.panels[{p_idx}].series[{s_idx}].y_values[{x_idx}]"
    region = _chart_point_region(
        panel,
        s_idx,
        x_idx,
        old_val,
        chosen,
        tf,
        real_entry,
        default_chart_kind=s.get("chart_kind", "line"),
    )
    return _finalize_twin(twin), changed_field, old_val, chosen, region


def _finalize_twin(twin: ProvisionalTaskSpec) -> ProvisionalTaskSpec:
    twin.spec_hash = _recompute_spec_hash(twin)
    twin.verification_status = "unverified_provisional"
    twin.benchmark_valid = False
    twin.ground_truth_resolution = None
    return twin


def _chart_point_region(
    panel: dict[str, Any],
    s_idx: int,
    x_idx: int,
    old_val: float,
    new_val: float,
    tf: Any,
    real_entry: RenderManifestEntry,
    default_chart_kind: str = "line",
) -> BoundingBoxPx:
    """Compute expected localized pixel bbox for a single changed bar or line point."""
    chart_kind = panel.get("chart_kind", default_chart_kind)
    pid = panel["panel_id"]
    series_id = panel["series"][s_idx]["series_id"]

    if chart_kind == "bar":
        bar_el = next(
            (
                el
                for el in real_entry.elements
                if el.panel_id == pid and el.kind == "bar" and f"::{series_id}::" in el.element_id and el.element_id.endswith(f"::{x_idx}")
            ),
            None,
        )
        if bar_el is None:
            # Fallback match by series index across bars
            matching = [
                el for el in real_entry.elements
                if el.panel_id == pid and el.kind == "bar" and f"::{series_id}::" in el.element_id
            ]
            bar_el = matching[x_idx]
        _, new_top_py = tf.data_to_pixel(bar_el.data_coords[0], new_val)
        return BoundingBoxPx(
            x0=max(0.0, bar_el.bbox_px.x0 - 8.0),
            y0=max(0.0, min(bar_el.bbox_px.y0, new_top_py) - 8.0),
            x1=min(float(real_entry.width_px), bar_el.bbox_px.x1 + 8.0),
            y1=min(float(real_entry.height_px), max(bar_el.bbox_px.y1, new_top_py) + 8.0),
        )

    # Line / scatter chart: segments from (x_idx - 1) .. (x_idx + 1) change;
    # for dashed/dotted lines, Matplotlib dash-phase propagates along the rest of that single series.
    pts = [
        el
        for el in real_entry.elements
        if el.panel_id == pid and el.kind == "point" and f"::{series_id}::" in el.element_id
    ]
    lo_i = max(0, x_idx - 1)
    is_dashed = panel["series"][s_idx].get("linestyle", "solid") != "solid"
    hi_i = (len(pts) - 1) if is_dashed else min(len(pts) - 1, x_idx + 1)
    xs_px = [pts[i].bbox_px.center[0] for i in range(lo_i, hi_i + 1)]
    ys_px = [pts[i].bbox_px.center[1] for i in range(lo_i, hi_i + 1)]
    _, new_py = tf.data_to_pixel(pts[x_idx].data_coords[0], new_val)
    ys_px.append(new_py)
    return BoundingBoxPx(
        x0=max(0.0, min(xs_px) - 14.0),
        y0=max(0.0, min(ys_px) - 14.0),
        x1=min(float(real_entry.width_px), max(xs_px) + 14.0),
        y1=min(float(real_entry.height_px), max(ys_px) + 14.0),
    )


# ---------------------------------------------------------------------------
# Pixel-Difference Verification
# ---------------------------------------------------------------------------
def verify_localized_pixel_diff(
    real_image_path: Path,
    twin_image_path: Path,
    expected_region_px: BoundingBoxPx,
    config: MutatorConfig,
) -> PixelDiffReport:
    """Verify REAL vs TWIN differ ONLY in the localized region of the mutated field."""
    with Image.open(real_image_path) as im_r, Image.open(twin_image_path) as im_t:
        arr_r = np.asarray(im_r.convert("RGB"), dtype=np.int16)
        arr_t = np.asarray(im_t.convert("RGB"), dtype=np.int16)

    if arr_r.shape != arr_t.shape:
        return PixelDiffReport(
            passed=False,
            changed_pixel_count=0,
            total_pixels=arr_r.shape[0] * arr_r.shape[1],
            changed_area_ratio=0.0,
            localized_fraction=0.0,
            expected_region_px=expected_region_px,
            rejection_reason="REAL and TWIN image dimensions differ.",
        )

    h, w = arr_r.shape[:2]
    total_px = h * w
    diff = np.max(np.abs(arr_r - arr_t), axis=-1)
    changed_mask = diff > config.pixel_diff_channel_threshold
    changed_count = int(np.sum(changed_mask))
    area_ratio = changed_count / float(total_px)

    if changed_count < config.min_changed_pixels:
        return PixelDiffReport(
            passed=False,
            changed_pixel_count=changed_count,
            total_pixels=total_px,
            changed_area_ratio=round(area_ratio, 6),
            localized_fraction=0.0,
            expected_region_px=expected_region_px,
            rejection_reason=f"Changed pixel count {changed_count} < min {config.min_changed_pixels}.",
        )

    pad = config.localization_pad_px
    ix0 = max(0, int(np.floor(expected_region_px.x0 - pad)))
    iy0 = max(0, int(np.floor(expected_region_px.y0 - pad)))
    ix1 = min(w, int(np.ceil(expected_region_px.x1 + pad)))
    iy1 = min(h, int(np.ceil(expected_region_px.y1 + pad)))

    local_hits = int(np.sum(changed_mask[iy0:iy1, ix0:ix1]))
    localized_frac = local_hits / float(changed_count)

    reason: str | None = None
    if area_ratio > config.max_changed_area_ratio:
        reason = (
            f"Global/excessive visual change: area_ratio={area_ratio:.4f} > "
            f"{config.max_changed_area_ratio:.4f}."
        )
    elif localized_frac < config.min_localized_fraction:
        reason = (
            f"Unexplained pixels outside mutated region: localized_fraction={localized_frac:.4f} < "
            f"{config.min_localized_fraction:.4f}."
        )

    return PixelDiffReport(
        passed=reason is None,
        changed_pixel_count=changed_count,
        total_pixels=total_px,
        changed_area_ratio=round(area_ratio, 6),
        localized_fraction=round(localized_frac, 4),
        expected_region_px=expected_region_px,
        rejection_reason=reason,
    )


# ---------------------------------------------------------------------------
# BLANK Control Image Generator
# ---------------------------------------------------------------------------
def render_blank_control_png(
    width_px: int,
    height_px: int,
    output_path: Path,
) -> str:
    """Create a deterministic empty control frame removing all task-relevant visual data."""
    im = Image.new("RGB", (width_px, height_px), color=(255, 255, 255))
    draw = ImageDraw.Draw(im)
    # Preserve neutral visual frame border without any data, labels, or answer hints.
    margin_x = int(width_px * 0.08)
    margin_y = int(height_px * 0.12)
    draw.rectangle(
        [margin_x, margin_y, width_px - margin_x, height_px - margin_y],
        outline=(220, 220, 220),
        width=2,
    )
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(png_bytes)
    return hashlib.sha256(png_bytes).hexdigest()


# ---------------------------------------------------------------------------
# Task 5 Orchestrator
# ---------------------------------------------------------------------------
class CounterfactualMutator:
    """Generates BLANK/MISMATCHED controls and verified counterfactual TWINs."""

    def __init__(
        self,
        renderer: ProceduralRenderer | None = None,
        oracle: PixelOracle | None = None,
        task1_adapter: Task1Port | None = None,
        config: MutatorConfig | None = None,
    ) -> None:
        self.renderer = renderer or ProceduralRenderer()
        self.oracle = oracle or PixelOracle()
        self.task1_adapter: Task1Port = task1_adapter or get_default_task1_adapter()
        self.config = config or MutatorConfig()

    def _resolve_task1_if_available(
        self,
        spec: ProvisionalTaskSpec,
        condition: EvalCondition = EvalCondition.REAL,
        twin_of_hash: str | None = None,
    ) -> ProvisionalTaskSpec:
        if isinstance(self.task1_adapter, RealTask1Adapter):
            sg = self.task1_adapter.build_scene_graph(
                spec, condition=condition, twin_of_hash=twin_of_hash
            )
        else:
            sg = self.task1_adapter.build_scene_graph(spec)
        res = self.task1_adapter.solve_ground_truth(sg, spec)
        spec.scene_graph = sg
        spec.ground_truth_resolution = res
        spec.integration_status = res.status
        if res.verified and res.benchmark_valid and res.ground_truth is not None:
            spec.verification_status = "verified_task1"
            spec.benchmark_valid = True
        else:
            spec.verification_status = "unverified_provisional"
            spec.benchmark_valid = False
        return spec

    def process_batch(
        self,
        specs: Sequence[ProvisionalTaskSpec],
        real_entries: Sequence[RenderManifestEntry],
        controls_dir: Path,
        twins_dir: Path,
        repo_root: Path | None = None,
        max_twin_attempts: int = 8,
    ) -> MutatorBatchResult:
        """Process Task 2+3+4 outputs into REAL + TWIN + BLANK + MISMATCHED datasets."""
        entry_by_id = {e.task_id: e for e in real_entries}
        passing_real: list[tuple[ProvisionalTaskSpec, RenderManifestEntry]] = []
        rejected_lineage: list[CounterfactualLineageRecord] = []

        # 1. Verify every REAL candidate with Task 4 PixelOracle (do not weaken thresholds).
        for spec in specs:
            entry = entry_by_id.get(spec.task_id)
            if entry is None:
                rejected_lineage.append(
                    CounterfactualLineageRecord(
                        task_id=spec.task_id,
                        axis=spec.axis,
                        tier=spec.tier,
                        seed=spec.seed,
                        real_image_path="",
                        real_oracle_outcome=OracleOutcome.ERROR,
                        validation_status=ValidationStatus.REJECTED,
                        rejection_note="Missing RenderManifestEntry for REAL spec.",
                        integration_status=spec.integration_status,
                        provisional=not spec.benchmark_valid,
                        benchmark_valid=False,
                    )
                )
                continue

            oracle_res = self.oracle.verify_case(entry, spec, repo_root=repo_root)
            if oracle_res.outcome != OracleOutcome.PASS:
                rejected_lineage.append(
                    CounterfactualLineageRecord(
                        task_id=spec.task_id,
                        axis=spec.axis,
                        tier=spec.tier,
                        seed=spec.seed,
                        real_image_path=entry.image_path,
                        real_oracle_outcome=oracle_res.outcome,
                        validation_status=ValidationStatus.REJECTED,
                        rejection_note="; ".join(r.value for r in oracle_res.rejection_reasons),
                        integration_status=spec.integration_status,
                        provisional=not spec.benchmark_valid,
                        benchmark_valid=False,
                    )
                )
                continue
            passing_real.append((spec, entry))

        # Group passing REAL cases by (axis, tier) and axis for MISMATCHED donor pairing.
        by_axis_tier: dict[tuple[AxisId, DifficultyTier], list[tuple[ProvisionalTaskSpec, RenderManifestEntry]]] = {}
        by_axis: dict[AxisId, list[tuple[ProvisionalTaskSpec, RenderManifestEntry]]] = {}
        for spec, entry in passing_real:
            by_axis_tier.setdefault((spec.axis, spec.tier), []).append((spec, entry))
            by_axis.setdefault(spec.axis, []).append((spec, entry))

        emitted_cases: list[EmittedCaseRecord] = []
        lineage: list[CounterfactualLineageRecord] = []
        oracle_reject_count = len(rejected_lineage)
        pixel_diff_reject_count = 0
        twin_count = 0
        blank_count = 0
        mismatched_count = 0

        for spec, real_entry in passing_real:
            # Resolve real spec through Task 1 adapter without mutating original spec.
            real_resolved = self._resolve_task1_if_available(
                spec.model_copy(deep=True),
                condition=EvalCondition.REAL,
                twin_of_hash=None,
            )
            real_val_status = (
                ValidationStatus.TASK1_VERIFIED
                if real_resolved.benchmark_valid
                else ValidationStatus.PROVISIONAL_ORACLE_VERIFIED
            )
            real_scene_hash = (
                real_resolved.ground_truth_resolution.scene_graph_hash
                if real_resolved.ground_truth_resolution is not None
                else spec.spec_hash
            )

            # A. Generate verified Counterfactual TWIN (up to max_twin_attempts single-field tries).
            twin_spec: ProvisionalTaskSpec | None = None
            twin_entry: RenderManifestEntry | None = None
            twin_oracle_res = None
            diff_rep: PixelDiffReport | None = None
            twin_contrast_reason: str | None = None
            twin_contrast_ok = True
            changed_field = ""
            old_val: Any = None
            new_val: Any = None
            twin_out_path = twins_dir / f"{spec.task_id}_twin.png"
            real_disk_path = Path(real_entry.image_path)
            if not real_disk_path.is_absolute() and repo_root is not None:
                real_disk_path = repo_root / real_disk_path

            real_ylims = {tf.panel_id: tf.data_ylim for tf in real_entry.pixel_to_data}
            for attempt in range(max_twin_attempts):
                cand_spec, c_field, o_val, n_val, region = _apply_single_field_mutation(
                    spec, real_entry, attempt=attempt
                )
                try:
                    cand_spec = self._resolve_task1_if_available(
                        cand_spec,
                        condition=EvalCondition.TWIN,
                        twin_of_hash=real_scene_hash,
                    )
                except Exception as exc:
                    twin_contrast_ok = False
                    twin_contrast_reason = f"Task 1 twin solve failed: {exc}"
                    continue

                cand_contrast_ok = True
                cand_contrast_reason: str | None = None
                if (
                    not self.task1_adapter.is_provisional
                    and isinstance(self.task1_adapter, RealTask1Adapter)
                    and isinstance(real_resolved.scene_graph, SceneGraph)
                    and isinstance(cand_spec.scene_graph, SceneGraph)
                ):
                    contrast = self.task1_adapter.verify_twin(
                        real_resolved.scene_graph,
                        cand_spec.scene_graph,
                        require_answer_change=True,
                    )
                    cand_contrast_ok = contrast.is_valid
                    if not cand_contrast_ok:
                        cand_contrast_reason = contrast.reason

                cand_entry = self.renderer.render_task(
                    cand_spec,
                    output_path=twin_out_path,
                    repo_root=repo_root,
                    panel_ylims_override=real_ylims if spec.axis != AxisId.DIRECTED_GRAPH_TRACING else None,
                )
                cand_oracle = self.oracle.verify_case(cand_entry, cand_spec, repo_root=repo_root)
                cand_diff = verify_localized_pixel_diff(
                    real_disk_path, twin_out_path, region, self.config
                )

                twin_spec = cand_spec
                twin_entry = cand_entry
                twin_oracle_res = cand_oracle
                diff_rep = cand_diff
                twin_contrast_ok = cand_contrast_ok
                twin_contrast_reason = cand_contrast_reason
                changed_field, old_val, new_val = c_field, o_val, n_val

                if cand_contrast_ok and cand_oracle.outcome == OracleOutcome.PASS and cand_diff.passed:
                    break

            if twin_spec is None or twin_entry is None or twin_oracle_res is None or diff_rep is None:
                rejected_lineage.append(
                    CounterfactualLineageRecord(
                        task_id=spec.task_id,
                        axis=spec.axis,
                        tier=spec.tier,
                        seed=spec.seed,
                        changed_field=changed_field or None,
                        old_value=old_val,
                        new_value=new_val,
                        real_image_path=real_entry.image_path,
                        real_oracle_outcome=OracleOutcome.PASS,
                        validation_status=ValidationStatus.REJECTED,
                        rejection_note=twin_contrast_reason or "Counterfactual twin generation failed.",
                        integration_status=real_resolved.integration_status,
                        provisional=self.task1_adapter.is_provisional,
                        benchmark_valid=False,
                    )
                )
                continue

            twin_ok = twin_contrast_ok and twin_oracle_res.outcome == OracleOutcome.PASS and diff_rep.passed
            if not twin_ok:
                if twin_oracle_res.outcome != OracleOutcome.PASS:
                    oracle_reject_count += 1
                if not diff_rep.passed:
                    pixel_diff_reject_count += 1
                rejected_lineage.append(
                    CounterfactualLineageRecord(
                        task_id=spec.task_id,
                        axis=spec.axis,
                        tier=spec.tier,
                        seed=spec.seed,
                        changed_field=changed_field,
                        old_value=old_val,
                        new_value=new_val,
                        real_image_path=real_entry.image_path,
                        twin_image_path=twin_entry.image_path,
                        real_oracle_outcome=OracleOutcome.PASS,
                        twin_oracle_outcome=twin_oracle_res.outcome,
                        pixel_diff=diff_rep,
                        validation_status=ValidationStatus.REJECTED,
                        rejection_note=(
                            twin_contrast_reason
                            or diff_rep.rejection_reason
                            or "; ".join(r.value for r in twin_oracle_res.rejection_reasons)
                        ),
                        integration_status=twin_spec.integration_status,
                        provisional=self.task1_adapter.is_provisional,
                        benchmark_valid=False,
                    )
                )
                continue

            # B. Generate BLANK control.
            blank_path = controls_dir / f"{spec.task_id}_blank.png"
            blank_sha = render_blank_control_png(
                real_entry.width_px, real_entry.height_px, blank_path
            )
            blank_rel = _portable_path(blank_path, repo_root)

            # C. Generate MISMATCHED control (copy compatible donor REAL image without modifying donor).
            pool = [
                (sp, en)
                for sp, en in by_axis_tier.get((spec.axis, spec.tier), [])
                if sp.task_id != spec.task_id
            ]
            if not pool:
                pool = [
                    (sp, en)
                    for sp, en in by_axis.get(spec.axis, [])
                    if sp.task_id != spec.task_id
                ]
            if not pool:
                raise MutatorError(
                    f"Cannot pair MISMATCHED control for {spec.task_id}: no other compatible {spec.axis.name} case."
                )
            mm_rng = random.Random(_derive_seed(self.config.base_seed, spec.task_id, "mismatched"))
            donor_spec, donor_entry = mm_rng.choice(pool)
            donor_disk = Path(donor_entry.image_path)
            if not donor_disk.is_absolute() and repo_root is not None:
                donor_disk = repo_root / donor_disk
            mm_bytes = donor_disk.read_bytes()
            mm_path = controls_dir / f"{spec.task_id}_mismatched.png"
            mm_path.parent.mkdir(parents=True, exist_ok=True)
            mm_path.write_bytes(mm_bytes)
            mm_sha = hashlib.sha256(mm_bytes).hexdigest()
            mm_rel = _portable_path(mm_path, repo_root)
            mm_answer: float | int | str | None = None
            if (
                not self.task1_adapter.is_provisional
                and isinstance(self.task1_adapter, RealTask1Adapter)
                and isinstance(real_resolved.scene_graph, SceneGraph)
            ):
                donor_sg = self.task1_adapter.build_scene_graph(
                    donor_spec.model_copy(deep=True),
                    condition=EvalCondition.REAL,
                )
                mm_answer = self.task1_adapter.solve_mismatched_answer(
                    real_resolved.scene_graph,
                    donor_sg,
                )

            # Emit REAL, TWIN, BLANK, MISMATCHED (4 records -> 50% controls, 100% twins).
            twin_val_status = (
                ValidationStatus.TASK1_VERIFIED
                if twin_spec.benchmark_valid
                else ValidationStatus.PROVISIONAL_ORACLE_VERIFIED
            )
            emitted_cases.extend(
                [
                    EmittedCaseRecord(
                        task_id=spec.task_id,
                        condition=EvalCondition.REAL,
                        axis=spec.axis,
                        tier=spec.tier,
                        seed=spec.seed,
                        question=spec.question,
                        image_path=real_entry.image_path,
                        image_sha256=real_entry.image_sha256,
                        choices=spec.choices,
                        validation_status=real_val_status,
                        provisional=not real_resolved.benchmark_valid,
                        benchmark_valid=real_resolved.benchmark_valid,
                        integration_status=real_resolved.integration_status,
                        spec=real_resolved,
                    ),
                    EmittedCaseRecord(
                        task_id=spec.task_id,
                        condition=EvalCondition.TWIN,
                        axis=spec.axis,
                        tier=spec.tier,
                        seed=spec.seed,
                        question=twin_spec.question,
                        image_path=twin_entry.image_path,
                        image_sha256=twin_entry.image_sha256,
                        choices=twin_spec.choices,
                        validation_status=twin_val_status,
                        provisional=not twin_spec.benchmark_valid,
                        benchmark_valid=twin_spec.benchmark_valid,
                        integration_status=twin_spec.integration_status,
                        spec=twin_spec,
                    ),
                    EmittedCaseRecord(
                        task_id=spec.task_id,
                        condition=EvalCondition.BLANK,
                        axis=spec.axis,
                        tier=spec.tier,
                        seed=spec.seed,
                        question=spec.question,
                        image_path=blank_rel,
                        image_sha256=blank_sha,
                        choices=spec.choices,
                        validation_status=real_val_status,
                        provisional=not real_resolved.benchmark_valid,
                        benchmark_valid=real_resolved.benchmark_valid,
                        integration_status=real_resolved.integration_status,
                        spec=real_resolved,
                    ),
                    EmittedCaseRecord(
                        task_id=spec.task_id,
                        condition=EvalCondition.MISMATCHED,
                        axis=spec.axis,
                        tier=spec.tier,
                        seed=spec.seed,
                        question=spec.question,
                        image_path=mm_rel,
                        image_sha256=mm_sha,
                        choices=spec.choices,
                        donor_task_id=donor_spec.task_id,
                        mismatched_image_answer=mm_answer,
                        validation_status=real_val_status,
                        provisional=not real_resolved.benchmark_valid,
                        benchmark_valid=real_resolved.benchmark_valid,
                        integration_status=real_resolved.integration_status,
                        spec=real_resolved,
                    ),
                ]
            )
            twin_count += 1
            blank_count += 1
            mismatched_count += 1

            lineage.append(
                CounterfactualLineageRecord(
                    task_id=spec.task_id,
                    axis=spec.axis,
                    tier=spec.tier,
                    seed=spec.seed,
                    changed_field=changed_field,
                    old_value=old_val,
                    new_value=new_val,
                    real_image_path=real_entry.image_path,
                    twin_image_path=twin_entry.image_path,
                    blank_image_path=blank_rel,
                    mismatched_image_path=mm_rel,
                    mismatched_donor_task_id=donor_spec.task_id,
                    real_oracle_outcome=OracleOutcome.PASS,
                    twin_oracle_outcome=twin_oracle_res.outcome,
                    pixel_diff=diff_rep,
                    validation_status=twin_val_status,
                    integration_status=twin_spec.integration_status,
                    provisional=not (real_resolved.benchmark_valid and twin_spec.benchmark_valid),
                    benchmark_valid=(real_resolved.benchmark_valid and twin_spec.benchmark_valid),
                )
            )

        real_accepted = len(lineage)
        control_count = blank_count + mismatched_count
        total_emitted = len(emitted_cases)
        twin_cov = (twin_count / real_accepted) if real_accepted else 0.0
        control_rate = (control_count / total_emitted) if total_emitted else 0.0
        all_valid = bool(emitted_cases) and all(c.benchmark_valid for c in emitted_cases)

        return MutatorBatchResult(
            total_real_input=len(specs),
            real_oracle_passed=len(passing_real),
            real_oracle_rejected=len(specs) - len(passing_real),
            twin_count=twin_count,
            twin_coverage_rate=round(twin_cov, 4),
            blank_count=blank_count,
            mismatched_count=mismatched_count,
            control_count=control_count,
            total_emitted_cases=total_emitted,
            control_rate=round(control_rate, 4),
            oracle_reject_count=oracle_reject_count,
            pixel_diff_reject_count=pixel_diff_reject_count,
            integration_status=VERIFIED_BANNER if all_valid else PROVISIONAL_BANNER,
            provisional=not all_valid,
            benchmark_valid=all_valid,
            emitted_cases=emitted_cases,
            lineage=lineage,
            rejected_lineage=rejected_lineage,
        )
