"""Comprehensive tests for Task 5 (Anti-Shortcut Controls & Counterfactual Mutator)."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from factory.eval_schemas import AxisId, DifficultyTier, Distractor, EvalCase, EvalCondition
from factory.mutator import (
    CounterfactualMutator,
    MutatorConfig,
    ValidationStatus,
    _apply_single_field_mutation,
    verify_localized_pixel_diff,
)
from factory.oracle import OracleOutcome
from factory.renderer import ProceduralRenderer
from factory.task1_adapter import (
    PROVISIONAL_BANNER,
    VERIFIED_BANNER,
    GroundTruthResolution,
    ProvisionalTask1Adapter,
    UnverifiedGroundTruthError,
)
from factory.variation_engine import ALL_AXES, ProvisionalTaskSpec, VariationEngine


def _diff_leaf_paths(a: Any, b: Any, prefix: str = "") -> list[tuple[str, Any, Any]]:
    """Recursively return all differing leaf paths between two JSON-like dicts/lists."""
    diffs: list[tuple[str, Any, Any]] = []
    if type(a) is not type(b) and not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        return [(prefix, a, b)]
    if isinstance(a, dict):
        all_keys = sorted(set(a.keys()) | set(b.keys()))
        for k in all_keys:
            path = f"{prefix}.{k}" if prefix else str(k)
            if k not in a:
                diffs.append((path, None, b[k]))
            elif k not in b:
                diffs.append((path, a[k], None))
            else:
                diffs.extend(_diff_leaf_paths(a[k], b[k], path))
    elif isinstance(a, list):
        if len(a) != len(b):
            return [(prefix, a, b)]
        for i, (va, vb) in enumerate(zip(a, b)):
            diffs.extend(_diff_leaf_paths(va, vb, f"{prefix}[{i}]"))
    elif a != b:
        diffs.append((prefix, a, b))
    return diffs


def _build_clean_batch(tmp_path: Path):
    """Build 10 clean Oracle-passing REAL tasks (2 per axis across all 5 axes)."""
    clean_pairs = [
        (AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_1, 4),
        (AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_1, 5),
        (AxisId.MULTI_PANEL_CROSS_REF, DifficultyTier.TIER_1, 2),
        (AxisId.MULTI_PANEL_CROSS_REF, DifficultyTier.TIER_1, 3),
        (AxisId.DENSE_OVERLAP_GRID, DifficultyTier.TIER_1, 1),
        (AxisId.DENSE_OVERLAP_GRID, DifficultyTier.TIER_1, 3),
        (AxisId.NON_TEXTUAL_INFERENCE, DifficultyTier.TIER_1, 1),
        (AxisId.NON_TEXTUAL_INFERENCE, DifficultyTier.TIER_1, 2),
        (AxisId.DIRECTED_GRAPH_TRACING, DifficultyTier.TIER_1, 1),
        (AxisId.DIRECTED_GRAPH_TRACING, DifficultyTier.TIER_1, 2),
    ]
    engine = VariationEngine()
    renderer = ProceduralRenderer()
    specs = [engine.generate_case(ax, tr, idx) for ax, tr, idx in clean_pairs]
    manifest = renderer.render_suite(specs, tmp_path / "real", repo_root=tmp_path)
    return specs, manifest, renderer


def test_50_percent_controls_100_percent_twins_and_no_real_mutation(tmp_path: Path):
    specs, manifest, renderer = _build_clean_batch(tmp_path)

    # Record original REAL file hashes before running mutator.
    pre_real_hashes = {
        e.task_id: hashlib.sha256((tmp_path / e.image_path).read_bytes()).hexdigest()
        for e in manifest.entries
    }

    mutator = CounterfactualMutator(renderer=renderer)
    res = mutator.process_batch(
        specs=specs,
        real_entries=manifest.entries,
        controls_dir=tmp_path / "controls",
        twins_dir=tmp_path / "twins",
        repo_root=tmp_path,
    )

    assert res.total_real_input == 10
    assert res.real_oracle_passed == 10
    assert res.real_oracle_rejected == 0
    assert res.twin_count == 10
    assert res.twin_coverage_rate == 1.0
    assert res.blank_count == 10
    assert res.mismatched_count == 10
    assert res.control_count == 20
    assert res.total_emitted_cases == 40
    assert res.control_rate == 0.5
    assert "total_emitted_cases" in res.control_denominator_description

    assert res.integration_status == VERIFIED_BANNER
    assert res.provisional is False
    assert res.benchmark_valid is True
    verified_cases = [c.to_verified_eval_case() for c in res.emitted_cases]
    assert len(verified_cases) == 40
    assert all(c.ground_truth is not None for c in verified_cases)

    # Original REAL files must remain byte-for-byte untouched.
    for e in manifest.entries:
        post_hash = hashlib.sha256((tmp_path / e.image_path).read_bytes()).hexdigest()
        assert post_hash == pre_real_hashes[e.task_id]

    # Verify lineage, control images, and zero answer leakage in filenames/prompts.
    for lr in res.lineage:
        assert lr.real_oracle_outcome == OracleOutcome.PASS
        assert lr.twin_oracle_outcome == OracleOutcome.PASS
        assert lr.pixel_diff is not None and lr.pixel_diff.passed is True
        assert lr.mismatched_donor_task_id is not None
        assert lr.mismatched_donor_task_id != lr.task_id
        assert lr.validation_status == ValidationStatus.TASK1_VERIFIED
        assert lr.provisional is False
        assert lr.benchmark_valid is True

        # Verify BLANK frame has no data ink (only neutral outer frame border + white interior).
        blank_disk = tmp_path / lr.blank_image_path  # type: ignore[operator]
        with Image.open(blank_disk) as im:
            arr = np.asarray(im.convert("RGB"))
            assert im.size == (1200, 800)
            interior = arr[150:650, 150:1050]
            assert np.all(interior == 255)

        # Filenames must only carry task_id + condition (no leaked values).
        assert Path(lr.blank_image_path).name == f"{lr.task_id}_blank.png"  # type: ignore[arg-type]
        assert Path(lr.mismatched_image_path).name == f"{lr.task_id}_mismatched.png"  # type: ignore[arg-type]
        assert Path(lr.twin_image_path).name == f"{lr.task_id}_twin.png"  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "axis,idx",
    [
        (AxisId.COUNTER_PRIOR_LEGEND, 4),
        (AxisId.MULTI_PANEL_CROSS_REF, 2),
        (AxisId.DENSE_OVERLAP_GRID, 1),
        (AxisId.NON_TEXTUAL_INFERENCE, 1),
        (AxisId.DIRECTED_GRAPH_TRACING, 1),
    ],
)
def test_exactly_one_source_field_mutated_per_axis(tmp_path: Path, axis: AxisId, idx: int):
    engine = VariationEngine()
    renderer = ProceduralRenderer()
    real_spec = engine.generate_case(axis=axis, tier=DifficultyTier.TIER_1, index=idx)
    real_entry = renderer.render_task(real_spec, tmp_path / f"{real_spec.task_id}_real.png")

    twin_spec, changed_field, old_val, new_val, _ = _apply_single_field_mutation(
        real_spec, real_entry, attempt=0
    )

    diffs = _diff_leaf_paths(real_spec.structured_spec, twin_spec.structured_spec)
    assert len(diffs) == 1, f"Expected exactly 1 changed field, got {diffs}"
    diff_path, d_old, d_new = diffs[0]
    assert f"structured_spec.{diff_path}" == changed_field
    assert d_old == old_val
    assert d_new == new_val
    assert d_old != d_new
    assert twin_spec.spec_hash != real_spec.spec_hash
    assert twin_spec.question == real_spec.question


def test_deterministic_repeated_mutator_runs(tmp_path: Path):
    specs, manifest, renderer = _build_clean_batch(tmp_path)
    mutator = CounterfactualMutator(renderer=renderer)

    r1 = mutator.process_batch(
        specs[:4],
        manifest.entries[:4],
        controls_dir=tmp_path / "run1_ctrl",
        twins_dir=tmp_path / "run1_twin",
        repo_root=tmp_path,
    )
    r2 = mutator.process_batch(
        specs[:4],
        manifest.entries[:4],
        controls_dir=tmp_path / "run2_ctrl",
        twins_dir=tmp_path / "run2_twin",
        repo_root=tmp_path,
    )

    assert len(r1.lineage) == len(r2.lineage) == 4
    for l1, l2 in zip(r1.lineage, r2.lineage):
        assert l1.changed_field == l2.changed_field
        assert l1.old_value == l2.old_value
        assert l1.new_value == l2.new_value
        assert l1.mismatched_donor_task_id == l2.mismatched_donor_task_id
        assert l1.pixel_diff == l2.pixel_diff
        assert (tmp_path / l1.twin_image_path).read_bytes() == (tmp_path / l2.twin_image_path).read_bytes()  # type: ignore[arg-type]
        assert (tmp_path / l1.blank_image_path).read_bytes() == (tmp_path / l2.blank_image_path).read_bytes()  # type: ignore[arg-type]


def test_pixel_diff_rejects_unintended_global_and_noop_changes(tmp_path: Path):
    engine = VariationEngine()
    renderer = ProceduralRenderer()
    real_spec = engine.generate_case(AxisId.NON_TEXTUAL_INFERENCE, DifficultyTier.TIER_1, 1)
    real_path = tmp_path / "real.png"
    real_entry = renderer.render_task(real_spec, real_path)

    twin_spec, _, _, _, region = _apply_single_field_mutation(real_spec, real_entry, attempt=0)
    twin_path = tmp_path / "twin.png"
    ylims = {tf.panel_id: tf.data_ylim for tf in real_entry.pixel_to_data}
    renderer.render_task(twin_spec, twin_path, panel_ylims_override=ylims)

    cfg = MutatorConfig()
    # 1. Clean localized diff passes
    ok = verify_localized_pixel_diff(real_path, twin_path, region, cfg)
    assert ok.passed is True
    assert ok.localized_fraction >= 0.85

    # 2. Identical image (no visual change) rejected
    noop = verify_localized_pixel_diff(real_path, real_path, region, cfg)
    assert noop.passed is False
    assert "Changed pixel count" in (noop.rejection_reason or "")

    # 3. Unintended patch outside expected region rejected
    tampered_local = tmp_path / "twin_unintended.png"
    tampered_local.write_bytes(twin_path.read_bytes())
    with Image.open(tampered_local) as im:
        canvas = im.convert("RGB")
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([15, 15, 120, 120], fill=(0, 0, 0))
        canvas.save(tampered_local, format="PNG")
    bad_local = verify_localized_pixel_diff(real_path, tampered_local, region, cfg)
    assert bad_local.passed is False
    assert "Unexplained pixels outside mutated region" in (bad_local.rejection_reason or "")

    # 4. Global change (> 18% of canvas) rejected
    tampered_global = tmp_path / "twin_global.png"
    tampered_global.write_bytes(twin_path.read_bytes())
    with Image.open(tampered_global) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
        arr[:400, :600] = (200, 220, 240)  # 25% of pixels altered
        Image.fromarray(arr).save(tampered_global, format="PNG")
    bad_global = verify_localized_pixel_diff(real_path, tampered_global, region, cfg)
    assert bad_global.passed is False
    assert "Global/excessive visual change" in (bad_global.rejection_reason or "")


def test_task1_unavailable_vs_verified_behavior_and_rejected_separation(tmp_path: Path):
    engine = VariationEngine()
    renderer = ProceduralRenderer()
    # Include 2 passing Axis 1 cases + 1 Task-4-failing Axis 1 case (ax1_t1_001 fails answer_margin)
    specs = [
        engine.generate_case(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_1, 1),
        engine.generate_case(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_1, 4),
        engine.generate_case(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_1, 5),
    ]
    manifest = renderer.render_suite(specs, tmp_path / "real", repo_root=tmp_path)

    # A. Task 1 unavailable (ProvisionalTask1Adapter explicitly selected)
    engine_prov = VariationEngine(task1_adapter=ProvisionalTask1Adapter())
    specs_prov = [
        engine_prov.generate_case(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_1, 1),
        engine_prov.generate_case(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_1, 4),
        engine_prov.generate_case(AxisId.COUNTER_PRIOR_LEGEND, DifficultyTier.TIER_1, 5),
    ]
    manifest_prov = renderer.render_suite(specs_prov, tmp_path / "real_prov", repo_root=tmp_path)
    mut_prov = CounterfactualMutator(renderer=renderer, task1_adapter=ProvisionalTask1Adapter())
    res_prov = mut_prov.process_batch(
        specs_prov,
        manifest_prov.entries,
        controls_dir=tmp_path / "p_ctrl",
        twins_dir=tmp_path / "p_twin",
        repo_root=tmp_path,
    )
    assert res_prov.provisional is True
    assert res_prov.benchmark_valid is False
    assert PROVISIONAL_BANNER in res_prov.integration_status
    assert res_prov.real_oracle_rejected == 1
    assert res_prov.real_oracle_passed == 2
    assert len(res_prov.rejected_lineage) == 1
    assert res_prov.rejected_lineage[0].validation_status == ValidationStatus.REJECTED
    assert res_prov.twin_count == 2
    assert res_prov.total_emitted_cases == 8
    assert res_prov.control_rate == 0.5
    with pytest.raises(UnverifiedGroundTruthError):
        res_prov.emitted_cases[0].to_verified_eval_case()

    # B. Task 1 verified adapter injected
    class VerifiedStubAdapter:
        @property
        def is_provisional(self) -> bool:
            return False

        def build_scene_graph(self, spec: ProvisionalTaskSpec) -> dict:
            return {"task_id": spec.task_id, "spec_hash": spec.spec_hash}

        def solve_ground_truth(
            self, scene_graph: dict, spec: ProvisionalTaskSpec
        ) -> GroundTruthResolution:
            return GroundTruthResolution(
                status="VERIFIED_TASK1",
                verified=True,
                benchmark_valid=True,
                answer_type=spec.answer_type,
                ground_truth=spec.choices[0] if spec.choices else 50.0,
                choices=spec.choices,
                distractors=[
                    Distractor(
                        value=spec.choices[1] if spec.choices else 10.0,
                        cause=spec.expected_distractor_causes[0],
                    )
                ],
                prior_answer=spec.choices[1] if spec.choices else 10.0,
                scene_graph_hash=spec.spec_hash,
            )

    mut_ver = CounterfactualMutator(renderer=renderer, task1_adapter=VerifiedStubAdapter())
    res_ver = mut_ver.process_batch(
        specs,
        manifest.entries,
        controls_dir=tmp_path / "v_ctrl",
        twins_dir=tmp_path / "v_twin",
        repo_root=tmp_path,
    )
    assert res_ver.provisional is False
    assert res_ver.benchmark_valid is True
    assert all(c.validation_status == ValidationStatus.TASK1_VERIFIED for c in res_ver.emitted_cases)
    eval_cases = [c.to_verified_eval_case() for c in res_ver.emitted_cases]
    assert len(eval_cases) == 8
    assert all(isinstance(ec, EvalCase) for ec in eval_cases)
    assert {ec.condition for ec in eval_cases} == {
        EvalCondition.REAL,
        EvalCondition.TWIN,
        EvalCondition.BLANK,
        EvalCondition.MISMATCHED,
    }


def test_mutator_isolated_from_evaluator_and_task6():
    forbidden = (
        "litellm",
        "streamlit",
        "factory.evaluator",
        "factory.grader",
        "factory.normalizer",
        "factory.cli",
        "factory.reporter",
    )
    root = Path(__file__).resolve().parent.parent
    tree = ast.parse((root / "factory" / "mutator.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden)
