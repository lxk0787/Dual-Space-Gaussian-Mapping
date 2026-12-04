import importlib.util
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/generate-deadline-outdoor-dev-report.py"


def load_report_module():
    spec = importlib.util.spec_from_file_location("deadline_outdoor_report", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_geometry(root, *, center=1.0):
    map_dir = root / "maps/gmmap"
    raw_dir = root / "raw_predictions"
    map_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    (map_dir / "map.gmmap").write_bytes(b"native-map")
    np.savez(
        raw_dir / "gmmap_ellipsoids.npz",
        component_ids=np.array([7], dtype=np.uint64),
        means=np.array([[center, 2.0, 3.0]], dtype=np.float32),
        covariances=np.eye(3, dtype=np.float32)[None],
        is_free=np.array([False]),
        semantic_labels=np.array([4], dtype=np.uint16),
    )


def test_geometry_comparison_uses_only_exact_geometry_arrays(tmp_path):
    report = load_report_module()
    reference = tmp_path / "reference"
    same_geometry = tmp_path / "same"
    changed_geometry = tmp_path / "changed"
    write_geometry(reference)
    write_geometry(same_geometry)
    write_geometry(changed_geometry, center=np.nextafter(np.float32(1.0), np.float32(2.0)))

    # A semantic-only change must not invalidate reuse of the geometry view.
    with np.load(same_geometry / "raw_predictions/gmmap_ellipsoids.npz") as data:
        np.savez(
            same_geometry / "raw_predictions/gmmap_ellipsoids.npz",
            **{key: data[key] for key in data.files if key != "semantic_labels"},
            semantic_labels=np.array([19], dtype=np.uint16),
        )

    exact = report.compare_geometry(reference, same_geometry)
    changed = report.compare_geometry(reference, changed_geometry)
    assert exact["exact"] is True
    assert exact["ellipsoid_arrays"]["means"]["exact"] is True
    assert changed["exact"] is False
    assert changed["ellipsoid_arrays"]["means"]["exact"] is False


def test_missing_variant_is_retained_explicitly(tmp_path):
    report = load_report_module()
    spec = report.VariantSpec(
        "future_variant",
        tmp_path / "not-finished",
        "main-development",
        "trace-verified",
        "future result",
    )
    result = report.collect_variant(spec, tmp_path / "reference")
    assert result["status"] == "missing"
    assert result["name"] == "future_variant"
    assert len(result["missing"]) == 4
    assert result["table"] == "main-development"


def test_distribution_is_deterministic_and_complete():
    report = load_report_module()
    result = report.distribution([4.0, 1.0, 3.0, 2.0])
    assert result == {
        "n": 4,
        "sum": 10.0,
        "mean": 2.5,
        "p50": 2.5,
        "p95": 3.8499999999999996,
        "min": 1.0,
        "max": 4.0,
    }


def test_expected_variants_retain_gate_neutral_and_negative_results(tmp_path):
    report = load_report_module()
    variants = {row.name: row for row in report.expected_variants(tmp_path, tmp_path / "v47")}
    assert variants["v59_evidence_gate_proposals_neutral"].path == (
        tmp_path / "v59-evidence-gate-proposals/seq08/seed-0"
    )
    assert "exactly the v55 metrics" in variants["v59_evidence_gate_proposals_neutral"].description
    assert "exactly the v56 metrics" in variants["v60_evidence_gate_language_neutral"].description
    assert "negative" in variants["v61_fastsam_taxonomy_negative"].description


def test_decoder_collector_prefers_current_decoder_key():
    report = load_report_module()
    assert report.decoder_metrics(
        {"decoder": {"current": 1}, "instance_decoder": {"old": 2}}
    ) == {"current": 1}
    assert report.decoder_metrics({"instance_decoding": {"legacy": 3}}) == {
        "legacy": 3
    }


def test_proposal_frontend_parses_embedded_frame_schema_without_conflating_timing():
    report = load_report_module()
    summary = report.summarize_proposal_frontend({
        "status": "complete",
        "selected_frames": [0, 1],
        "peak_vram_bytes": 9,
        "frames": [
            {"frame_id": 0, "network_s": 0.01, "processing_and_write_s": 0.08,
             "raw_masks": 7, "cached_masks": 5, "output": {"bytes": 100}},
            {"frame_id": 1, "network_s": 0.02, "processing_and_write_s": 0.10,
             "raw_masks": 9, "cached_masks": 6, "output": {"bytes": 120}},
        ],
    })
    assert summary["frame_rows"] == 2
    assert summary["cache_bytes"] == 220
    assert summary["timing"]["network_s"]["mean"] == 0.015
    assert summary["timing"]["processing_and_write_s"]["mean"] == 0.09
    assert summary["preferred_total_timing_key"] == "processing_and_write_s"


def test_semantic_plot_data_keeps_protocol_and_metric_denominators(tmp_path):
    report = load_report_module()
    diagnostics = {
        "protocol": "100 common-query frames, unlike all-scan variants",
        "causality": "continuous is noncausal",
        "semantic_stage_loss": {
            "aggregate": {
                "frontend": {
                    "miou_fixed_taxonomy": 0.2,
                    "miou_gt_present_diagnostic": 0.3,
                },
                "final_map": {
                    "miou_fixed_taxonomy": 0.19,
                    "miou_gt_present_diagnostic": 0.29,
                },
            },
            "target_classes": {
                "person": {
                    "gt_points": 10,
                    "both_correct": 1,
                    "frontend_correct_map_wrong": 2,
                    "frontend_wrong_map_correct": 3,
                }
            },
        },
        "continuous_query": {
            "person": {
                "decoders": {
                    "continuous_parent": {"accuracy": 0.1},
                    "continuous_parent_and_local_modes": {"accuracy": 0.2},
                }
            }
        },
    }
    data = report.plot_semantic_diagnostics(diagnostics, tmp_path)
    person = data["class_rows"][0]
    assert person["frontend_accuracy"] == 0.3
    assert person["final_surface_accuracy"] == 0.4
    assert data["fixed19_vs_gt_present"]["frontend"] == {
        "miou_fixed_taxonomy": 0.2,
        "miou_gt_present_diagnostic": 0.3,
    }
    assert (tmp_path / "05_semantic_stage_diagnostics_data.json").is_file()
    assert (tmp_path / "05_semantic_stage_diagnostics.png").is_file()
