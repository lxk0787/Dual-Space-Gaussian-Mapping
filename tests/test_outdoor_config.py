import json
from dataclasses import asdict
from pathlib import Path

import pytest

from gmmapro.outdoor import (
    gaussian_semantic_config_from_mapping,
    load_extended_benchmark_json,
)


ROOT = Path(__file__).resolve().parents[1]


def test_v17_controls_are_not_silently_dropped_by_dataset_runners():
    payload = json.loads(
        (ROOT / "configs/benchmark/tartanground_outdoor_view_consistency_v17.json")
        .read_text(encoding="utf-8")
    )
    runtime = asdict(
        gaussian_semantic_config_from_mapping(
            payload["gmmap"], semantic_stride=1
        )
    )

    assert runtime["semantic_stride"] == 1
    assert runtime["semantic_frame_evidence_power"] == 0.5
    assert runtime["mode_frame_evidence_power"] == 0.5
    assert runtime["mode_prior_observation_power"] == 0.5
    assert runtime["mode_activation_use_baseline"] is True
    assert runtime["mode_activation_baseline_m"] == 0.75
    assert runtime["mode_max_per_component_class"] == 64


def test_nonsemantic_benchmark_metadata_is_ignored_but_overrides_are_checked():
    runtime = gaussian_semantic_config_from_mapping(
        {"support_sigma": 4.0, "official_surface_projection": "protocol_voxel_centers"},
        overrides={"candidate_components": 3},
    )
    assert runtime.support_sigma == 4.0
    assert runtime.candidate_components == 3
    with pytest.raises(KeyError):
        gaussian_semantic_config_from_mapping({}, overrides={"not_a_field": 1})


def test_extended_benchmark_json_deep_merges_and_rejects_duplicates(tmp_path):
    (tmp_path / "base.json").write_text(
        '{"evaluation":{"radius":1.5,"k":5},"seed":0}', encoding="utf-8"
    )
    child = tmp_path / "child.json"
    child.write_text(
        '{"extends":"base.json","evaluation":{"radius":2.0}}',
        encoding="utf-8",
    )
    assert load_extended_benchmark_json(child) == {
        "extends": "base.json",
        "evaluation": {"radius": 2.0, "k": 5},
        "seed": 0,
    }

    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"seed":0,"seed":1}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_extended_benchmark_json(duplicate)


def test_archived_resolved_config_does_not_reload_parent(tmp_path):
    archived = tmp_path / "resolved_config.json"
    payload = {"extends": "missing.json", "gmmap": {"support_sigma": 3.0},
               "dataset": {}, "input": {}, "resolved": {"seed": 0}}
    archived.write_text(json.dumps(payload))
    before = archived.read_bytes()
    result = load_extended_benchmark_json(archived, resolved=True)
    assert result == {k: v for k, v in payload.items() if k != "extends"}
    assert archived.read_bytes() == before
    # A later parent must never alter frozen replay, even if it becomes available.
    (tmp_path / "missing.json").write_text('{"gmmap":{"minimum_likelihood":0.9}}')
    assert load_extended_benchmark_json(archived, resolved=True) == result


@pytest.mark.parametrize("payload", [[], {"extends": "missing.json", "gmmap": {}},
                                    {"dataset": {}, "gmmap": {}, "input": {}, "resolved": []}])
def test_resolved_replay_rejects_unresolved_or_malformed_payload(tmp_path, payload):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_extended_benchmark_json(path, resolved=True)


@pytest.mark.parametrize("candidate,base", [
    ("kitti360_outdoor_v46_committed_support_dev.json",
     "kitti360_outdoor_v22_appearance_ellipsoid_dev.json"),
    ("semantickitti_outdoor_v46_committed_support_dev.json",
     "semantickitti_outdoor_v34_cached_graph_control_dev.json"),
])
def test_v46_freezes_frontend_geometry_and_existing_thresholds(candidate, base):
    folder = ROOT / "configs/benchmark"
    candidate_config = load_extended_benchmark_json(folder / candidate)
    base_config = load_extended_benchmark_json(folder / base)
    candidate_runtime = asdict(gaussian_semantic_config_from_mapping(candidate_config["gmmap"]))
    base_runtime = asdict(gaussian_semantic_config_from_mapping(base_config["gmmap"]))
    assert {key for key in candidate_runtime if candidate_runtime[key] != base_runtime[key]} == {
        "region_surface_local_override", "region_surface_override_sources",
    }
    for key in set(candidate_config) | set(base_config):
        if key not in {"extends", "gmmap", "condition", "status", "protocol"}:
            assert candidate_config.get(key) == base_config.get(key), key
