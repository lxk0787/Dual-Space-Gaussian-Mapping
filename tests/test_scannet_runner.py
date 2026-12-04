import runpy
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_runner():
    return runpy.run_path(str(ROOT / "scripts" / "run-scannet-benchmark.py"))


def test_official_range_matches_upstream_integer_step(tmp_path):
    scene = tmp_path / "scene0011_00"
    for folder, suffix in (("color", ".jpg"), ("depth", ".png"), ("pose", ".txt")):
        directory = scene / folder
        directory.mkdir(parents=True)
        for frame in (0, 2373):
            (directory / (str(frame) + suffix)).touch()
    start, end, step, selected = load_runner()["official_range"](scene)
    assert (start, end, step) == (0, 2374, 11)
    assert selected == list(range(0, 2374, 11))
    assert len(selected) == 216


def test_available_frames_uses_rgb_depth_pose_intersection(tmp_path):
    scene = tmp_path / "scene"
    for folder, suffix, frames in (
        ("color", ".jpg", (0, 1, 2)),
        ("depth", ".png", (0, 2)),
        ("pose", ".txt", (0, 1, 2)),
    ):
        directory = scene / folder
        directory.mkdir(parents=True)
        for frame in frames:
            (directory / (str(frame) + suffix)).touch()
    assert load_runner()["available_frame_ids"](scene) == [0, 2]


def test_cropformer_scannet_names_are_sorted_by_numeric_frame_id():
    module = runpy.run_path(str(ROOT / "scripts" / "generate-cropformer-masks.py"))
    selected = module["select_frame_images"](
        ["10.jpg", "2.jpg", "1.jpg", "21.jpg"], 0, 22, 2
    )
    assert selected == [(2, "2.jpg"), (10, "10.jpg")]


def test_rayfronts_mapping_sends_ignored_nyu_classes_to_background(tmp_path):
    table = tmp_path / "labels.tsv"
    pd.DataFrame(
        {
            "nyu40id": [0, 1, 2, 3],
            "nyu40class": ["unlabeled", "wall", "chair", "table"],
        }
    ).to_csv(table, sep="\t", index=False)
    module = runpy.run_path(
        str(ROOT / "scripts" / "export-scannet-ovi-to-rayfronts.py")
    )
    _, kept, raw_to_index = module["rayfronts_nyu_mapping"](table)
    assert kept == [0, 2, 3]
    assert raw_to_index.tolist() == [0, 0, 1, 2]


def test_rayfronts_with_structure_mapping_only_ignores_other_classes(tmp_path):
    table = tmp_path / "labels.tsv"
    pd.DataFrame(
        {
            "nyu40id": [0, 1, 2, 3, 4],
            "nyu40class": ["unlabeled", "wall", "chair", "door", "otherprop"],
        }
    ).to_csv(table, sep="\t", index=False)
    module = runpy.run_path(
        str(ROOT / "scripts" / "export-scannet-ovi-to-rayfronts.py")
    )
    _, kept, raw_to_index = module["rayfronts_nyu_mapping"](
        table, ignored=module["WITH_STRUCTURE_IGNORED"]
    )
    assert kept == [0, 1, 2, 3]
    assert raw_to_index.tolist() == [0, 1, 2, 3, 0]


def test_rayfronts_map_cache_reuse_is_hardlinked(tmp_path):
    module = runpy.run_path(
        str(ROOT / "scripts" / "run-rayfronts-scannet-benchmark.py")
    )
    source_run = tmp_path / "source"
    source_cache = source_run / "ScanNetDataset" / "scene0011_00"
    source_cache.mkdir(parents=True)
    (source_cache / "map.pt").write_bytes(b"frozen-map")
    (source_cache / "cfg.yaml").write_text("seed: 0\n")
    target_run = tmp_path / "target"
    audit = module["reuse_map_cache"](
        source_run, target_run, "scene0011_00"
    )
    assert audit["map_reused_by_hardlink"] is True
    assert (target_run / "ScanNetDataset/scene0011_00/map.pt").read_bytes() == b"frozen-map"


def test_ovi18_rayfronts_selection_converts_step_to_frame_skip(tmp_path):
    module = runpy.run_path(
        str(ROOT / "scripts" / "run-rayfronts-scannet-ovi18.py")
    )
    scene = tmp_path / "scene"
    for name, suffix in (("color", ".jpg"), ("depth", ".png"), ("pose", ".txt")):
        directory = scene / name
        directory.mkdir(parents=True)
        for frame in range(1001):
            (directory / (str(frame) + suffix)).touch()
    selection = module["ovi_selection"](scene)
    assert selection["step"] == 5
    assert selection["rayfronts_frame_skip"] == 4
    assert selection["selected_frame_ids"] == list(range(0, 1001, 5))


def test_ovi18_class_filtered_metrics_ignore_structural_gt():
    module = runpy.run_path(
        str(ROOT / "scripts" / "evaluate-scannet-ovi18-class-sets.py")
    )
    # NYU40: wall=1, chair=5, table=7.  The wall error must not affect the
    # object-only result, while a missing table remains a false negative.
    result = module["semantic_metrics"](
        np.asarray([1, 1, 5, 5, 7]),
        np.asarray([0, 0, 5, 5, 0]),
        [5, 7],
    )
    assert result["semantic_miou"] == pytest.approx(0.5)
    assert result["semantic_macc"] == pytest.approx(0.5)
    assert result["semantic_accuracy"] == pytest.approx(2 / 3)


def test_rayfronts_runner_pins_python311_interpreter():
    module = runpy.run_path(
        str(ROOT / "scripts" / "run-rayfronts-scannet-benchmark.py")
    )
    assert module["DEFAULT_RAYFRONTS_PYTHON"] == Path(
        "/opt/conda/envs/ovo/bin/python"
    )


def test_rayfronts_runner_uses_valid_headless_hydra_override():
    source = (ROOT / "scripts" / "run-rayfronts-scannet-benchmark.py").read_text()
    assert '"~vis"' in source
    assert '"vis=null",' not in source


def test_adapted_runner_rejects_duplicate_sources_and_gt_hash_mismatch(tmp_path):
    module = runpy.run_path(
        str(ROOT / "scripts" / "run-scannet-rayfronts-adapted-benchmark.py")
    )
    method = "ovi_tsdf"
    scene = "scene0011_00"
    roots = [tmp_path / "a", tmp_path / "b"]
    for root in roots:
        (root / method / scene / "seed-0").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="expected one source run"):
        module["unique_source_run"](roots, method, scene, 0)

    for index, root in enumerate(roots):
        path = (
            root / "rayfronts_naradio" / scene / "seed-0"
            / "ScanNetDataset" / scene / "semseg_gt.pt"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes([index]))
    with pytest.raises(RuntimeError, match="ground truth differs"):
        module["unique_ground_truth"](roots, scene)


def test_adapted_runner_resolves_split_method_roots_without_mixing(tmp_path):
    module = runpy.run_path(
        str(ROOT / "scripts" / "run-scannet-rayfronts-adapted-benchmark.py")
    )
    ovi = (tmp_path / "ovi-0", tmp_path / "ovi-1")
    gmmap = (tmp_path / "gmmap-0", tmp_path / "gmmap-1")
    resolved = module["source_roots_by_method"](None, ovi, gmmap)
    assert resolved == {"ovi_tsdf": ovi, "gmmap_ovi_instance_gmm": gmmap}

    legacy = (tmp_path / "combined",)
    assert module["source_roots_by_method"](legacy, None, None) == {
        "ovi_tsdf": legacy,
        "gmmap_ovi_instance_gmm": legacy,
    }
    with pytest.raises(ValueError, match="cannot be mixed"):
        module["source_roots_by_method"](legacy, ovi, gmmap)
    with pytest.raises(ValueError, match="provide --source-runs-root"):
        module["source_roots_by_method"](None, ovi, None)


def test_cache_validator_accepts_documented_invalid_scannet_pose(tmp_path):
    module = runpy.run_path(str(ROOT / "scripts" / "run-replica-benchmark.py"))
    masks = tmp_path / "masks"
    depth = tmp_path / "depth"
    masks.mkdir()
    depth.mkdir()
    for frame in (0, 2):
        (masks / f"{frame}.png").touch()
    (depth / "00000_mask.png").touch()
    (masks / "cropformer_manifest.json").write_text(
        json.dumps(
            {
                "start": 0, "end": 4, "step": 2,
                "records": [
                    {"output": str(masks / "0.png")},
                    {"output": str(masks / "2.png")},
                ],
            }
        )
    )
    (depth / "depth_segments_manifest.json").write_text(
        json.dumps(
            {
                "start": 0, "end": 4, "step": 2,
                "records": [
                    {"frame_id": 0, "status": "success", "file": str(depth / "00000_mask.png")},
                    {"frame_id": 2, "status": "skipped_invalid_pose"},
                ],
            }
        )
    )
    assert module["validate_frozen_cache"](masks, depth, 0, 4, 2) == []
