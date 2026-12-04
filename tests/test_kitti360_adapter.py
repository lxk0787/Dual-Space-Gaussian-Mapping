import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

from gmmapro.evaluation.kitti360 import adapter_manifest_sequence

from gmmapro.outdoor import (
    Kitti360Dataset,
    Kitti360DatasetConfig,
    kitti360_remote_archives,
    kitti360_subset_members,
    sequence_name,
)
from gmmapro.outdoor.kitti360 import read_matrix_file, selected_frame_ids


def _download_module():
    path = Path(__file__).parents[1] / "scripts" / "download-kitti360-subset.py"
    spec = importlib.util.spec_from_file_location("download_kitti360_subset", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _benchmark_module():
    path = Path(__file__).parents[1] / "scripts" / "run-kitti360-semantic-benchmark.py"
    spec = importlib.util.spec_from_file_location("run_kitti360_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_kitti360_fixture(root: Path) -> None:
    sequence = sequence_name(0)
    calibration = root / "calibration"
    pose_dir = root / "data_poses" / sequence
    image_dir = root / "data_2d_raw" / sequence / "image_00" / "data_rect"
    velo_dir = root / "data_3d_raw" / sequence / "velodyne_points" / "data"
    for directory in (calibration, pose_dir, image_dir, velo_dir):
        directory.mkdir(parents=True, exist_ok=True)
    (calibration / "perspective.txt").write_text(
        "\n".join(
            (
                "P_rect_00: 4 0 1 0 0 4 1 0 0 0 1 0",
                "R_rect_00: 1 0 0 0 1 0 0 0 1",
                "S_rect_00: 3 3",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    (calibration / "calib_cam_to_velo.txt").write_text(
        "cam0: 1 0 0 0 0 1 0 0 0 0 1 0\n", encoding="utf-8"
    )
    (pose_dir / "cam0_to_world.txt").write_text(
        "0 1 0 0 10 0 1 0 20 0 0 1 30 0 0 0 1\n"
        "11 1 0 0 11 0 1 0 21 0 0 1 31 0 0 0 1\n",
        encoding="utf-8",
    )
    rgb = np.zeros((3, 3, 3), dtype=np.uint8)
    rgb[:, :, 1] = 127
    assert cv2.imwrite(str(image_dir / "0000000000.png"), rgb)
    assert cv2.imwrite(str(image_dir / "0000000011.png"), rgb)
    # Two returns hit pixel (1, 1); the nearest point must win.
    scan0 = np.asarray(
        [
            [0.0, 0.0, 4.0, 0.1],
            [0.0, 0.0, 2.0, 0.2],
            [0.5, 0.0, 2.0, 0.3],
            [0.0, 0.0, -1.0, 0.4],
        ],
        dtype=np.float32,
    )
    scan0.tofile(velo_dir / "0000000000.bin")
    scan0.tofile(velo_dir / "0000000011.bin")


def _write_kitti360_official_zip_layout_fixture(root: Path) -> None:
    sequence = sequence_name(0)
    calibration = root / "calibration"
    sequence_dir = root / sequence
    image_dir = sequence_dir / "image_00" / "data_rect"
    velo_dir = sequence_dir / "velodyne_points" / "data"
    for directory in (calibration, sequence_dir, image_dir, velo_dir):
        directory.mkdir(parents=True, exist_ok=True)
    (calibration / "perspective.txt").write_text(
        "P_rect_00: 4 0 1 0 0 4 1 0 0 0 1 0\n"
        "R_rect_00: 1 0 0 0 1 0 0 0 1\n"
        "S_rect_00: 3 3\n",
        encoding="utf-8",
    )
    (calibration / "calib_cam_to_velo.txt").write_text(
        "cam0: 1 0 0 0 0 1 0 0 0 0 1 0\n", encoding="utf-8"
    )
    (sequence_dir / "cam0_to_world.txt").write_text(
        "0 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\n",
        encoding="utf-8",
    )
    assert cv2.imwrite(str(image_dir / "0000000000.png"), np.zeros((3, 3, 3), np.uint8))
    np.asarray([[0.0, 0.0, 2.0, 0.1]], dtype=np.float32).tofile(
        velo_dir / "0000000000.bin"
    )


def test_kitti360_paths_and_subset_members_are_sequence_local():
    assert sequence_name(0) == "2013_05_28_drive_0000_sync"
    archives = kitti360_remote_archives(0, 0)
    assert archives["image"].endswith("2013_05_28_drive_0000_sync_image_00.zip")
    members = kitti360_subset_members(0, [0, 11], 0)
    assert members["image"][0].endswith("/image_00/data_rect/0000000000.png")
    assert members["velodyne"][1].endswith("/velodyne_points/data/0000000011.bin")
    assert "data_3d_semantics/train/2013_05_28_drive_0000_sync/static/" in members["3d_semantics"]


def test_ovi_adapter_manifest_sequence_is_required_and_sequence_local():
    assert adapter_manifest_sequence({"source": {"sequence": 2}}) == 2
    assert adapter_manifest_sequence({"source": {"sequence": "0005"}}) == 5
    with pytest.raises(ValueError, match="source.sequence"):
        adapter_manifest_sequence({})
    with pytest.raises(ValueError, match="non-negative integer"):
        adapter_manifest_sequence({"source": {"sequence": -1}})
    with pytest.raises(ValueError, match="non-negative integer"):
        adapter_manifest_sequence({"source": {"sequence": 2.5}})


def test_selected_frame_ids_intersects_available_pose_frames():
    assert selected_frame_ids(0, 40, 11, [0, 1, 11, 22, 33, 39]) == (0, 11, 22, 33)
    with pytest.raises(ValueError):
        selected_frame_ids(-1, 10, 1, [0])


def test_read_matrix_file_supports_kitti_calibration_shapes(tmp_path):
    path = tmp_path / "calib.txt"
    path.write_text(
        "T: 1 0 0 1 0 1 0 2 0 0 1 3\n"
        "R: 1 0 0 0 1 0 0 0 1\n"
        "S: 1408 376\n",
        encoding="utf-8",
    )
    matrices = read_matrix_file(path)
    assert matrices["T"].shape == (4, 4)
    assert matrices["T"][0, 3] == 1
    assert matrices["R"].shape == (4, 4)
    assert matrices["S"].tolist() == [1408.0, 376.0]
    bare = tmp_path / "bare.txt"
    bare.write_text("1 0 0 1 0 1 0 2 0 0 1 3\n", encoding="utf-8")
    bare_matrices = read_matrix_file(bare)
    assert bare_matrices["__default__"][2, 3] == 3


def test_kitti360_dataset_projects_sparse_lidar_depth(tmp_path):
    _write_kitti360_fixture(tmp_path)
    dataset = Kitti360Dataset(
        Kitti360DatasetConfig(root=tmp_path, start=0, end=12, step=11, max_depth_m=10.0)
    )
    assert dataset.selected_indices() == (0, 11)
    frames = list(dataset)
    assert len(frames) == 2
    assert frames[0].rgb.shape == (3, 3, 3)
    assert frames[0].intrinsics[0, 0] == 4.0
    assert frames[0].world_from_camera[0, 3] == 10.0
    assert frames[1].world_from_camera[0, 3] == 11.0
    assert frames[0].depth_m[1, 1] == pytest.approx(2.0)
    assert frames[0].depth_m[1, 2] == pytest.approx(2.0)


def test_kitti360_dataset_accepts_official_zip_extraction_layout(tmp_path):
    _write_kitti360_official_zip_layout_fixture(tmp_path)
    dataset = Kitti360Dataset(
        Kitti360DatasetConfig(root=tmp_path, start=0, end=1, step=1, max_depth_m=10.0)
    )
    frame = next(iter(dataset))
    assert frame.frame_id == 0
    assert frame.depth_m[1, 1] == pytest.approx(2.0)


def test_download_subset_estimator_expands_directory_members():
    module = _download_module()

    class Info:
        def __init__(self, filename, file_size, compress_size):
            self.filename = filename
            self.file_size = file_size
            self.compress_size = compress_size

    class FakeZip:
        def infolist(self):
            return [
                Info("root/static/", 0, 0),
                Info("root/static/a.ply", 10, 3),
                Info("root/static/b.ply", 20, 4),
                Info("root/other.txt", 7, 2),
            ]

    estimate = module.estimate_archive(FakeZip(), ["root/static/"])
    assert estimate["members"] == ["root/static/a.ply", "root/static/b.ply"]
    assert estimate["compressed_bytes"] == 7
    assert estimate["uncompressed_bytes"] == 30
    with pytest.raises(FileNotFoundError):
        module.estimate_archive(FakeZip(), ["missing.txt"])


def test_download_extract_members_skips_matching_existing_files(tmp_path):
    module = _download_module()

    class Info:
        file_size = 4

    target = tmp_path / "a.bin"
    target.write_bytes(b"data")
    result = module.extract_members(
        "https://example.invalid/archive.zip",
        {"a.bin": Info()},
        ["a.bin"],
        tmp_path,
        workers=2,
        timeout_s=1.0,
        retries=1,
    )
    assert result["downloaded_count"] == 0
    assert result["skipped_count"] == 1
    assert result["skipped"][0]["sha256"]


def test_benchmark_reuses_only_existing_frozen_frame(tmp_path):
    module = _benchmark_module()

    class Provider:
        def __init__(self, value):
            self.value = value
            self.calls = 0

        def predict(self, frame):
            self.calls += 1
            return self.value

    live = Provider("live")
    cached = Provider("cached")
    path = tmp_path / "0000000042.npz"
    value, hit = module.predict_with_optional_cache(object(), live, cached, path)
    assert (value, hit, live.calls, cached.calls) == ("live", False, 1, 0)
    path.touch()
    value, hit = module.predict_with_optional_cache(object(), live, cached, path)
    assert (value, hit, live.calls, cached.calls) == ("cached", True, 1, 1)
