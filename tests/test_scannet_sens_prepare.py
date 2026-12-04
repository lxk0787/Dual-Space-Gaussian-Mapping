import json
from pathlib import Path
import struct
import zipfile
import zlib

import numpy as np
import pytest

from gmmapro.datasets.scannet_sens import (
    SensFormatError,
    ensure_label_map,
    prepare_label_zip,
    prepare_scene,
    resolve_scenes,
)


def _jpeg(index: int) -> bytes:
    # Minimal marker stream with a 4x3 SOF0. It need not contain image scan data
    # because this synthetic fixture tests passthrough and metadata validation.
    sof = b"\x08\x00\x03\x00\x04\x01\x01\x11\x00"
    return b"\xff\xd8\xff\xc0" + struct.pack(">H", len(sof) + 2) + sof + b"\xff\xd9"


def _write_sens(
    path: Path,
    frame_count: int = 3,
    truncate: int = 0,
    invalid_pose_frame: int = -1,
    imu_frames: int = 0,
) -> None:
    identity = np.eye(4, dtype=np.float32)
    content = bytearray()
    content += struct.pack("<I", 4)
    name = b"synthetic"
    content += struct.pack("<Q", len(name)) + name
    for matrix in (identity, identity, identity, identity):
        content += struct.pack("<16f", *matrix.ravel())
    content += struct.pack("<iiIIIIfQ", 2, 1, 4, 3, 3, 2, 1000.0, frame_count)
    for frame_id in range(frame_count):
        pose = identity.copy()
        pose[0, 3] = frame_id
        if frame_id == invalid_pose_frame:
            pose[:] = -np.inf
        color = _jpeg(frame_id)
        raw_depth = (np.arange(6, dtype=np.uint16) + frame_id).tobytes()
        depth = zlib.compress(raw_depth)
        content += struct.pack("<16f", *pose.ravel())
        content += struct.pack("<QQQQ", frame_id, frame_id, len(color), len(depth))
        content += color + depth
    if imu_frames:
        content += struct.pack("<Q", imu_frames)
        content += bytes(imu_frames * 128)
    if truncate:
        content = content[:-truncate]
    path.write_bytes(content)


def _decode_test_png(path: Path) -> np.ndarray:
    payload = path.read_bytes()
    assert payload[:8] == b"\x89PNG\r\n\x1a\n"
    position = 8
    compressed = bytearray()
    width = height = None
    while position < len(payload):
        length, = struct.unpack(">I", payload[position : position + 4])
        kind = payload[position + 4 : position + 8]
        chunk = payload[position + 8 : position + 8 + length]
        position += 12 + length
        if kind == b"IHDR":
            width, height = struct.unpack(">II", chunk[:8])
        elif kind == b"IDAT":
            compressed += chunk
        elif kind == b"IEND":
            break
    scanlines = zlib.decompress(bytes(compressed))
    rows = []
    row_bytes = width * 2
    for row in range(height):
        start = row * (row_bytes + 1)
        assert scanlines[start] == 0
        rows.append(np.frombuffer(scanlines[start + 1 : start + 1 + row_bytes], dtype=">u2"))
    return np.stack(rows).astype(np.uint16)


def test_streaming_prepare_manifest_and_resume(tmp_path):
    sens = tmp_path / "scene0011_00.sens"
    scene = tmp_path / "processed" / "scene0011_00"
    _write_sens(sens)

    manifest = prepare_scene(sens, scene, frame_stride=2)
    assert manifest["selected_frame_ids"] == [0, 2]
    assert manifest["selected_frame_count"] == 2
    assert manifest["protocol_membership"] == ["ovi18", "rayfronts12"]
    assert {path.name for path in (scene / "color").iterdir()} == {"0.jpg", "2.jpg"}
    assert _decode_test_png(scene / "depth" / "2.png").tolist() == [
        [2, 3, 4], [5, 6, 7]
    ]
    assert np.loadtxt(scene / "pose" / "2.txt")[0, 3] == 2
    saved = json.loads((scene / "manifest.json").read_text())
    assert saved == manifest

    mtimes = {
        path: path.stat().st_mtime_ns
        for folder in ("color", "depth", "pose", "intrinsic")
        for path in (scene / folder).iterdir()
    }
    assert prepare_scene(sens, scene, frame_stride=2) == manifest
    assert {path: path.stat().st_mtime_ns for path in mtimes} == mtimes
    assert prepare_scene(sens, scene, frame_stride=2, verify_only=True) == manifest


def test_truncated_sens_is_reported_without_temporary_files(tmp_path):
    sens = tmp_path / "scene0011_00.sens"
    scene = tmp_path / "processed" / "scene0011_00"
    _write_sens(sens, truncate=5)
    with pytest.raises(SensFormatError, match="truncated SENS"):
        prepare_scene(sens, scene)
    assert not (scene / "manifest.json").exists()
    assert not [path for path in scene.rglob(".*") if path.is_file()]


def test_resume_rejects_outputs_from_different_stride(tmp_path):
    sens = tmp_path / "scene0011_00.sens"
    scene = tmp_path / "processed" / "scene0011_00"
    _write_sens(sens)
    prepare_scene(sens, scene, frame_stride=1)
    with pytest.raises(RuntimeError, match="outside this selection"):
        prepare_scene(sens, scene, frame_stride=2)


def test_invalid_scannet_pose_is_preserved_and_resumable(tmp_path):
    sens = tmp_path / "scene0011_00.sens"
    scene = tmp_path / "processed" / "scene0011_00"
    _write_sens(sens, invalid_pose_frame=1)
    first = prepare_scene(sens, scene)
    assert np.isneginf(np.loadtxt(scene / "pose" / "1.txt")).all()
    assert prepare_scene(sens, scene) == first
    assert prepare_scene(sens, scene, verify_only=True) == first


def test_optional_imu_trailer_is_validated(tmp_path):
    sens = tmp_path / "scene0011_00.sens"
    scene = tmp_path / "processed" / "scene0011_00"
    _write_sens(sens, imu_frames=2)
    manifest = prepare_scene(sens, scene)
    assert manifest["sensor"]["imu_frame_count"] == 2

    broken = tmp_path / "broken.sens"
    _write_sens(broken, imu_frames=2, truncate=1)
    with pytest.raises(SensFormatError, match="IMU trailer"):
        prepare_scene(broken, tmp_path / "broken")


def test_label_zip_safe_layout_and_resume(tmp_path):
    archive = tmp_path / "scene0011_00_2d-label-filt.zip"
    scene = tmp_path / "scene0011_00"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("label-filt/0.png", b"png0")
        output.writestr("nested/label-filt/1.png", b"png1")
        output.writestr("label-filt/readme.txt", b"ignored")
    result = prepare_label_zip(archive, scene, verify_only=False)
    root = scene / "scene0011_00_2d-label-filt" / "label-filt"
    assert result["count"] == 2
    assert (root / "0.png").read_bytes() == b"png0"
    assert (root / "1.png").read_bytes() == b"png1"
    assert prepare_label_zip(archive, scene, verify_only=True) == result


def test_shared_scene_manifest_preserves_optional_protocol_metadata(tmp_path):
    sens = tmp_path / "scene0011_00.sens"
    archive = tmp_path / "scene0011_00_2d-label-filt.zip"
    scene = tmp_path / "processed" / "scene0011_00"
    _write_sens(sens)
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("label-filt/0.png", b"png0")

    with_labels = prepare_scene(
        sens, scene, source_sha256=True, label_zip=archive
    )
    assert with_labels["labels"]["count"] == 1
    assert with_labels["source"]["sha256"] is not None

    # The OVI pass deliberately omits labels and may omit the expensive source
    # hash.  Neither omission is permission to erase the shared metadata.
    without_optional_inputs = prepare_scene(sens, scene)
    assert without_optional_inputs == with_labels
    assert prepare_scene(sens, scene, verify_only=True) == with_labels
    assert prepare_scene(
        sens, scene, verify_only=True, label_zip=archive
    ) == with_labels


def test_label_zip_rejects_traversal_before_extracting(tmp_path):
    archive = tmp_path / "unsafe.zip"
    scene = tmp_path / "scene0011_00"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("label-filt/0.png", b"valid")
        output.writestr("../label-filt/escape.png", b"bad")
    with pytest.raises(RuntimeError, match="unsafe ZIP"):
        prepare_label_zip(archive, scene, verify_only=False)
    assert not scene.exists()
    assert not (tmp_path / "escape.png").exists()


def test_label_zip_rejects_duplicate_normalized_target(tmp_path):
    archive = tmp_path / "duplicate.zip"
    scene = tmp_path / "scene0011_00"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("label-filt/0.png", b"first")
        output.writestr("nested/label-filt/0.png", b"second")
    with pytest.raises(RuntimeError, match="duplicate normalized"):
        prepare_label_zip(archive, scene, verify_only=False)
    assert not scene.exists()


def test_label_map_symlink_and_protocol_validation(tmp_path):
    data = tmp_path / "data"
    processed = data / "processed"
    data.mkdir()
    source = data / "scannetv2-labels.combined.tsv"
    source.write_text("id\tnyu40id\n")
    target = ensure_label_map(data, processed, verify_only=False)
    assert target.is_symlink()
    assert target.resolve() == source.resolve()
    assert ensure_label_map(data, processed, verify_only=True) == target
    assert resolve_scenes("rayfronts12", ["scene0011_00"]) == ("scene0011_00",)
    with pytest.raises(ValueError, match="outside rayfronts12"):
        resolve_scenes("rayfronts12", ["scene0084_00"])
