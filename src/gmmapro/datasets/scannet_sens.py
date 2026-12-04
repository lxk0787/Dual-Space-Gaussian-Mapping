"""Streaming and resumable ScanNet SENS preparation.

The upstream ScanNet reader retains every compressed frame in memory.  This
module deliberately retains at most one selected frame's compressed payload.
It also emits the one directory layout shared by OVI-MAP and RayFronts.
"""

from __future__ import annotations

from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import struct
import tempfile
from typing import BinaryIO, Iterable, Optional, Sequence
import zipfile
import zlib

import numpy as np


OVI18_SCENES = (
    "scene0011_00", "scene0011_01",
    "scene0050_00", "scene0050_01", "scene0050_02",
    "scene0084_00", "scene0084_01", "scene0084_02",
    "scene0168_00", "scene0168_01", "scene0168_02",
    "scene0231_00", "scene0231_01", "scene0231_02",
    "scene0378_00", "scene0378_01", "scene0378_02",
    "scene0518_00",
)

RAYFRONTS12_SCENES = (
    "scene0011_00", "scene0011_01",
    "scene0050_00", "scene0050_01", "scene0050_02",
    "scene0231_00", "scene0231_01", "scene0231_02",
    "scene0378_00", "scene0378_01", "scene0378_02",
    "scene0518_00",
)

PROTOCOL_SCENES = {
    "ovi18": OVI18_SCENES,
    "rayfronts12": RAYFRONTS12_SCENES,
}

COLOR_COMPRESSION = {-1: "unknown", 0: "raw", 1: "png", 2: "jpeg"}
DEPTH_COMPRESSION = {
    -1: "unknown",
    0: "raw_ushort",
    1: "zlib_ushort",
    2: "occi_ushort",
}


class SensFormatError(RuntimeError):
    """Raised when a SENS file is unsupported, corrupt, or truncated."""


def _read_exact(stream: BinaryIO, length: int, context: str) -> bytes:
    data = stream.read(length)
    if len(data) != length:
        raise SensFormatError(
            f"truncated SENS while reading {context}: expected {length} bytes, "
            f"received {len(data)}"
        )
    return data


def _unpack(stream: BinaryIO, fmt: str, context: str):
    return struct.unpack("<" + fmt, _read_exact(stream, struct.calcsize("<" + fmt), context))


def _skip_exact(stream: BinaryIO, length: int, file_size: int, context: str) -> None:
    position = stream.tell()
    if length < 0 or position + length > file_size:
        raise SensFormatError(
            f"truncated SENS while skipping {context}: need {length} bytes at "
            f"offset {position}, file has {file_size}"
        )
    stream.seek(length, os.SEEK_CUR)


def _matrix(stream: BinaryIO, context: str) -> np.ndarray:
    return np.asarray(_unpack(stream, "16f", context), dtype=np.float32).reshape(4, 4)


@dataclass(frozen=True)
class SensHeader:
    sensor_name: str
    intrinsic_color: np.ndarray
    extrinsic_color: np.ndarray
    intrinsic_depth: np.ndarray
    extrinsic_depth: np.ndarray
    color_compression: str
    depth_compression: str
    color_width: int
    color_height: int
    depth_width: int
    depth_height: int
    depth_shift: float
    frame_count: int


def read_header(stream: BinaryIO) -> SensHeader:
    version, = _unpack(stream, "I", "version")
    if version != 4:
        raise SensFormatError(f"unsupported SENS version {version}; expected 4")
    name_length, = _unpack(stream, "Q", "sensor-name length")
    if name_length > 1024 * 1024:
        raise SensFormatError(f"implausible sensor-name length: {name_length}")
    raw_name = _read_exact(stream, name_length, "sensor name")
    try:
        sensor_name = raw_name.decode("utf-8")
    except UnicodeDecodeError as error:
        raise SensFormatError("sensor name is not valid UTF-8") from error
    intrinsic_color = _matrix(stream, "color intrinsic")
    extrinsic_color = _matrix(stream, "color extrinsic")
    intrinsic_depth = _matrix(stream, "depth intrinsic")
    extrinsic_depth = _matrix(stream, "depth extrinsic")
    color_code, = _unpack(stream, "i", "color compression")
    depth_code, = _unpack(stream, "i", "depth compression")
    if color_code not in COLOR_COMPRESSION:
        raise SensFormatError(f"unknown color compression code {color_code}")
    if depth_code not in DEPTH_COMPRESSION:
        raise SensFormatError(f"unknown depth compression code {depth_code}")
    color_width, color_height, depth_width, depth_height = _unpack(
        stream, "4I", "image dimensions"
    )
    if min(color_width, color_height, depth_width, depth_height) <= 0:
        raise SensFormatError("SENS image dimensions must be positive")
    depth_shift, = _unpack(stream, "f", "depth shift")
    frame_count, = _unpack(stream, "Q", "frame count")
    if frame_count == 0 or frame_count > 10_000_000:
        raise SensFormatError(f"implausible SENS frame count: {frame_count}")
    matrices = (intrinsic_color, extrinsic_color, intrinsic_depth, extrinsic_depth)
    if not all(np.isfinite(matrix).all() for matrix in matrices):
        raise SensFormatError("SENS camera calibration contains non-finite values")
    if not np.isfinite(depth_shift) or depth_shift <= 0.0:
        raise SensFormatError(f"invalid depth shift: {depth_shift}")
    return SensHeader(
        sensor_name=sensor_name,
        intrinsic_color=intrinsic_color,
        extrinsic_color=extrinsic_color,
        intrinsic_depth=intrinsic_depth,
        extrinsic_depth=extrinsic_depth,
        color_compression=COLOR_COMPRESSION[color_code],
        depth_compression=DEPTH_COMPRESSION[depth_code],
        color_width=int(color_width),
        color_height=int(color_height),
        depth_width=int(depth_width),
        depth_height=int(depth_height),
        depth_shift=float(depth_shift),
        frame_count=int(frame_count),
    )


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_text(path: Path, payload: str) -> None:
    _atomic_bytes(path, payload.encode("utf-8"))


def _atomic_json(path: Path, payload: dict) -> None:
    _atomic_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _matrix_text(matrix: np.ndarray) -> str:
    return "".join(" ".join(f"{float(value):.9g}" for value in row) + "\n" for row in matrix)


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
    )


def encode_uint16_png(depth: np.ndarray) -> bytes:
    """Encode a 2-D uint16 image as a deterministic grayscale PNG."""
    if depth.ndim != 2 or depth.dtype != np.uint16:
        raise ValueError("depth must be a 2-D uint16 array")
    height, width = depth.shape
    big_endian = depth.astype(">u2", copy=False)
    raw = b"".join(b"\x00" + row.tobytes() for row in big_endian)
    header = struct.pack(">IIBBBBB", width, height, 16, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(raw, level=6))
        + _png_chunk(b"IEND", b"")
    )


def _jpeg_dimensions(payload: bytes) -> Optional[tuple[int, int]]:
    if len(payload) < 4 or payload[:2] != b"\xff\xd8" or payload[-2:] != b"\xff\xd9":
        return None
    position = 2
    start_of_frame = {
        0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
        0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
    }
    while position + 1 < len(payload):
        if payload[position] != 0xFF:
            position += 1
            continue
        while position < len(payload) and payload[position] == 0xFF:
            position += 1
        if position >= len(payload):
            return None
        marker = payload[position]
        position += 1
        if marker in {0x01, 0xD8, 0xD9} or 0xD0 <= marker <= 0xD7:
            continue
        if position + 2 > len(payload):
            return None
        segment_length, = struct.unpack(">H", payload[position : position + 2])
        if segment_length < 2 or position + segment_length > len(payload):
            return None
        if marker in start_of_frame:
            if segment_length < 7:
                return None
            height, width = struct.unpack(">HH", payload[position + 3 : position + 7])
            return int(width), int(height)
        if marker == 0xDA:  # compressed scan begins; dimensions must precede it
            return None
        position += segment_length
    return None


def _valid_jpeg(path: Path, width: int, height: int, expected_bytes: int) -> bool:
    if (
        not path.is_file()
        or path.stat().st_size != expected_bytes
        or expected_bytes < 4
    ):
        return False
    return _jpeg_dimensions(path.read_bytes()) == (width, height)


def _png_dimensions(path: Path) -> Optional[tuple[int, int, int, int]]:
    if not path.is_file() or path.stat().st_size < 45:
        return None
    payload = path.read_bytes()
    if payload[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    position = 8
    dimensions = None
    saw_idat = False
    saw_iend = False
    while position + 12 <= len(payload):
        length, = struct.unpack(">I", payload[position : position + 4])
        end = position + 12 + length
        if end > len(payload):
            return None
        kind = payload[position + 4 : position + 8]
        chunk = payload[position + 8 : position + 8 + length]
        expected_crc, = struct.unpack(">I", payload[position + 8 + length : end])
        if (zlib.crc32(kind + chunk) & 0xFFFFFFFF) != expected_crc:
            return None
        if kind == b"IHDR":
            if dimensions is not None or length != 13:
                return None
            width, height, bit_depth, color_type = struct.unpack(">IIBB", chunk[:10])
            dimensions = int(width), int(height), int(bit_depth), int(color_type)
        elif kind == b"IDAT":
            saw_idat = True
        elif kind == b"IEND":
            if length != 0 or end != len(payload):
                return None
            saw_iend = True
            break
        position = end
    return dimensions if saw_idat and saw_iend else None


def _valid_depth_png(path: Path, width: int, height: int) -> bool:
    return _png_dimensions(path) == (width, height, 16, 0)


def _load_matrix_file(path: Path, *, require_finite: bool) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    try:
        values = np.loadtxt(path, dtype=np.float64)
    except (OSError, ValueError):
        return None
    if values.shape != (4, 4):
        return None
    if require_finite and not np.isfinite(values).all():
        return None
    return values


def _output_summary(scene_root: Path, selected: set[int]) -> dict:
    summary = {}
    for name, suffix in (("color", ".jpg"), ("depth", ".png"), ("pose", ".txt")):
        paths = [scene_root / name / f"{frame_id}{suffix}" for frame_id in sorted(selected)]
        summary[name] = {
            "count": len(paths),
            "bytes": sum(path.stat().st_size for path in paths),
        }
    intrinsics = list((scene_root / "intrinsic").glob("*.txt"))
    summary["intrinsic"] = {
        "count": len(intrinsics),
        "bytes": sum(path.stat().st_size for path in intrinsics),
    }
    return summary


def ensure_label_map(data_root: Path, output_root: Path, verify_only: bool) -> Path:
    source = (data_root / "scannetv2-labels.combined.tsv").resolve()
    if not source.is_file() or source.stat().st_size == 0:
        raise FileNotFoundError(f"missing ScanNet label map: {source}")
    target = output_root / source.name
    if target.exists() or target.is_symlink():
        if target.resolve() != source:
            raise RuntimeError(f"label-map target does not resolve to source: {target}")
        return target
    if verify_only:
        raise FileNotFoundError(f"missing processed-root label-map link: {target}")
    output_root.mkdir(parents=True, exist_ok=True)
    target.symlink_to(os.path.relpath(source, output_root))
    return target


def _safe_label_members(archive: zipfile.ZipFile) -> list[tuple[zipfile.ZipInfo, Path]]:
    members: list[tuple[zipfile.ZipInfo, Path]] = []
    targets: set[Path] = set()
    for info in archive.infolist():
        name = info.filename
        if "\\" in name:
            raise RuntimeError(f"unsafe ZIP member with backslash: {name!r}")
        parts = PurePosixPath(name).parts
        if not parts or PurePosixPath(name).is_absolute() or ".." in parts:
            raise RuntimeError(f"unsafe ZIP member path: {name!r}")
        mode = (info.external_attr >> 16) & 0o170000
        if mode == 0o120000:
            raise RuntimeError(f"ZIP symlink is not allowed: {name!r}")
        if info.is_dir() or "label-filt" not in parts:
            continue
        label_index = parts.index("label-filt")
        relative_parts = parts[label_index + 1 :]
        if not relative_parts:
            continue
        relative = Path(*relative_parts)
        if relative.suffix.lower() != ".png":
            continue
        if relative in targets:
            raise RuntimeError(f"duplicate normalized label ZIP path: {relative}")
        targets.add(relative)
        members.append((info, relative))
    if not members:
        raise RuntimeError("label ZIP contains no label-filt PNG files")
    members.sort(key=lambda pair: pair[1].as_posix())
    return members


def _file_crc32(path: Path) -> int:
    checksum = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum = zlib.crc32(block, checksum)
    return checksum & 0xFFFFFFFF


def prepare_label_zip(
    zip_path: Path,
    scene_root: Path,
    verify_only: bool,
) -> dict:
    if not zip_path.is_file():
        raise FileNotFoundError(f"missing ScanNet 2-D label archive: {zip_path}")
    with zipfile.ZipFile(zip_path) as archive:
        members = _safe_label_members(archive)  # validate all names before writing
        target_root = scene_root / f"{scene_root.name}_2d-label-filt" / "label-filt"
        expected = {relative for _, relative in members}
        for info, relative in members:
            target = target_root / relative
            valid = (
                target.is_file()
                and target.stat().st_size == info.file_size
                and _file_crc32(target) == info.CRC
            )
            if valid:
                continue
            if verify_only:
                raise RuntimeError(f"missing or invalid extracted label: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{target.name}.", dir=target.parent
            )
            temporary = Path(temporary_name)
            try:
                with archive.open(info) as source, os.fdopen(descriptor, "wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                    output.flush()
                    os.fsync(output.fileno())
                if temporary.stat().st_size != info.file_size:
                    raise RuntimeError(f"extracted label has wrong size: {target}")
                if _file_crc32(temporary) != info.CRC:
                    raise RuntimeError(f"extracted label has wrong CRC: {target}")
                os.replace(temporary, target)
            finally:
                if temporary.exists():
                    temporary.unlink()
        actual = {
            path.relative_to(target_root)
            for path in target_root.rglob("*.png")
            if path.is_file()
        }
        if actual != expected:
            raise RuntimeError(
                f"label extraction count/path mismatch: expected {len(expected)}, "
                f"found {len(actual)}"
            )
    return {
        "archive": str(zip_path.resolve()),
        "archive_bytes": zip_path.stat().st_size,
        "count": len(members),
        "bytes": sum(info.file_size for info, _ in members),
        "relative_root": str(target_root.relative_to(scene_root)),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _merge_optional_manifest_metadata(manifest: dict, existing: Optional[dict]) -> dict:
    """Retain independently verified optional metadata in the shared scene manifest.

    OVI's preparation pass does not require the 2-D label archive, whereas the
    RayFronts pass does.  Both protocols intentionally share the extracted
    RGB-D directory.  Treating an omitted optional input as ``null`` used to let
    either pass erase the other pass' metadata (or make verify-only fail).  The
    source hash has the same opt-in property and follows the same rule.
    """
    merged = dict(manifest)
    if not isinstance(existing, dict):
        return merged
    if merged.get("labels") is None and existing.get("labels") is not None:
        merged["labels"] = existing["labels"]
    source = dict(merged.get("source") or {})
    existing_source = existing.get("source")
    if (
        source.get("sha256") is None
        and isinstance(existing_source, dict)
        and existing_source.get("sha256") is not None
    ):
        source["sha256"] = existing_source["sha256"]
    merged["source"] = source
    return merged


def _assert_no_extra_frames(scene_root: Path, selected: set[int]) -> None:
    for folder, suffix in (("color", ".jpg"), ("depth", ".png"), ("pose", ".txt")):
        directory = scene_root / folder
        expected_names = {f"{frame_id}{suffix}" for frame_id in selected}
        actual_names = {path.name for path in directory.iterdir()} if directory.is_dir() else set()
        extra_names = actual_names - expected_names
        if extra_names:
            preview_names = sorted(extra_names)[:8]
            raise RuntimeError(
                f"{directory} contains files outside this selection: {preview_names}; "
                "use a separate output root for a different stride"
            )
    intrinsic_root = scene_root / "intrinsic"
    expected_intrinsics = {
        "intrinsic_color.txt",
        "extrinsic_color.txt",
        "intrinsic_depth.txt",
        "extrinsic_depth.txt",
    }
    actual_intrinsics = (
        {path.name for path in intrinsic_root.iterdir()}
        if intrinsic_root.is_dir()
        else set()
    )
    extra_intrinsics = actual_intrinsics - expected_intrinsics
    if extra_intrinsics:
        raise RuntimeError(
            f"{intrinsic_root} contains unexpected files: {sorted(extra_intrinsics)}"
        )


def prepare_scene(
    sens_path: Path,
    scene_root: Path,
    *,
    frame_stride: int = 1,
    verify_only: bool = False,
    source_sha256: bool = False,
    label_zip: Optional[Path] = None,
) -> dict:
    """Prepare or verify one ScanNet scene while preserving source frame IDs."""
    sens_path = sens_path.resolve()
    scene_root = scene_root.resolve()
    if frame_stride <= 0:
        raise ValueError("frame_stride must be positive")
    if not sens_path.is_file():
        raise FileNotFoundError(f"missing SENS input: {sens_path}")
    file_size = sens_path.stat().st_size
    if not verify_only:
        for folder in ("color", "depth", "pose", "intrinsic"):
            (scene_root / folder).mkdir(parents=True, exist_ok=True)

    with sens_path.open("rb") as stream:
        header = read_header(stream)
        if header.color_compression != "jpeg":
            raise SensFormatError(
                f"unsupported color compression {header.color_compression}; "
                "ScanNet protocol requires JPEG passthrough"
            )
        if header.depth_compression != "zlib_ushort":
            raise SensFormatError(
                f"unsupported depth compression {header.depth_compression}; "
                "ScanNet protocol requires zlib uint16"
            )
        selected_ids = tuple(range(0, header.frame_count, frame_stride))
        selected = set(selected_ids)
        _assert_no_extra_frames(scene_root, selected)

        matrices = {
            "intrinsic_color.txt": header.intrinsic_color,
            "extrinsic_color.txt": header.extrinsic_color,
            "intrinsic_depth.txt": header.intrinsic_depth,
            "extrinsic_depth.txt": header.extrinsic_depth,
        }
        for name, matrix in matrices.items():
            path = scene_root / "intrinsic" / name
            existing = _load_matrix_file(path, require_finite=True)
            if existing is not None:
                if np.allclose(
                    existing.astype(np.float32),
                    matrix,
                    rtol=0.0,
                    atol=0.0,
                    equal_nan=True,
                ):
                    continue
            if verify_only:
                raise RuntimeError(f"missing or invalid intrinsic matrix: {path}")
            _atomic_text(path, _matrix_text(matrix))

        for frame_id in range(header.frame_count):
            pose = _matrix(stream, f"frame {frame_id} pose")
            _unpack(stream, "Q", f"frame {frame_id} color timestamp")
            _unpack(stream, "Q", f"frame {frame_id} depth timestamp")
            color_bytes, = _unpack(stream, "Q", f"frame {frame_id} color byte count")
            depth_bytes, = _unpack(stream, "Q", f"frame {frame_id} depth byte count")
            if frame_id not in selected:
                _skip_exact(stream, color_bytes + depth_bytes, file_size, f"frame {frame_id} payload")
                continue

            color_path = scene_root / "color" / f"{frame_id}.jpg"
            if _valid_jpeg(
                color_path,
                header.color_width,
                header.color_height,
                color_bytes,
            ):
                _skip_exact(stream, color_bytes, file_size, f"frame {frame_id} JPEG")
            else:
                if verify_only:
                    raise RuntimeError(f"missing or invalid JPEG: {color_path}")
                color = _read_exact(stream, color_bytes, f"frame {frame_id} JPEG")
                dimensions = _jpeg_dimensions(color)
                if dimensions != (header.color_width, header.color_height):
                    raise SensFormatError(
                        f"frame {frame_id} JPEG dimensions {dimensions} do not match "
                        f"SENS header {(header.color_width, header.color_height)}"
                    )
                _atomic_bytes(color_path, color)

            depth_path = scene_root / "depth" / f"{frame_id}.png"
            if _valid_depth_png(depth_path, header.depth_width, header.depth_height):
                _skip_exact(stream, depth_bytes, file_size, f"frame {frame_id} depth")
            else:
                if verify_only:
                    raise RuntimeError(f"missing or invalid depth PNG: {depth_path}")
                compressed = _read_exact(stream, depth_bytes, f"frame {frame_id} depth")
                expected = header.depth_width * header.depth_height * 2
                try:
                    decompressor = zlib.decompressobj()
                    raw = decompressor.decompress(compressed, expected + 1)
                except zlib.error as error:
                    raise SensFormatError(f"frame {frame_id} depth zlib is invalid") from error
                if (
                    len(raw) != expected
                    or not decompressor.eof
                    or decompressor.unused_data
                    or decompressor.unconsumed_tail
                ):
                    raise SensFormatError(
                        f"frame {frame_id} depth has {len(raw)} decoded bytes; expected {expected}"
                    )
                depth = np.frombuffer(raw, dtype="<u2").reshape(
                    header.depth_height, header.depth_width
                )
                _atomic_bytes(depth_path, encode_uint16_png(depth))

            pose_path = scene_root / "pose" / f"{frame_id}.txt"
            existing_pose = _load_matrix_file(pose_path, require_finite=False)
            pose_valid = existing_pose is not None
            if existing_pose is not None:
                pose_valid = bool(
                    np.allclose(
                        existing_pose.astype(np.float32),
                        pose,
                        rtol=0.0,
                        atol=0.0,
                        equal_nan=True,
                    )
                )
            if not pose_valid:
                if verify_only:
                    raise RuntimeError(f"missing or invalid pose: {pose_path}")
                _atomic_text(pose_path, _matrix_text(pose))

        # ScanNet's C++ writer may append an IMU section which the official
        # Python SensReader simply ignores: uint64 count followed by 128 bytes
        # per IMU record. Validate and skip it so corruption is still detected.
        remaining = file_size - stream.tell()
        imu_frame_count = 0
        if remaining:
            if remaining < 8:
                raise SensFormatError(f"truncated SENS IMU trailer: {remaining} bytes")
            imu_frame_count, = _unpack(stream, "Q", "IMU frame count")
            expected_imu_bytes = 8 + imu_frame_count * 128
            if remaining != expected_imu_bytes:
                raise SensFormatError(
                    f"invalid SENS IMU trailer: {remaining} bytes for "
                    f"{imu_frame_count} records; expected {expected_imu_bytes}"
                )
            _skip_exact(
                stream,
                imu_frame_count * 128,
                file_size,
                f"{imu_frame_count} IMU records",
            )

    labels = None
    if label_zip is not None:
        labels = prepare_label_zip(label_zip.resolve(), scene_root, verify_only)

    membership = [
        protocol for protocol, scenes in PROTOCOL_SCENES.items() if scene_root.name in scenes
    ]
    manifest = {
        "schema_version": 1,
        "scene": scene_root.name,
        "source": {
            "sens": str(sens_path),
            "bytes": file_size,
            "sha256": _sha256(sens_path) if source_sha256 else None,
        },
        "protocol_membership": membership,
        "frame_stride": frame_stride,
        "source_frame_count": header.frame_count,
        "selected_frame_count": len(selected_ids),
        "selected_frame_ids": list(selected_ids),
        "sensor": {
            "name": header.sensor_name,
            "color_compression": header.color_compression,
            "depth_compression": header.depth_compression,
            "color_size": [header.color_width, header.color_height],
            "depth_size": [header.depth_width, header.depth_height],
            "depth_shift": header.depth_shift,
            "imu_frame_count": int(imu_frame_count),
        },
        "outputs": _output_summary(scene_root, selected),
        "labels": labels,
        "complete": True,
    }
    manifest_path = scene_root / "manifest.json"
    if verify_only:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"missing scene manifest: {manifest_path}")
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = _merge_optional_manifest_metadata(manifest, existing)
        if existing != manifest:
            raise RuntimeError(f"scene manifest mismatch: {manifest_path}")
    else:
        # Preparation for the two protocols may run concurrently.  Serialize
        # the final read/merge/write so an OVI-only pass cannot race with and
        # erase RayFronts label metadata (or vice versa).
        lock_path = scene_root / ".manifest.lock"
        with lock_path.open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            existing = None
            if manifest_path.is_file():
                existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest = _merge_optional_manifest_metadata(manifest, existing)
            _atomic_json(manifest_path, manifest)
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return manifest


def resolve_scenes(protocol: str, scenes: Optional[Sequence[str]]) -> tuple[str, ...]:
    if protocol not in PROTOCOL_SCENES:
        raise ValueError(f"unknown ScanNet protocol: {protocol}")
    if not scenes:
        return PROTOCOL_SCENES[protocol]
    cleaned = tuple(dict.fromkeys(scene.strip() for scene in scenes if scene.strip()))
    unknown = sorted(set(cleaned) - set(PROTOCOL_SCENES[protocol]))
    if unknown:
        raise ValueError(f"scenes outside {protocol}: {unknown}")
    return cleaned
