"""Strict offline adapter for native FindAnything object-map artifacts.

FindAnything stores object identity on Supereight mesh vertices and stores one
768-dimensional vision-language descriptor per object in ``objectMap*.csv``.
This module preserves that representation: query points receive only a compact
object-bank index and the native ``(submap_id, object_id)`` pair.  It never
constructs instances from semantic connected components and never duplicates
object descriptors per query point.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree


_OBJECT_MAP_PATTERN = re.compile(r"^objectMap([0-9]+)\.csv$")
_FEATURE_DIMENSION = 768
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validated_sha256(value: str, name: str) -> str:
    value = str(value).lower()
    if not _SHA256_PATTERN.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _readonly_array(value, dtype, *, shape=None) -> np.ndarray:
    """Return a canonical owned C-order array that callers cannot mutate."""

    array = np.array(value, dtype=dtype, order="C", copy=True)
    if shape is not None:
        array = array.reshape(shape)
    array.setflags(write=False)
    return array


def _unsigned_ids(value, dtype, name: str) -> np.ndarray:
    """Validate integer identities before conversion, avoiding unsigned wrap."""

    raw = np.asarray(value)
    if raw.size == 0:
        return _readonly_array([], dtype, shape=(-1,))
    if raw.dtype.kind not in "iu":
        raise TypeError(f"{name} must have an integer dtype")
    if raw.dtype.kind == "i" and np.any(raw < 0):
        raise ValueError(f"{name} must be non-negative")
    if np.any(raw > np.iinfo(dtype).max):
        raise OverflowError(f"{name} exceeds {np.dtype(dtype).name}")
    return _readonly_array(raw, dtype, shape=(-1,))


def validate_coordinate_contract(
    query_from_mesh: np.ndarray,
    mesh_coordinate_frame: str,
    query_coordinate_frame: str,
) -> np.ndarray:
    """Validate the caller-declared transform without inferring frame names."""

    if not str(mesh_coordinate_frame).strip():
        raise ValueError("mesh_coordinate_frame must be explicitly declared")
    if not str(query_coordinate_frame).strip():
        raise ValueError("query_coordinate_frame must be explicitly declared")
    if query_from_mesh is None:
        raise ValueError("query_from_mesh must be explicitly supplied")
    transform = np.asarray(query_from_mesh, np.float64)
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise ValueError("query_from_mesh must be a finite 4x4 matrix")
    if not np.array_equal(transform[3], np.asarray([0.0, 0.0, 0.0, 1.0])):
        raise ValueError("query_from_mesh must be a homogeneous transform")
    rotation = transform[:3, :3]
    if not np.allclose(
        rotation.T @ rotation, np.eye(3), rtol=0.0, atol=1e-6
    ) or not np.isclose(np.linalg.det(rotation), 1.0, rtol=0.0, atol=1e-6):
        raise ValueError("query_from_mesh must be a proper rigid SE(3) transform")
    return _readonly_array(transform, np.float64, shape=(4, 4))


@dataclass(frozen=True)
class FindAnythingObjectBank:
    """One feature row per native submap/object identity."""

    submap_ids: np.ndarray
    object_ids: np.ndarray
    features: np.ndarray

    def __post_init__(self) -> None:
        submap_ids = _unsigned_ids(self.submap_ids, np.uint64, "submap_ids")
        object_ids = _unsigned_ids(self.object_ids, np.uint64, "object_ids")
        features = _readonly_array(self.features, np.float32)
        if features.shape != (len(submap_ids), _FEATURE_DIMENSION):
            raise ValueError("FindAnything object features must have shape N x 768")
        if len(object_ids) != len(submap_ids):
            raise ValueError("object bank arrays differ in length")
        if np.any(object_ids == 0):
            raise ValueError("native object ID zero is reserved for unobserved space")
        if not np.all(np.isfinite(features)):
            raise ValueError("FindAnything object features must be finite")
        identities = list(zip(submap_ids.tolist(), object_ids.tolist()))
        if identities != sorted(identities) or len(identities) != len(set(identities)):
            raise ValueError("object bank identities must be unique and sorted")
        object.__setattr__(self, "submap_ids", submap_ids)
        object.__setattr__(self, "object_ids", object_ids)
        object.__setattr__(self, "features", features)


@dataclass(frozen=True)
class FindAnythingNativeSurface:
    """Native-ID mesh vertices expressed in the declared query frame."""

    xyz: np.ndarray
    bank_indices: np.ndarray
    bank: FindAnythingObjectBank
    source_paths: Tuple[Path, ...]
    orphan_object_identities: Tuple[Tuple[int, int], ...] = ()
    invalid_feature_identities: Tuple[Tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        xyz = _readonly_array(self.xyz, np.float64, shape=(-1, 3))
        bank_indices = _unsigned_ids(
            self.bank_indices, np.uint32, "surface bank_indices"
        )
        if len(xyz) != len(bank_indices):
            raise ValueError("surface points and bank indices differ in length")
        if not np.all(np.isfinite(xyz)):
            raise ValueError("FindAnything mesh vertices must be finite")
        if len(bank_indices) and np.any(bank_indices > len(self.bank.submap_ids)):
            raise ValueError("surface contains an invalid object-bank index")
        object.__setattr__(self, "xyz", xyz)
        object.__setattr__(self, "bank_indices", bank_indices)
        object.__setattr__(
            self, "source_paths", tuple(Path(path) for path in self.source_paths)
        )


@dataclass(frozen=True)
class FindAnythingTextQueries:
    category_ids: np.ndarray
    features: np.ndarray
    artifact_path: Path
    artifact_sha256: str
    feature_model_sha256: str

    def __post_init__(self) -> None:
        category_ids = _unsigned_ids(self.category_ids, np.uint32, "category_ids")
        features = _readonly_array(self.features, np.float32)
        if features.shape != (len(category_ids), _FEATURE_DIMENSION):
            raise ValueError("text query features must have shape N x 768")
        if len(category_ids) == 0 or np.any(category_ids == 0):
            raise ValueError("text query category IDs must be non-empty and positive")
        if not np.all(np.isfinite(features)):
            raise ValueError("text query features must be finite")
        if np.any(np.linalg.norm(features, axis=1) <= 0.0):
            raise ValueError("text query features must have non-zero norm")
        if category_ids.tolist() != sorted(category_ids.tolist()) or len(
            np.unique(category_ids)
        ) != len(category_ids):
            raise ValueError("text query category IDs must be unique and sorted")
        object.__setattr__(self, "category_ids", category_ids)
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "artifact_path", Path(self.artifact_path).resolve())
        object.__setattr__(
            self,
            "artifact_sha256",
            _validated_sha256(self.artifact_sha256, "artifact_sha256"),
        )
        object.__setattr__(
            self,
            "feature_model_sha256",
            _validated_sha256(self.feature_model_sha256, "feature_model_sha256"),
        )


@dataclass(frozen=True)
class FindAnythingAssignments:
    bank_indices: np.ndarray
    submap_ids: np.ndarray
    object_ids: np.ndarray
    distances_m: np.ndarray

    def __post_init__(self) -> None:
        bank_indices = _unsigned_ids(self.bank_indices, np.uint32, "bank_indices")
        submap_ids = _unsigned_ids(self.submap_ids, np.uint64, "submap_ids")
        object_ids = _unsigned_ids(self.object_ids, np.uint64, "object_ids")
        distances = _readonly_array(self.distances_m, np.float64, shape=(-1,))
        lengths = {len(bank_indices), len(submap_ids), len(object_ids), len(distances)}
        if len(lengths) != 1:
            raise ValueError("assignment arrays differ in length")
        if np.any(np.isnan(distances)) or np.any(distances < 0.0):
            raise ValueError("assignment distances must be non-negative or infinity")
        object.__setattr__(self, "bank_indices", bank_indices)
        object.__setattr__(self, "submap_ids", submap_ids)
        object.__setattr__(self, "object_ids", object_ids)
        object.__setattr__(self, "distances_m", distances)


def _parse_object_id(value: str, path: Path) -> int:
    try:
        numeric = Decimal(str(value).strip())
        object_id = int(numeric)
    except (InvalidOperation, TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"invalid ObjectId in {path}: {value!r}") from error
    if not numeric.is_finite() or numeric != object_id or object_id <= 0:
        raise ValueError(f"invalid ObjectId in {path}: {value!r}")
    return object_id


def _read_object_map(path: Path, invalid_feature_ids=None) -> Dict[int, np.ndarray]:
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"missing CSV header in {path}")
        normalized = {name.strip(): name for name in reader.fieldnames}
        required = ["ObjectId"] + [f"f{index}" for index in range(_FEATURE_DIMENSION)]
        missing = [name for name in required if name not in normalized]
        if missing:
            raise ValueError(f"missing required columns in {path}: {missing[:4]}")
        objects: Dict[int, np.ndarray] = {}
        for row in reader:
            object_id = _parse_object_id(row[normalized["ObjectId"]], path)
            if object_id in objects:
                raise ValueError(f"duplicate ObjectId {object_id} in {path}")
            try:
                feature = np.asarray(
                    [
                        float(row[normalized[f"f{index}"]])
                        for index in range(_FEATURE_DIMENSION)
                    ],
                    np.float32,
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"invalid feature for ObjectId {object_id} in {path}"
                ) from error
            if not np.all(np.isfinite(feature)):
                if invalid_feature_ids is None:
                    raise ValueError(
                        f"non-finite feature for ObjectId {object_id} in {path}"
                    )
                invalid_feature_ids.append(object_id)
                feature = np.zeros(_FEATURE_DIMENSION, np.float32)
            objects[object_id] = feature
    return objects


def _fast_native_ascii_vertices(path):
    """Read only scalar native ASCII vertices, not unused polygon lists.

    Restrict the fast path to the native int-ID/float-XYZ schema. Other PLY
    layouts retain the existing strict plyfile reader.
    """
    with Path(path).open('rb') as stream:
        if stream.readline().strip() != b'ply' or stream.readline().strip() != b'format ascii 1.0':
            return None
        properties = []
        count = None
        element = None
        for _ in range(100):
            line = stream.readline().decode('ascii').strip().split()
            if not line:
                return None
            if line[0] == 'end_header':
                break
            if line[0] == 'element':
                element = line[1]
                if count is None:
                    if element != 'vertex':
                        return None
                    count = int(line[2])
            elif line[0] == 'property' and element == 'vertex':
                if len(line) != 3:
                    return None
                properties.append((line[2], line[1]))
        else:
            return None
        names = [p[0] for p in properties]
        types = dict(properties)
        if any(types.get(k) != 'float' for k in ('x', 'y', 'z')) or types.get('id') not in ('int', 'uint', 'ushort', 'uchar'):
            return None
        if count == 0:
            return np.empty((0,3),np.float64), np.empty(0,np.uint64)
        dtype = [('x','<f4'), ('y','<f4'), ('z','<f4'), ('id','<i8')]
        rows = np.loadtxt(stream, dtype=dtype, usecols=[names.index(k) for k in ('x','y','z','id')], max_rows=count, ndmin=1)
        if len(rows) != count:
            raise ValueError('truncated native vertex array')
        xyz = np.column_stack((rows['x'], rows['y'], rows['z'])).astype(np.float64)
        ids = _unsigned_ids(rows['id'], np.uint64, f'mesh {path} object IDs')
        if not np.isfinite(xyz).all():
            raise ValueError(f'mesh {path} contains non-finite vertices')
        return xyz, ids


def _read_mesh_vertices(path: Path, fast_ascii=False) -> Tuple[np.ndarray, np.ndarray]:
    if fast_ascii:
        native = _fast_native_ascii_vertices(path)
        if native is not None:
            return native
    try:
        vertex = PlyData.read(str(path))["vertex"].data
    except (KeyError, ValueError) as error:
        raise ValueError(f"invalid FindAnything mesh {path}") from error
    names = set(vertex.dtype.names or ())
    missing = {"x", "y", "z", "id"} - names
    if missing:
        raise ValueError(f"mesh {path} lacks vertex properties {sorted(missing)}")
    xyz = np.column_stack((vertex["x"], vertex["y"], vertex["z"])).astype(
        np.float64, copy=False
    )
    if not np.all(np.isfinite(xyz)):
        raise ValueError(f"mesh {path} contains non-finite vertices")
    try:
        object_ids = _unsigned_ids(vertex["id"], np.uint64, f"mesh {path} object IDs")
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"mesh {path} contains invalid object IDs: {error}") from error
    return xyz, object_ids


def load_findanything_native_surface(
    results_directory: Path,
    *,
    query_from_mesh: np.ndarray,
    mesh_coordinate_frame: str,
    query_coordinate_frame: str,
    allow_orphan_objects: bool = False,
    invalid_feature_policy: str = 'error',
    fast_ascii: bool = False,
) -> FindAnythingNativeSurface:
    """Load official CSV+PLY artifacts under an explicit coordinate contract."""

    if invalid_feature_policy not in ('error', 'unknown'):
        raise ValueError('invalid feature policy must be error or unknown')
    transform = validate_coordinate_contract(
        query_from_mesh, mesh_coordinate_frame, query_coordinate_frame
    )
    root = Path(results_directory)
    if not root.is_dir():
        raise FileNotFoundError(root)
    object_maps = []
    for path in root.iterdir():
        match = _OBJECT_MAP_PATTERN.fullmatch(path.name)
        if match and path.is_file():
            object_maps.append((int(match.group(1)), path))
    object_maps.sort(key=lambda item: (item[0], item[1].name))
    if not object_maps:
        raise FileNotFoundError(f"no objectMap*.csv files in {root}")
    if len({item[0] for item in object_maps}) != len(object_maps):
        raise ValueError("multiple object maps resolve to the same submap ID")

    records = []
    mesh_by_submap = {}
    source_paths = []
    invalid_identities = []
    for submap_id, csv_path in object_maps:
        mesh_path = root / f"mesh_kf{submap_id:06d}.ply"
        if not mesh_path.is_file():
            raise FileNotFoundError(mesh_path)
        source_paths.extend((csv_path, mesh_path))
        invalid_ids = [] if invalid_feature_policy == 'unknown' else None
        objects = _read_object_map(csv_path, invalid_ids)
        invalid_identities.extend((submap_id, iid) for iid in (invalid_ids or []))
        for object_id, feature in sorted(objects.items()):
            records.append((submap_id, object_id, feature))
        mesh_by_submap[submap_id] = (mesh_path, objects)

    bank = FindAnythingObjectBank(
        [item[0] for item in records],
        [item[1] for item in records],
        np.asarray([item[2] for item in records], np.float32).reshape(
            -1, _FEATURE_DIMENSION
        ),
    )
    bank_lookup = {
        (int(submap_id), int(object_id)): index + 1
        for index, (submap_id, object_id) in enumerate(
            zip(bank.submap_ids, bank.object_ids)
        )
    }
    points = []
    point_bank_indices = []
    observed = set()
    for submap_id in sorted(mesh_by_submap):
        mesh_path, objects = mesh_by_submap[submap_id]
        xyz, object_ids = _read_mesh_vertices(mesh_path, fast_ascii=fast_ascii)
        if len(xyz):
            homogeneous = np.ones((len(xyz), 4), np.float64)
            homogeneous[:, :3] = xyz
            xyz = (transform @ homogeneous.T).T[:, :3]
        indices = np.empty(len(object_ids), np.uint32)
        for index, object_id in enumerate(object_ids.tolist()):
            if int(object_id) == 0:
                indices[index] = 0
                continue
            identity = (submap_id, int(object_id))
            if int(object_id) not in objects:
                raise ValueError(
                    f"mesh {mesh_path} references ObjectId {object_id} absent from CSV"
                )
            indices[index] = bank_lookup[identity]
            observed.add(identity)
        points.append(xyz)
        point_bank_indices.append(indices)
    missing_geometry = set(bank_lookup) - observed
    if missing_geometry and not allow_orphan_objects:
        raise ValueError(
            f"CSV objects have no mesh vertices: {sorted(missing_geometry)[:4]}"
        )
    return FindAnythingNativeSurface(
        np.concatenate(points, axis=0) if points else np.empty((0, 3), np.float64),
        (
            np.concatenate(point_bank_indices)
            if point_bank_indices
            else np.empty(0, np.uint32)
        ),
        bank,
        tuple(source_paths),
        tuple(sorted(missing_geometry)),
        tuple(sorted(invalid_identities)),
    )


def assign_findanything_native_surface(
    surface: FindAnythingNativeSurface,
    query_xyz: np.ndarray,
    *,
    max_distance_m: float = 0.5,
) -> FindAnythingAssignments:
    """Assign native identities with deterministic distance/identity tie-breaking."""

    query = np.asarray(query_xyz, np.float64).reshape(-1, 3)
    if not np.all(np.isfinite(query)):
        raise ValueError("query points must be finite")
    if not np.isfinite(max_distance_m) or max_distance_m <= 0.0:
        raise ValueError("max_distance_m must be finite and positive")
    bank_indices = np.zeros(len(query), np.uint32)
    submap_ids = np.zeros(len(query), np.uint64)
    object_ids = np.zeros(len(query), np.uint64)
    distances = np.full(len(query), np.inf, np.float64)
    if not len(query) or not len(surface.xyz):
        return FindAnythingAssignments(bank_indices, submap_ids, object_ids, distances)

    tree = cKDTree(surface.xyz)

    def surface_identity(index: int) -> Tuple[int, int]:
        bank_index = int(surface.bank_indices[index])
        if bank_index == 0:
            return (0, 0)
        return (
            int(surface.bank.submap_ids[bank_index - 1]),
            int(surface.bank.object_ids[bank_index - 1]),
        )

    neighbor_count = min(2, len(surface.xyz))
    result_distance, result_index = tree.query(query, k=neighbor_count, workers=1)
    if neighbor_count == 1:
        result_distance = np.asarray(result_distance)[:, None]
        result_index = np.asarray(result_index)[:, None]
    for query_index in range(len(query)):
        minimum_distance = float(result_distance[query_index, 0])
        if minimum_distance > max_distance_m:
            continue
        nearest_index = int(result_index[query_index, 0])
        if (
            neighbor_count == 2
            and float(result_distance[query_index, 1]) == minimum_distance
        ):
            radius = np.nextafter(minimum_distance, np.inf)
            tied = tree.query_ball_point(query[query_index], radius)
            nearest_index = min(
                tied,
                key=lambda index: (
                    float(np.sum((surface.xyz[index] - query[query_index]) ** 2)),
                    *surface_identity(index),
                    int(index),
                ),
            )
            minimum_distance = float(
                np.linalg.norm(surface.xyz[nearest_index] - query[query_index])
            )
        bank_index = int(surface.bank_indices[nearest_index])
        distances[query_index] = minimum_distance
        if bank_index == 0:
            continue
        bank_indices[query_index] = bank_index
        submap_ids[query_index] = surface.bank.submap_ids[bank_index - 1]
        object_ids[query_index] = surface.bank.object_ids[bank_index - 1]
    return FindAnythingAssignments(bank_indices, submap_ids, object_ids, distances)


def load_findanything_text_queries(
    path: Path, *, feature_model_sha256: str
) -> FindAnythingTextQueries:
    """Load a non-pickle NPZ query bank and enforce encoder identity."""

    expected_model = _validated_sha256(feature_model_sha256, "feature_model_sha256")
    with np.load(Path(path), allow_pickle=False) as archive:
        required = {"category_ids", "features", "feature_model_sha256"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"text query artifact lacks {sorted(missing)}")
        category_ids = _unsigned_ids(
            archive["category_ids"], np.uint32, "text query category_ids"
        )
        features = np.asarray(archive["features"], np.float32)
        declared_model = str(np.asarray(archive["feature_model_sha256"]).item())
    declared_model = _validated_sha256(
        declared_model, "text query feature_model_sha256"
    )
    if declared_model != expected_model:
        raise ValueError("text queries and object features use different models")
    if features.shape != (len(category_ids), _FEATURE_DIMENSION):
        raise ValueError("text query features must have shape N x 768")
    if len(category_ids) == 0 or np.any(category_ids == 0):
        raise ValueError("text query category IDs must be non-empty and positive")
    if len(np.unique(category_ids)) != len(category_ids):
        raise ValueError("text query category IDs must be unique")
    if not np.all(np.isfinite(features)):
        raise ValueError("text query features must be finite")
    norms = np.linalg.norm(features, axis=1)
    if np.any(norms <= 0.0):
        raise ValueError("text query features must have non-zero norm")
    order = np.argsort(category_ids, kind="mergesort")
    return FindAnythingTextQueries(
        category_ids[order].astype(np.uint32),
        features[order],
        Path(path).resolve(),
        sha256_file(path),
        declared_model,
    )


def categorize_findanything_objects(
    bank: FindAnythingObjectBank, queries: FindAnythingTextQueries, *, invalid_feature_policy: str = 'error'
) -> Tuple[np.ndarray, np.ndarray]:
    """Cosine-decode each object once; ties resolve to the lower category ID."""

    if invalid_feature_policy not in ('error', 'unknown'):
        raise ValueError('invalid feature policy must be error or unknown')
    if bank.features.shape[1] != queries.features.shape[1]:
        raise ValueError("object and text feature dimensions differ")
    if not len(bank.features):
        return np.empty(0, np.uint32), np.empty(0, np.float32)
    object_norms = np.linalg.norm(bank.features, axis=1)
    if invalid_feature_policy == 'unknown' and np.any(object_norms <= 0):
        valid = object_norms > 0
        category = np.zeros(len(object_norms), np.uint32)
        confidence = np.zeros(len(object_norms), np.float32)
        valid_bank = FindAnythingObjectBank(bank.submap_ids[valid], bank.object_ids[valid], bank.features[valid])
        category[valid], confidence[valid] = categorize_findanything_objects(valid_bank, queries)
        return category, confidence
    if np.any(object_norms <= 0.0):
        raise ValueError("object features must have non-zero norm for categorization")
    text_norms = np.linalg.norm(queries.features, axis=1)
    similarity = (bank.features / object_norms[:, None]) @ (
        queries.features / text_norms[:, None]
    ).T
    winner = np.argmax(similarity, axis=1)
    return (
        queries.category_ids[winner].astype(np.uint32),
        similarity[np.arange(len(winner)), winner].astype(np.float32),
    )


def save_findanything_native_export(
    output_path: Path,
    *,
    query_xyz: np.ndarray,
    surface: FindAnythingNativeSurface,
    assignments: FindAnythingAssignments,
    feature_model_sha256: str,
    mesh_coordinate_frame: str,
    query_coordinate_frame: str,
    query_from_mesh: np.ndarray,
    max_distance_m: float,
    query_source_path: Optional[Path] = None,
    text_queries: Optional[FindAnythingTextQueries] = None,
    unresolved_prerequisites: Sequence[str] = (),
) -> Path:
    """Write compact NPZ plus an auditable, non-circular JSON manifest."""

    model_hash = _validated_sha256(feature_model_sha256, "feature_model_sha256")
    transform = validate_coordinate_contract(
        query_from_mesh, mesh_coordinate_frame, query_coordinate_frame
    )
    query = np.asarray(query_xyz, np.float64).reshape(-1, 3)
    if len(assignments.bank_indices) != len(query):
        raise ValueError("assignments do not align with query points")
    if text_queries is None:
        bank_category_ids = np.zeros(len(surface.bank.submap_ids), np.uint32)
        bank_category_scores = np.zeros(len(surface.bank.submap_ids), np.float32)
        text_query_hash = None
    else:
        if text_queries.feature_model_sha256 != model_hash:
            raise ValueError("text queries and object features use different models")
        bank_category_ids, bank_category_scores = categorize_findanything_objects(
            surface.bank, text_queries
        )
        text_query_hash = text_queries.artifact_sha256
    point_category_ids = np.zeros(len(query), np.uint32)
    point_category_scores = np.zeros(len(query), np.float32)
    observed = assignments.bank_indices > 0
    if np.any(observed):
        bank_rows = assignments.bank_indices[observed].astype(np.int64) - 1
        point_category_ids[observed] = bank_category_ids[bank_rows]
        point_category_scores[observed] = bank_category_scores[bank_rows]

    output = Path(output_path)
    if output.suffix != ".npz":
        raise ValueError("output_path must end in .npz")
    if not np.isfinite(max_distance_m) or max_distance_m <= 0.0:
        raise ValueError("max_distance_m must be finite and positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        schema_version=np.asarray(1, np.uint16),
        query_xyz=query.astype(np.float32),
        point_bank_indices=assignments.bank_indices,
        point_submap_ids=assignments.submap_ids,
        point_object_ids=assignments.object_ids,
        point_distances_m=assignments.distances_m.astype(np.float32),
        point_category_ids=point_category_ids,
        point_category_scores=point_category_scores,
        bank_submap_ids=surface.bank.submap_ids,
        bank_object_ids=surface.bank.object_ids,
        bank_features=surface.bank.features,
        bank_category_ids=bank_category_ids,
        bank_category_scores=bank_category_scores,
    )
    source_hashes = {
        str(path.resolve()): sha256_file(path) for path in surface.source_paths
    }
    manifest = {
        "schema_version": 1,
        "adapter": "findanything_native_csv_ply_to_query_surface",
        "status": "adapter_development_only_not_official_reproduction",
        "identity": "native (submap_id, object_id); never semantic connected components",
        "coordinate_contract": {
            "mesh_coordinate_frame": str(mesh_coordinate_frame),
            "query_coordinate_frame": str(query_coordinate_frame),
            "query_from_mesh": transform.tolist(),
            "inferred": False,
        },
        "association": {
            "method": "nearest native-ID mesh vertex",
            "max_distance_m": float(max_distance_m),
            "unobserved_identity": [0, 0],
            "tie_break": "distance, submap_id, object_id, source_vertex_index",
        },
        "feature_storage": "one 768D row per object bank entry; no per-point copy",
        "feature_model_sha256": model_hash,
        "text_query_artifact": (
            None if text_queries is None else str(text_queries.artifact_path)
        ),
        "text_query_artifact_sha256": text_query_hash,
        "query_source": (
            None
            if query_source_path is None
            else str(Path(query_source_path).resolve())
        ),
        "query_source_sha256": (
            None if query_source_path is None else sha256_file(query_source_path)
        ),
        "source_artifact_sha256": source_hashes,
        "counts": {
            "query_points": int(len(query)),
            "observed_query_points": int(np.count_nonzero(observed)),
            "surface_vertices": int(len(surface.xyz)),
            "object_bank_entries": int(len(surface.bank.submap_ids)),
        },
        "unresolved_official_runtime_prerequisites": list(unresolved_prerequisites),
        "output_npz": str(output.resolve()),
        "output_npz_sha256": sha256_file(output),
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest_path
