"""Immutable, content-bound track -> occupied-Gaussian query support.

This bridges object language memory to the native geometry without copying
embeddings into Gaussians or interpreting a final geometric cluster ID as a
track ID. It is a query snapshot, not the mutable tracker/graph checkpoint.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ObjectSupportIndex:
    schema_version = 1

    def __init__(self, rows: Iterable[tuple[int, int, float]], *, metadata=None):
        ordered = sorted((int(c), int(t), float(w)) for c, t, w in rows)
        if any(c <= 0 or t <= 0 or not np.isfinite(w) or not 0 < w <= 1
               for c, t, w in ordered):
            raise ValueError("query support requires positive IDs and finite responsibilities")
        if len({(c, t) for c, t, _ in ordered}) != len(ordered):
            raise ValueError("duplicate component-track support")
        self.component_ids = np.asarray([c for c, _, _ in ordered], np.uint64)
        self.track_ids = np.asarray([t for _, t, _ in ordered], np.int64)
        self.weights = np.asarray([w for _, _, w in ordered], np.float32)
        if len(ordered):
            _, first = np.unique(self.component_ids, return_index=True)
            if np.any(np.add.reduceat(self.weights.astype(np.float64), first) > 1.000001):
                raise ValueError("component responsibilities cannot exceed one")
        self.metadata = dict(metadata or {})

    @classmethod
    def from_graph(cls, graph, *, occupied_component_ids, stable_track_ids):
        return cls(graph.committed_support_rows(occupied_component_ids, stable_track_ids))

    def for_track(self, track_id: int, *, limit: int | None = None) -> dict:
        if limit is not None and limit < 0:
            raise ValueError("support limit must be non-negative")
        selected = np.flatnonzero(self.track_ids == int(track_id))
        order = np.lexsort((self.component_ids[selected], -self.weights[selected]))
        selected = selected[order]
        count = len(selected)
        if limit is not None:
            selected = selected[:limit]
        return {
            "track_id": int(track_id), "occupied_components_total": count,
            "support": [{"component_id": int(self.component_ids[i]),
                         "responsibility": float(self.weights[i])} for i in selected],
            "truncated": len(selected) < count,
        }

    def statistics(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "component_track_pairs": len(self.weights),
            "occupied_components": len(np.unique(self.component_ids)),
            "tracks_with_occupied_support": len(np.unique(self.track_ids)),
            "array_bytes": self.component_ids.nbytes + self.track_ids.nbytes + self.weights.nbytes,
            "language_feature_bytes": 0,
            "identity_namespace": "causal track, not final geometric instance",
            "scope": "immutable query snapshot; not full tracker/graph resume",
        }

    def save(self, path: Path, *, native_map: Path, language_bank: Path, frame_index: int) -> dict:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {"schema_version": self.schema_version, "frame_index": int(frame_index),
                    "native_map_sha256": file_sha256(native_map),
                    "language_bank_sha256": file_sha256(language_bank),
                    "statistics": self.statistics()}
        np.savez_compressed(path, component_ids=self.component_ids, track_ids=self.track_ids,
                            weights=self.weights, metadata=np.asarray(json.dumps(metadata, sort_keys=True)))
        self.metadata = metadata
        return {**self.statistics(), "serialized_bytes": path.stat().st_size,
                "path": str(path), "native_map_sha256": metadata["native_map_sha256"],
                "language_bank_sha256": metadata["language_bank_sha256"]}

    @classmethod
    def load(cls, path: Path, *, native_map: Path, language_bank: Path):
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"].item()))
            if metadata.get("schema_version") != cls.schema_version:
                raise ValueError("unsupported object support schema")
            components, tracks, weights = data["component_ids"], data["track_ids"], data["weights"]
            if components.ndim != 1 or tracks.shape != components.shape or weights.shape != components.shape:
                raise ValueError("malformed object support arrays")
            if components.dtype.kind not in "iu" or tracks.dtype.kind not in "iu":
                raise ValueError("object support IDs must be integral")
            snapshot = cls(zip(components, tracks, weights), metadata=metadata)
        for key, source in (("native_map_sha256", native_map), ("language_bank_sha256", language_bank)):
            if file_sha256(source) != metadata.get(key):
                raise ValueError(f"stale or mismatched object support: {key}")
        return snapshot
