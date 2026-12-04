#!/usr/bin/env python3
"""Export an OVI/GMMap NYU40 surface into RayFronts' ScanNet label space."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from plyfile import PlyData


DEFAULT_IGNORED = (
    "otherprop", "otherstructure", "otherfurniture",
    "wall", "floor", "ceiling", "door", "window", "background",
)
WITH_STRUCTURE_IGNORED = (
    "otherprop", "otherstructure", "otherfurniture",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rayfronts_nyu_mapping(table_path: Path, ignored=DEFAULT_IGNORED):
    table = pd.read_csv(table_path, sep="\t")
    id_to_name = {
        int(row.nyu40id): str(row.nyu40class)
        for row in table.itertuples()
        if int(row.nyu40id) >= 0
    }
    id_to_name[0] = ""
    kept_ids = sorted(
        category_id
        for category_id, name in id_to_name.items()
        if category_id == 0 or name not in set(ignored)
    )
    raw_to_index = np.zeros(max(id_to_name) + 1, dtype=np.int64)
    raw_to_index[np.asarray(kept_ids, np.int64)] = np.arange(len(kept_ids))
    return id_to_name, kept_ids, raw_to_index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--semantic-mesh", type=Path, required=True)
    parser.add_argument(
        "--label-table", type=Path,
        default=Path("/data/ScanNet/scannetv2-labels.combined.tsv"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument(
        "--include-structure",
        action="store_true",
        help=(
            "Evaluate wall/floor/ceiling/door/window as in RayFronts' "
            "with-background condition; only the three ScanNet other* "
            "classes remain ignored."
        ),
    )
    args = parser.parse_args()
    ply = PlyData.read(str(args.semantic_mesh))
    vertex = ply["vertex"]
    xyz = np.column_stack((vertex["x"], vertex["y"], vertex["z"])).astype(
        np.float32, copy=False
    )
    raw_labels = np.asarray(vertex["label"], np.int64)
    ignored = WITH_STRUCTURE_IGNORED if args.include_structure else DEFAULT_IGNORED
    id_to_name, kept_ids, raw_to_index = rayfronts_nyu_mapping(
        args.label_table, ignored=ignored
    )
    if np.any(raw_labels < 0) or np.any(raw_labels >= len(raw_to_index)):
        raise ValueError("OVI semantic surface contains labels outside NYU40")
    labels = raw_to_index[raw_labels]
    args.output.mkdir(parents=True, exist_ok=True)
    prediction = args.output / "prediction_surface.npz"
    np.savez_compressed(
        prediction,
        prediction_surface_xyz=xyz,
        prediction_surface_labels=labels,
        source_nyu40_labels=raw_labels,
    )
    manifest = {
        "schema_version": 1,
        "condition": "OVI frontend prediction adapted to RayFronts ScanNet evaluator",
        "scene": args.scene,
        "classes_to_ignore": list(ignored),
        "includes_structure_classes": bool(args.include_structure),
        "class_count": len(kept_ids),
        "rayfronts_index_to_nyu40_id": kept_ids,
        "rayfronts_index_to_name": [id_to_name[index] for index in kept_ids],
        "points": len(xyz),
        "unlabeled_points": int(np.count_nonzero(labels == 0)),
        "artifacts": {
            "source": {
                "path": str(args.semantic_mesh.resolve()),
                "bytes": args.semantic_mesh.stat().st_size,
                "sha256": sha256(args.semantic_mesh),
            },
            "prediction": {
                "path": str(prediction),
                "bytes": prediction.stat().st_size,
                "sha256": sha256(prediction),
            },
        },
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
