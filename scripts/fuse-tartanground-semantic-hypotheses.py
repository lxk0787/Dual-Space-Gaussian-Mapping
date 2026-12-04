#!/usr/bin/env python3
"""Create a reversible top-2 cache from two frozen semantic predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gmmapro.outdoor import reversible_top2_hypotheses


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary-cache", type=Path, required=True)
    parser.add_argument("--alternative-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    args = parse_args()
    primary_manifest = json.loads(
        (args.primary_cache / "manifest.json").read_text(encoding="utf-8")
    )
    alternative_manifest = json.loads(
        (args.alternative_cache / "manifest.json").read_text(encoding="utf-8")
    )
    frames = primary_manifest["selected_frames"]
    if alternative_manifest["selected_frames"] != frames:
        raise ValueError("semantic cache frame selections differ")
    if alternative_manifest["class_names"] != primary_manifest["class_names"]:
        raise ValueError("semantic cache class vocabularies differ")
    args.output.mkdir(parents=True, exist_ok=True)
    disagreements = 0
    for frame_id in frames:
        with np.load(args.primary_cache / f"{frame_id:06d}.npz") as primary:
            labels = np.asarray(primary["labels"], np.uint16)
            confidence = np.asarray(primary["confidence"], np.float32)
        with np.load(
            args.alternative_cache / f"{frame_id:06d}.npz"
        ) as alternative:
            alternative_labels = np.asarray(alternative["labels"], np.uint16)
            alternative_confidence = np.asarray(
                alternative["confidence"], np.float32
            )
        topk_labels, topk_confidence = reversible_top2_hypotheses(
            labels,
            confidence,
            alternative_labels,
            alternative_confidence,
        )
        disagreements += int(np.count_nonzero(topk_labels[..., 1]))
        np.savez_compressed(
            args.output / f"{frame_id:06d}.npz",
            labels=labels,
            confidence=confidence,
            topk_labels=topk_labels,
            topk_confidence=topk_confidence,
        )
    manifest = {
        "schema_version": 1,
        "provider": "reversible low-dimensional top-2 semantic hypotheses",
        "selected_frames": frames,
        "scene": primary_manifest["scene"],
        "sequence": primary_manifest["sequence"],
        "class_names": primary_manifest["class_names"],
        "semantic_evidence_top_k": 2,
        "disagreement_pixels": disagreements,
        "primary": {
            "path": str(args.primary_cache),
            "manifest_sha256": sha256(args.primary_cache / "manifest.json"),
        },
        "alternative": {
            "path": str(args.alternative_cache),
            "manifest_sha256": sha256(args.alternative_cache / "manifest.json"),
        },
        "dense_features_persisted": False,
        "ground_truth_use": "none",
        "failures": [],
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
