#!/usr/bin/env python3
"""Audit crop/mask coordinate agreement without inference or ground truth."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gmmapro.outdoor.proposals import load_proposal_frame
from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/latest/ellipsoid_system_review/outdoor_upgrade"


def crop(rgb, mask, box):
    h, w = mask.shape
    x0, y0, x1, y1 = np.rint(box).astype(int)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, max(x0 + 1, x1)), min(h, max(y0 + 1, y1))
    patch = rgb[y0:y1, x0:x1].copy()
    local = mask[y0:y1, x0:x1]
    patch[~local] = int(255 * .45)
    return patch, int(np.count_nonzero(local))


def main():
    dataset = SemanticKittiDataset(SemanticKittiDatasetConfig(root=Path("/data/datasets/semantic_kitti"), sequence=8, start=0, end=100))
    records, examples = [], []
    for frame in dataset:
        if frame.frame_id % 2:  # exactly the frozen CLIP keyframe stride
            continue
        proposals = load_proposal_frame(Path(f"/runs/semantickitti-esam-fast/seq08/{frame.frame_id:06d}.npz"), image_shape=frame.depth_m.shape)
        areas = proposals.masks.reshape(len(proposals.masks), -1).sum(1)
        order = sorted(range(len(areas)), key=lambda index: (-float(proposals.scores[index]), int(areas[index]), int(index)))[:48]
        for index in order:
            mask = proposals.masks[index]
            ys, xs = np.nonzero(mask)
            if not len(xs):
                continue
            bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            old, old_hits = crop(frame.rgb, mask, proposals.boxes_xyxy[index])
            corrected, hits = crop(frame.rgb, mask, bbox)
            records.append({"frame_id": int(frame.frame_id), "entity_id": int(index + 1), "mask_pixels": int(len(xs)), "metadata_crop_foreground_pixels": old_hits, "mask_support_crop_foreground_pixels": hits, "metadata_box": proposals.boxes_xyxy[index].tolist(), "mask_support_box": bbox})
            if frame.frame_id == 0 and len(examples) < 6:
                examples.append((int(index + 1), old, corrected, old_hits, hits))
    result = {"schema": 1, "ground_truth_used": False, "frames": list(range(0, 100, 2)), "maximum_regions": 48, "region_count": len(records), "empty_metadata_crop_count": sum(row["metadata_crop_foreground_pixels"] == 0 for row in records), "truncated_metadata_crop_count": sum(row["metadata_crop_foreground_pixels"] < row["mask_pixels"] for row in records), "empty_mask_support_crop_count": sum(row["mask_support_crop_foreground_pixels"] == 0 for row in records), "rows": records}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "crop_coordinate_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    fig, axes = plt.subplots(2, len(examples), figsize=(18, 7))
    for column, (entity, old, corrected, old_hits, hits) in enumerate(examples):
        axes[0, column].imshow(old); axes[0, column].set_title(f"metadata box / entity {entity}\nforeground pixels: {old_hits}", fontsize=9)
        axes[1, column].imshow(corrected); axes[1, column].set_title(f"full mask bounds / entity {entity}\nforeground pixels: {hits}", fontsize=9)
        for axis in axes[:, column]:
            axis.axis("off")
    fig.suptitle("Exact RGB given to CLIP before resizing: empty crops are not a language-model failure\nSame eSAM masks / same image / no GT; frame 0 first six score/area-prioritized proposals")
    fig.tight_layout(); fig.savefig(OUT / "08_crop_coordinate_failure.png", dpi=160); plt.close(fig)
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}))


if __name__ == "__main__":
    main()
