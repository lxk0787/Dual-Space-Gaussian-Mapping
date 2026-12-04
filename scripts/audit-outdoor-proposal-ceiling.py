#!/usr/bin/env python3
"""Evaluation-only proposal oracle on unchanged visible/static LiDAR queries."""
import argparse
import json
from pathlib import Path

import numpy as np

from gmmapro.evaluation.outdoor_queries import _pixels
from gmmapro.evaluation.semantic_kitti import OFFICIAL_CLASS_NAMES, remap_official
from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.proposals import load_proposal_frame
from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/datasets/semantic_kitti"))
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--proposal-cache", action="append", required=True,
                        help="name=/runs/path; repeat for paired cache comparisons")
    parser.add_argument("--sequence", type=int, default=8)
    parser.add_argument("--end", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources = dict(value.split("=", 1) for value in args.proposal_cache)
    dataset = SemanticKittiDataset(SemanticKittiDatasetConfig(args.dataset_root,
        sequence=args.sequence, end=args.end, max_depth_m=80.))
    rows, cache_counts = [], {name: [] for name in sources}
    for frame_id in dataset.selected_indices():
        with np.load(args.queries / f"{frame_id:06d}.npz") as q:
            labels = remap_official(q["gt_semantic_raw"])
            valid = q["observed_mask"] & q["static_mask"] & (q["ranges_m"] <= 80) & (labels > 0)
            instances = q["gt_instance"].copy()
        camera = dataset.scan_camera_points(dataset.read_scan(frame_id))
        pixels, inside = _pixels(camera, dataset.intrinsics, dataset.image_size)
        assert np.all(inside[valid])
        pixels, labels, instances = pixels[valid], labels[valid], instances[valid]
        proposals = {}
        for name, path in sources.items():
            proposal = load_proposal_frame(Path(path) / f"{frame_id:06d}.npz", dataset.image_size)
            masks = proposal.masks.reshape(len(proposal.masks), -1)[:, pixels] if len(proposal.masks) else np.zeros((0,len(pixels)),bool)
            proposals[name] = (masks, masks.sum(axis=1))
            cache_counts[name].append(len(masks))
        # Official thing learning IDs 1..8; GT is used only below, after mapping.
        thing = (labels >= 1) & (labels <= 8) & (instances > 0)
        for instance_id in np.unique(instances[thing]):
            support = thing & (instances == instance_id)
            class_id = int(np.bincount(labels[support]).argmax())
            row = dict(frame_id=int(frame_id), instance_id=int(instance_id),
                class_id=class_id, class_name=OFFICIAL_CLASS_NAMES[class_id],
                visible_points=int(support.sum()), methods={})
            for name, (masks, area) in proposals.items():
                intersection = masks[:, support].sum(axis=1)
                iou = intersection / np.maximum(area + support.sum() - intersection, 1)
                row["methods"][name] = dict(best_single_mask_iou=float(iou.max(initial=0)),
                    point_coverage=float(np.any(masks[:,support],axis=0).mean()) if len(masks) else 0.,
                    proposals=int(len(masks)))
            rows.append(row)
    def summarize(selected, name):
        if not selected:
            return None
        iou=np.asarray([row["methods"][name]["best_single_mask_iou"] for row in selected])
        return dict(instance_observations=len(selected), mean_best_iou=float(iou.mean()),
            oracle_recall25=float((iou>=.25).mean()), oracle_recall50=float((iou>=.5).mean()),
            oracle_recall75=float((iou>=.75).mean()),
            point_coverage=float(np.mean([row["methods"][name]["point_coverage"] for row in selected])))
    aggregate={name:dict(all=summarize(rows,name), mean_proposals=float(np.mean(cache_counts[name])),
        per_class={OFFICIAL_CLASS_NAMES[c]:summarize([r for r in rows if r["class_id"]==c],name)
                   for c in range(1,9)}) for name in sources}
    result=dict(schema="visible_lidar_proposal_oracle_v1", sequence=args.sequence,
        frames=args.end, status="complete", ground_truth_use="evaluation-only upper bound; not used in inference or parameter selection",
        protocol="same native static visible GT returns, 80m; mask IoU on sampled LiDAR returns, not dense 2D GT IoU; independent best mask per GT, no tracking",
        aggregate=aggregate, scene_wise=rows, sources={name:record(Path(path)/"manifest.json") for name,path in sources.items()},
        query_manifest=record(args.queries.parent/"manifest.json"), generator=record(__file__))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(aggregate,indent=2))


if __name__ == "__main__":
    main()
