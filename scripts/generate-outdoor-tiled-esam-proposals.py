#!/usr/bin/env python3
"""Bounded canonical eSAM crops on KITTI-360 or SemanticKITTI; no GT access."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("semantickitti", "kitti360"), default="semantickitti")
    p.add_argument("--dataset-root", type=Path)
    p.add_argument("--sequence", type=int, default=8)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=100)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path, default=Path("/checkpoints/FindAnything/esam-model-fast.pt"))
    p.add_argument("--overlap", type=float, default=.25)
    p.add_argument("--crop-edge-pixels", type=float, default=20.)
    p.add_argument("--network-input", choices=("traced-canonical", "trace-verified"), default="trace-verified")
    p.add_argument("--global-only", action="store_true", help="one full-frame pass, no aspect crop ablation")
    args = p.parse_args()
    if args.output.exists(): raise FileExistsError("refuse overwriting proposal run: " + str(args.output))
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    from gmmapro.outdoor.esam_input_contract import EsamInputAdapter
    from gmmapro.outdoor.esam_tiles import canonical_crop_boxes, restore_crop_proposals
    from gmmapro.outdoor.findanything_gt_input import record
    from gmmapro.outdoor import (OutdoorProposalConfig, findanything_official_nms,
                                select_overlapping_proposals, save_proposal_frame)
    from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig
    from gmmapro.outdoor.kitti360 import Kitti360Dataset, Kitti360DatasetConfig
    args.output.mkdir(parents=True)
    manifest = dict(status="running", argv=sys.argv, source=record(__file__),
        implementation=[record(ROOT / "src/gmmapro/outdoor" / f) for f in ("esam_input_contract.py", "esam_tiles.py", "proposals.py")],
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        dataset=args.dataset, sequence=args.sequence, gpu=args.gpu,
        models=record(args.model), semantic_or_instance_ground_truth_used=False,
        overlap=args.overlap, crop_edge_pixels=args.crop_edge_pixels, frames=[], failures=[])
    def publish():
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
    publish()
    try:
        if args.dataset == "semantickitti":
            dataset = SemanticKittiDataset(SemanticKittiDatasetConfig(
                root=args.dataset_root or Path("/data/datasets/semantic_kitti"), sequence=args.sequence,
                start=args.start,end=args.end,step=args.step,max_depth_m=80.,require_velodyne=False))
        else:
            dataset = Kitti360Dataset(Kitti360DatasetConfig(
                root=args.dataset_root or Path("/data/datasets/kitti360"), sequence=args.sequence,
                start=args.start,end=args.end,step=args.step,max_depth_m=80.))
        adapter = EsamInputAdapter(manifest["models"]["sha256"], args.network_input)
        model = torch.jit.load(str(args.model), map_location="cuda").eval()
        with torch.inference_mode():
            for _ in range(3): model(torch.zeros((*adapter.size, 3), dtype=torch.uint8, device="cuda"))
            torch.cuda.synchronize()
        config = OutdoorProposalConfig(minimum_score=.5, minimum_area=32, maximum_area_fraction=.75, duplicate_iou=.90)
        manifest.update(network_input_contract=adapter.manifest(), selection=vars(config), selected_frames=list(dataset.selected_indices()),
                        device_name=torch.cuda.get_device_name(), network_calls_per_frame="1 global" if args.global_only else "1 global + sensor-aspect crops")
        for frame in dataset:
            begin = time.perf_counter(); tiles = canonical_crop_boxes(frame.rgb.shape[:2], adapter.size, args.overlap)
            if args.global_only: tiles=tiles[:1]
            masks, boxes = [], []; network_s = 0.; raw_count = seam_rejected = 0
            with torch.inference_mode():
                for crop in tiles:
                    x0,y0,x1,y1 = crop
                    rgb = adapter.prepare(frame.rgb[y0:y1,x0:x1])
                    t = time.perf_counter()
                    m,b = model(torch.from_numpy(np.ascontiguousarray(rgb)).to("cuda"))
                    torch.cuda.synchronize(); network_s += time.perf_counter()-t
                    m = m.squeeze(-1).cpu().numpy().astype(bool); b = b.cpu().numpy().astype(np.float32)
                    raw_count += len(m)
                    select = findanything_official_nms(b, .7)
                    m,b,keep = restore_crop_proposals(adapter,m[select],b[select],crop,frame.rgb.shape[:2],args.crop_edge_pixels)
                    seam_rejected += int((~keep).sum()); masks.append(m); boxes.append(b)
            masks = np.concatenate(masks); boxes = np.concatenate(boxes)
            result = select_overlapping_proposals(masks,np.ones(len(masks),np.float32),boxes,None,config,
                source=f"{args.model.name}: official per-crop NMS and crop-edge rejection")
            processing_s = time.perf_counter()-begin
            output = args.output / f"{frame.frame_id:06d}.npz"
            save_proposal_frame(output,result)
            manifest["frames"].append(dict(frame_id=int(frame.frame_id), crops=tiles, raw_masks=raw_count,
                seam_rejected=seam_rejected,cached_masks=len(result.masks),network_s=network_s,
                processing_s=processing_s,processing_and_write_s=time.perf_counter()-begin,output=record(output)))
            if len(manifest["frames"]) % 20 == 0: publish(); print("cached",len(manifest["frames"]),flush=True)
        assert [r["frame_id"] for r in manifest["frames"]] == manifest["selected_frames"]
        manifest.update(status="complete", peak_vram_bytes=int(torch.cuda.max_memory_allocated()))
    except BaseException as error:
        manifest.update(status="failed",failures=[dict(type=type(error).__name__,message=str(error))]); raise
    finally: publish()


if __name__ == "__main__": main()
