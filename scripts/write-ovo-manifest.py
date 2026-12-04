#!/usr/bin/env python3
"""Record the exact OVO baseline code, environment, inputs, and checkpoints."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


OVO_ROOT = Path("/data/external/OVO")


def command(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def file_record(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="/runs/ovo/manifest.json")
    args = parser.parse_args()
    repo_status = command("git", "status", "--porcelain", cwd=OVO_ROOT)
    submodules = []
    for line in command("git", "submodule", "status", "--recursive", cwd=OVO_ROOT).splitlines():
        fields = line.strip().split()
        submodules.append({"commit": fields[0].lstrip("-+"), "path": fields[1]})
    snapshot = (
        Path("/checkpoints/huggingface/hub")
        / "models--timm--ViT-SO400M-14-SigLIP-384"
        / "snapshots" / "ac16108d567c4389e6cd2b11c9b8585f7474435b"
    )
    payload = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "repository": {
            "path": str(OVO_ROOT),
            "commit": command("git", "rev-parse", "HEAD", cwd=OVO_ROOT),
            "status_porcelain": repo_status.splitlines(),
            "submodules": submodules,
        },
        "environment": {
            "conda_prefix": "/opt/conda/envs/ovo",
            "python": command("conda", "run", "-n", "ovo", "python", "--version"),
            "packages": json.loads(command("conda", "list", "-n", "ovo", "--json")),
        },
        "checkpoints": {
            "sam2_1_hiera_large": file_record(
                "/checkpoints/OVO/sam_ckpts/sam2.1_hiera_large.pt"
            ),
            "clip_fusion": file_record(
                "/checkpoints/OVO/weights_predictor/base/model.pt"
            ),
            "clip_fusion_hparams": file_record(
                OVO_ROOT / "data/input/weights_predictor/base/hparams.yaml"
            ),
            "siglip_open_clip": {
                **file_record(snapshot / "open_clip_model.safetensors"),
                "revision": "ac16108d567c4389e6cd2b11c9b8585f7474435b",
            },
        },
        "configs": {
            name: file_record(OVO_ROOT / relative)
            for name, relative in {
                "ovo": "data/working/configs/ovo.yaml",
                "replica": "data/working/configs/Replica/replica.yaml",
                "eval": "data/working/configs/Replica/eval_info.yaml",
                "vanilla_mapper": "data/working/configs/slam/vanilla/replica.yaml",
            }.items()
        },
        "data": {
            "replica_view": "/data/ovo_input/Replica",
            "official_scene_count": 8,
            "rgbd_pose_source": "/data/Replica",
            "mesh_source": "/data/replica_gt/cull_mesh",
            "semantic_gt_source": str(
                (OVO_ROOT / "data/input/replica_semantic_gt").resolve()
            ),
            "scannet_status": "blocked: official authorized data unavailable",
        },
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
    print(json.dumps({"output": str(output), "bytes": output.stat().st_size}))


if __name__ == "__main__":
    main()
