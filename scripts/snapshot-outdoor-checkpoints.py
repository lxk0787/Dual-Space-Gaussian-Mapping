#!/usr/bin/env python3
"""Content audit of existing outdoor model files; never downloads weights."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "openclip_vit_b32_laion2b": "/checkpoints/open_clip/models--laion--CLIP-ViT-B-32-laion2B-s34B-b79K/snapshots/1a25a446712ba5ee05982a381eed697ef9b435cf/open_clip_model.safetensors",
    "segformer_b0_cityscapes_main_bin": "/checkpoints/huggingface/models--nvidia--segformer-b0-finetuned-cityscapes-1024-1024/snapshots/21b3847fae21ddee674abd31129307b6a1235bd9/pytorch_model.bin",
    "segformer_b0_cityscapes_cached_safe_conversion": "/checkpoints/huggingface/models--nvidia--segformer-b0-finetuned-cityscapes-1024-1024/snapshots/a8df754056355c08d3d8c9c4f5b5988e4bd2f676/model.safetensors",
    "findanything_esam_fast": "/checkpoints/FindAnything/esam-model-fast.pt",
    "rayfronts_radio_v25_large_half": "/checkpoints/torch-hub/hub/checkpoints/radio-v2.5-l_half.pth.tar",
}


def main():
    rows = {}
    for name, filename in FILES.items():
        path = Path(filename)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(block)
        rows[name] = {"path": filename, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    payload = {"scope": "post-run existing-cache content audit, not a claim that legacy manifests recorded every loaded file; both cached SegFormer serialization variants retained", "weights": rows}
    output = ROOT / "reports/latest/ellipsoid_system_review/outdoor_upgrade/checkpoint_content_audit.json"
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(output)


if __name__ == "__main__":
    main()
