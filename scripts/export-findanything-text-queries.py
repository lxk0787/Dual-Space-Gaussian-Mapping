#!/usr/bin/env python3
"""Explicit local SemanticKITTI query adaptation, not the unpublished paper prompts."""
import argparse
import inspect
import json
from pathlib import Path

import clip
import numpy as np
import torch

from gmmapro.evaluation.findanything_native import sha256_file
from gmmapro.evaluation.findanything_text import load_released_text_encoder
from gmmapro.evaluation.semantic_kitti import OFFICIAL_CLASS_NAMES, OFFICIAL_LEARNING_INV


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("/checkpoints/FindAnything/vl-vision-model.pt"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-template", default="a photo of a {}")
    parser.add_argument('--taxonomy', choices=('semantickitti19', 'kitti36019', 'tartanground_Downtown',
        'tartanground_ConstructionSite','tartanground_AbandonedCable','tartanground'), default='semantickitti19')
    parser.add_argument('--scene',help='Required with generic tartanground taxonomy')
    parser.add_argument('--dataset-root',type=Path,default=Path('/data/datasets/tartanground'))
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        raise ValueError("output must use the .npz extension")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError("refusing to overwrite a frozen query artifact")
    if args.prompt_template.count("{}") != 1:
        raise ValueError("prompt template must contain exactly one {} field")
    torch.set_num_threads(6)
    encoder, digest = load_released_text_encoder(args.checkpoint)
    labels = [value.replace("-", " ") for value in OFFICIAL_CLASS_NAMES[1:]]
    ids = [OFFICIAL_LEARNING_INV[i] for i in range(1,20)]
    if args.taxonomy == 'kitti36019':
        labels = ['road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light',
                  'traffic sign', 'vegetation', 'terrain', 'sky', 'person', 'rider', 'car',
                  'truck', 'bus', 'train', 'motorcycle', 'bicycle']
        ids = [7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33]
    elif args.taxonomy.startswith('tartanground'):
        from gmmapro.outdoor import TartanGroundDataset, TartanGroundDatasetConfig
        scene=args.scene if args.taxonomy=='tartanground' else args.taxonomy.split('_',1)[1]
        if not scene:raise ValueError('explicit scene required with generic tartanground taxonomy')
        data = TartanGroundDataset(TartanGroundDatasetConfig(root=args.dataset_root,scene=scene, end=1))
        labels = list(data.class_names[1:])
        ids = list(range(1, len(labels)+1))
    prompts = [args.prompt_template.format(value) for value in labels]
    with torch.inference_mode():
        features = encoder(clip.tokenize(prompts, context_length=encoder.context_length)).float()
        features = features / torch.linalg.norm(features, dim=1, keepdim=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, features=features.numpy(),
                        category_ids=np.asarray(ids, np.uint32),
                        feature_model_sha256=np.asarray(digest), prompts=np.asarray(prompts))
    source = Path(inspect.getfile(clip.model.CLIP))
    tokenizer = Path(inspect.getfile(clip.tokenize))
    manifest = {"schema_version": 1, "condition": "explicit local " + args.taxonomy + " text-query adaptation",
                "taxonomy": args.taxonomy, "category_ids": ids, "class_names": labels,
                "checkpoint": str(args.checkpoint), "feature_model_sha256": digest,
                "prompt_template": args.prompt_template, "prompts": prompts,
                "precision": "CPU FP32 text tower from released checkpoint; official CLIP encode_text",
                "original_paper_prompt_reproduced": False,
                "limitation": "Released Replica txt vectors lack prompt-generation metadata; these are explicitly new fixed prompts, not claimed identical to that archive.",
                "encoder_source_sha256": sha256_file(source), "tokenizer_source_sha256": sha256_file(tokenizer),
                "output_sha256": sha256_file(args.output), "output_bytes": args.output.stat().st_size}
    if args.taxonomy.startswith('tartanground'):
        from gmmapro.outdoor.findanything_gt_input import record
        manifest['scene']=scene
        manifest['taxonomy_files']={k:record(v) for k,v in data.label_mapping_paths.items()}
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
