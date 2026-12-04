#!/usr/bin/env python3
"""Requery frozen ConceptFusion maps, treating undefined cosine as unknown."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

os.environ.setdefault('HF_HOME', '/checkpoints/RayFronts/HF')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), '/data/external/RayFronts', '/data/external/RayFronts/scripts']
sys.modules['rerun'] = types.ModuleType('rerun')
import numpy as np
import torch
import open_clip
import eval_utils
from rayfronts.image_encoders.conceptfusion import ConceptFusionEncoder
from rayfronts.image_encoders.base import LangImageEncoder
from gmmapro.outdoor.findanything_gt_input import record


def query(feat, text, chunk_size=100000):
    predictions = torch.zeros(len(feat), dtype=torch.long, device=feat.device)
    confidence = torch.zeros(len(feat), dtype=torch.float32, device=feat.device)
    for begin in range(0, len(feat), chunk_size):
        part = feat[begin:begin + chunk_size]
        valid = torch.isfinite(part).all(dim=1) & (torch.linalg.vector_norm(part, dim=1) > 0)
        if not valid.any():
            continue
        usable = part[valid]
        pred = eval_utils.compute_semseg_preds(usable, text, .5, .1, 100000)
        sim = eval_utils.utils.compute_cos_sim(text, usable, softmax=True)
        score = sim.gather(1, (pred - 1).clamp(min=0)[:, None]).squeeze(1)
        predictions[begin:begin + len(part)][valid] = pred
        confidence[begin:begin + len(part)][valid] = torch.where(pred > 0, score, 0)
    if not torch.isfinite(confidence).all():
        raise ValueError('nonfinite confidence after valid-feature query')
    return predictions, confidence


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--map', type=Path, required=True)
    p.add_argument('--old-surface', type=Path, required=True)
    p.add_argument('--old-manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location('classes', ROOT / 'scripts/run-semantickitti-rayfronts-baseline.py')
    classes = importlib.util.module_from_spec(spec); spec.loader.exec_module(classes)
    prior = json.loads(a.old_manifest.read_text())
    if prior['status'] != 'complete' or prior['encoder'] != 'conceptfusion' or prior['dataset'] != 'semantickitti':
        raise ValueError('incompatible mapping manifest')
    start = time.monotonic()
    enc = ConceptFusionEncoder.__new__(ConceptFusionEncoder)
    LangImageEncoder.__init__(enc, a.device)
    enc.model, _, enc.preprocess = open_clip.create_model_and_transforms('ViT-L-14', 'laion2b_s32b_b82k', device=a.device)
    enc.model.eval(); enc.tokenizer = open_clip.get_tokenizer('ViT-L-14')
    with torch.inference_mode():
        text = enc.encode_labels(list(classes.CLASSES))
        data = torch.load(a.map, map_location='cpu', weights_only=True)
        feat = data['global_vox_rgb_feat_conf'][:, 3:-1]
        old = np.load(a.old_surface)
        xyz = data['global_vox_xyz'].numpy().astype(np.float32)
        if not np.array_equal(xyz, old['xyz']): raise ValueError('map/surface geometry mismatch')
        valid = torch.isfinite(feat).all(dim=1) & (torch.linalg.vector_norm(feat, dim=1) > 0)
        invalid = ~valid.numpy(); oldbad = ~np.isfinite(old['confidence'])
        pred, score = query(feat.to(a.device), text)
        pred = pred.cpu().numpy(); score = score.cpu().numpy()
        labels = np.zeros(len(pred), np.uint16); positive = pred > 0
        labels[positive] = classes.RAW_IDS[pred[positive] - 1]
        np.savez_compressed(a.output/'surface.npz', xyz=xyz, labels=labels, confidence=score)
        audit = dict(status='complete', map=record(a.map), old_surface=record(a.old_surface), old_manifest=record(a.old_manifest),
                     surface=record(a.output/'surface.npz'), points=len(pred), invalid=int(invalid.sum()),
                     old_nonfinite=int(oldbad.sum()), invalid_old_nonfinite_equal=bool(np.array_equal(invalid, oldbad)),
                     changed_labels=int(np.count_nonzero(labels != old['labels'])), nonfinite_scores=int((~np.isfinite(score)).sum()),
                     wall_s=time.monotonic()-start, device=a.device, gpu_state=subprocess.check_output(['nvidia-smi'], text=True),
                     python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                     upstream_commit=subprocess.check_output(['git','-C','/data/external/RayFronts','rev-parse','HEAD'], text=True).strip(),
                     source=record(__file__), official_eval=record('/data/external/RayFronts/scripts/eval_utils.py'),
                     official_utils=record('/data/external/RayFronts/rayfronts/utils.py'),
                     official_encoder=record('/data/external/RayFronts/rayfronts/image_encoders/conceptfusion.py'))
        (a.output/'manifest.json').write_text(json.dumps(audit, indent=2, allow_nan=False)+'\n')

if __name__ == '__main__': main()
