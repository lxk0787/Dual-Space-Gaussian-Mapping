#!/usr/bin/env python3
"""Copy only proven-identical sensor/model mask records into a new full cache."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from gmmapro.outdoor.findanything_gt_input import record


def reuse(old_source, old_masks, new_source, output):
    old = json.loads(old_source.read_text())
    new = json.loads(new_source.read_text())
    masks = json.loads(old_masks.read_text())
    if old['semantic_or_instance_ground_truth_exported'] or new['semantic_or_instance_ground_truth_exported']:
        raise ValueError('sensor-only caches required')
    if masks['confidence_threshold'] != 0.5:
        raise ValueError('different CropFormer threshold')
    if record(masks['checkpoint'])['sha256'] != masks['checkpoint_sha256']:
        raise ValueError('changed checkpoint')
    commit = subprocess.check_output(['git', '-C', '/data/external/Entity', 'rev-parse', 'HEAD'], text=True).strip()
    if masks['entity_commit'] != commit:
        raise ValueError('changed CropFormer source')
    indices = {fid: i for i, fid in enumerate(new['source_frame_ids'])}
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for row in masks['records']:
        old_index = row.get('frame_id', int(Path(row['input']).stem))
        fid = old['source_frame_ids'][old_index]
        if fid not in indices:
            continue
        i = indices[fid]
        image = new_source.parent/'color'/f'{i}.jpg'
        if record(row['input'])['sha256'] != record(image)['sha256']:
            continue  # changed preprocessing is not a reusable observation
        src = record(row['output'])
        if src['sha256'] != row['sha256']:
            raise ValueError('changed old mask')
        destination = output/f'{i}.png'
        shutil.copy2(row['output'], destination)
        records.append(dict(source_frame_id=fid, ovi_index=i, source_mask=src,
                            output=record(destination), image=record(image)))
    result = dict(old_source=record(old_source), old_masks=record(old_masks),
                  new_source=record(new_source), records=records,
                  reused=len(records), missing=len(indices)-len(records))
    (output/'reuse_manifest.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ('old-source', 'old-masks', 'new-source', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    result = reuse(a.old_source, a.old_masks, a.new_source, a.output)
    print(json.dumps({k: result[k] for k in ('reused', 'missing')}))
