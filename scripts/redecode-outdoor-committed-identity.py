#!/usr/bin/env python3
"""GT-free paired identity-only ablation on frozen decoder inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from gmmapro.outdoor.ellipsoid_instances import merge_instance_cores_by_entity_evidence


def record(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    config = json.loads((a.run/'resolved_config.json').read_text())
    source = a.run/'raw_predictions/gmmap_instance_decode_inputs.npz'
    frozen = a.run/'raw_predictions/gmmap.npz'
    keys = ('minimum_core_support_fraction', 'minimum_entity_purity',
            'minimum_entity_margin', 'minimum_cores_per_merge')
    mapping = config.get('evaluation', {}).get('online_instance_graph', {})
    if mapping.get('track_surface_partition') or mapping.get('spatial_mode_partition', {}).get('enabled'):
        raise ValueError('this audit requires no later spatial partition')
    if mapping.get('require_same_semantic_label', True) is not True:
        raise ValueError('source must be the unchanged legacy decoder')
    options = {k: mapping[k] for k in keys if k in mapping}
    records = {}; a.output.mkdir(parents=True)
    try:
        with np.load(source) as z, np.load(frozen) as f:
            legacy = merge_instance_cores_by_entity_evidence(z['core_ids'], z['labels'], z['entity_ids'], **options)
            if not all(np.array_equal(z[k], f[k]) for k in ('xyz', 'labels', 'confidence')) or not np.array_equal(legacy, f['instance_ids']):
                raise ValueError('frozen legacy surface/identity reproduction failed')
            start = time.perf_counter()
            ids, diagnostics = merge_instance_cores_by_entity_evidence(
                z['core_ids'], z['labels'], z['entity_ids'], **options,
                require_same_semantic_label=False, return_diagnostics=True)
            elapsed = time.perf_counter()-start
            out = a.output/'surface.npz'
            np.savez_compressed(out, xyz=z['xyz'], labels=z['labels'], confidence=z['confidence'], instance_ids=ids)
            records = dict(status='complete', scope='frozen final surface identity-only dev ablation; not online tracking improvement',
                gt_used=False, legacy_exact=True, xyz_semantic_confidence_exact=True,
                changed_id_points=int(np.count_nonzero(ids != legacy)), decode_s=elapsed,
                diagnostics=diagnostics, thresholds=options, require_same_semantic_label=False,
                source=[record(source),record(frozen),record(a.run/'resolved_config.json')],
                output=record(out), source_code=record(Path(__file__)),
                git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(), failures=[])
    except Exception as e:
        records.update(status='failed', failures=[dict(type=type(e).__name__, message=str(e))])
        raise
    finally:
        (a.output/'manifest.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__ == '__main__':
    main()
