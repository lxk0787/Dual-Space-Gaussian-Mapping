#!/usr/bin/env python3
"""Validate shared kernels against pinned pre-unification source on real maps.

Full frozen surfaces, NOT a new online run or accuracy evaluation. Frontends,
geometry, semantics and evaluators are not executed or changed. No GT is read.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import types

import numpy as np
from plyfile import PlyData

ROOT = Path(__file__).resolve().parents[1]
BASE = 'b0b5fad'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def reference_module(relative, name):
    source = subprocess.check_output(['git', 'show', BASE + ':' + relative], cwd=str(ROOT))
    module = types.ModuleType(name); sys.modules[name] = module
    exec(compile(source, BASE + ':' + relative, 'exec'), module.__dict__)
    return module, hashlib.sha256(source).hexdigest()


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')
    temp.replace(path)


def indoor(args, legacy, scene):
    from gmmapro.evaluation.gmm_compression import load_model
    from gmmapro.core.instance_decode import decode_model
    rows = json.loads((ROOT/'reports/latest/indoor_ovi_protocol_v25/scene_wise.json').read_text())
    row = next(r for r in rows['replica']['indoor_online_v25'] if r['scene']==scene and r['seed']==0)
    folder = Path(row['source']).parent
    model_path = folder/'serialized_map/lineage_instance_gmm.bin'
    surface = folder/'cropformer_inst/instance_mesh_gmmap_common_surface_200.ply'
    model = load_model(model_path); vertex = PlyData.read(surface)['vertex']
    xyz = np.column_stack([vertex[k] for k in ('x', 'y', 'z')])
    outputs, elapsed = [], []
    for implementation in (legacy.decode_model, decode_model):
        started = time.perf_counter()
        labels, _ = implementation(model, xyz, candidate_components=2048,
            chunk_size=1024, device=args.device, score_mode='occupancy_support', workers=4)
        elapsed.append(time.perf_counter()-started); outputs.append(labels)
    changed = int(np.count_nonzero(outputs[0] != outputs[1]))
    for name, values in zip(('reference', 'shared'), outputs):
        np.save(args.output/(scene+'-'+name+'.npy'), values)
    return dict(dataset='replica', scene=scene, seed=0, points=len(xyz), changed=changed,
        passed=changed==0, device=args.device, decode_seconds=elapsed,
        source_files={str(p):digest(p) for p in (model_path,surface,folder/'config.resolved.yaml')},
        labels_sha256=[hashlib.sha256(x.tobytes()).hexdigest() for x in outputs])


def outdoor(args, legacy, scene):
    from gmmapro.outdoor.field_snapshot import QuerySnapshot
    from gmmapro.outdoor.field_support import SupportCSR
    task = json.loads((args.outdoor_root/'tasks'/('replay-R-'+scene+'.json')).read_text())
    if task['status']!='complete': raise ValueError('reference not complete')
    folder = Path(task['output']); query = folder/'field_map/field_query.npz'
    raw = folder/'raw_predictions/gmmap.npz'
    backend = QuerySnapshot.load(query)
    if backend.config.stage!='R': raise ValueError('not frozen R')
    with np.load(raw, allow_pickle=False) as z: xyz = z['xyz']
    differences = dict(parent=0, likelihood=0, weights=0, unknown=0, object_ids=0)
    hashes = [hashlib.sha256(),hashlib.sha256()]
    started = time.perf_counter()
    for begin in range(0, len(xyz), 8192):
        support = backend.index.query(xyz[begin:begin+8192])
        old = legacy.SupportCSR(support.indptr,support.columns,support.likelihood,support.gradient)
        new = SupportCSR(support.indptr,support.columns,support.likelihood,support.gradient)
        parents_a, score_a = old.hard(backend.snapshot); parents_b, score_b = new.hard(backend.snapshot)
        wa, ua = old.normalized(); wb, ub = new.normalized()
        ia, ib = backend.graph.decode(parents_a), backend.graph.decode(parents_b)
        for name,a,b in (('parent',parents_a,parents_b),('likelihood',score_a,score_b),
                          ('weights',wa,wb),('unknown',ua,ub),('object_ids',ia,ib)):
            differences[name] += int(np.count_nonzero(a!=b))
        hashes[0].update(ia.tobytes()); hashes[1].update(ib.tobytes())
    return dict(dataset=scene.split('-')[0], scene=scene, seed=0, points=len(xyz),
        changed=differences, passed=not any(differences.values()),
        elapsed_seconds=time.perf_counter()-started, source_files={str(p):digest(p) for p in (query,raw)},
        labels_sha256=[h.hexdigest() for h in hashes],
        scope='all raw surface supports and R parent decoding; final core partition unchanged, not rerun')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--outdoor-root', type=Path, default=Path('/runs/outdoor-field-v1-full-20260929'))
    args = parser.parse_args()
    if args.device!='cpu' and not os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise ValueError('GPU must be explicitly selected by CUDA_VISIBLE_DEVICES')
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(status='running', reference_commit=BASE, cases=[], failures=[],
        scope='frozen-surface numerical parity, not new online accuracy results',
        unified_algorithm_promoted=False, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES',''))
    save(args.output/'audit.json',result)
    try:
        old_gmm, h1 = reference_module('src/gmmapro/evaluation/gmm_compression.py','pre_unified_gmm')
        old_support, h2 = reference_module('src/gmmapro/outdoor/field_support.py','pre_unified_support')
        result['reference_source_sha256']=[h1,h2]
        result['current_source_sha256']={str(p.relative_to(ROOT)):digest(p) for p in (
            ROOT/'src/gmmapro/core/support_algebra.py',
            ROOT/'src/gmmapro/core/instance_decode.py',
            ROOT/'src/gmmapro/representation/lineage_gmm.py',
            ROOT/'src/gmmapro/evaluation/gmm_compression.py', ROOT/'src/gmmapro/outdoor/field_support.py')}
        for scene in ('office0','room0','kitti360-0000','semantickitti-0008'):
            print('validating',scene,flush=True)
            row = indoor(args,old_gmm,scene) if scene in ('office0','room0') else outdoor(args,old_support,scene)
            result['cases'].append(row);save(args.output/'audit.json',result)
            print(scene,'passed=',row['passed'],'points=',row['points'],flush=True)
            if not row['passed']: raise RuntimeError('numerical regression: '+scene)
        result['status']='passed'
    except BaseException as error:
        result['status']='failed';result['failures'].append(dict(message=str(error),traceback=traceback.format_exc()))
        raise
    finally:
        save(args.output/'audit.json',result)


if __name__=='__main__': main()
