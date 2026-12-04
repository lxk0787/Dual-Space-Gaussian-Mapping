#!/usr/bin/env python3
"""U1 fixed-model readout experiment: same A@R for object and shared GMMs.

No geometry/tracker/frontend recomputation, GT input or default promotion.
Outputs are a decoder ablation, not new online runs. Evaluation is separate.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np

from gmmapro.outdoor.field_replay import atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]


def read(path): return json.loads(Path(path).read_text())


def task_output(root, key):
    record = read(root/'tasks'/(key+'.json'))
    if record['status']!='complete': raise ValueError('incomplete source '+key)
    return Path(record['output'])


def indoor(scene, output):
    from plyfile import PlyData
    from gmmapro.evaluation.gmm_compression import load_model
    from gmmapro.core.gaussian_object_query import from_object_model
    row = next(r for r in read(ROOT/'reports/latest/indoor_ovi_protocol_v25/scene_wise.json')
        ['replica']['indoor_online_v25'] if r['scene']==scene and r['seed']==0)
    source = Path(row['source']).parent
    model = source/'serialized_map/lineage_instance_gmm.bin'
    surface = source/'cropformer_inst/instance_mesh_gmmap_common_surface_200.ply'
    ply = PlyData.read(surface); v=ply['vertex']
    xyz = np.column_stack([v[k] for k in ('x','y','z')])
    query = from_object_model(load_model(model))
    labels,confidence,unknown = query.decode(xyz)
    changed = int(np.count_nonzero(labels!=v['label']))
    original_hash=hashlib.sha256(np.asarray(v['label']).tobytes()).hexdigest()
    v.data['label'] = labels.astype(v.data['label'].dtype)
    path=output/'candidate.ply';ply.write(path)
    np.savez_compressed(output/'query_diagnostics.npz',confidence=confidence,unknown=unknown)
    return dict(scene=scene,dataset='replica',seed=0,points=len(xyz),changed_raw_labels=changed,
        candidate_surface=str(path),reference_run=str(source),
        frozen_semantic_features=str(source/'cropformer_inst/inst_sem_siglip-l-16-384_200_incre_combine.pkl'),
        sources={str(p):digest(p) for p in (model,surface,Path(row['source']))},
        old_labels_sha256=original_hash,candidate_surface_sha256=digest(path),
        identity_policy='object-conditioned responsibility; same A@R operator',
        published_reference_metrics=row['metrics'])


def outdoor(scene, output, root, soft_core_votes=False, causal_exclusion=False):
    from gmmapro.outdoor.field_backend import FieldBackend
    from gmmapro.outdoor.field_observer import decode_surface
    from gmmapro.core.gaussian_object_query import from_occupied_graph
    replay=task_output(root,'replay-R-'+scene);capture=task_output(root,'capture-'+scene)
    backend=FieldBackend.load(replay/'field_map')
    if backend.config.stage!='R':raise ValueError('expected frozen R')
    query=from_occupied_graph(backend.snapshot,backend.graph,backend.config,causal_exclusion=causal_exclusion)
    source=capture/'raw_predictions/gmmap_instance_decode_inputs.npz'
    with np.load(source,allow_pickle=False) as z: values={k:z[k] for k in z.files}
    # The only method replacement is readout. No tracker or geometry feedback.
    def unified_decode(points,parent_ids=None):
        labels,confidence,unknown=query.decode(points)
        return labels,confidence,0
    backend.decode=unified_decode
    config=read(capture/'startup_resolved_config.json')['evaluation']
    radii={int(k):v for k,v in config['hierarchical_ellipsoid']['core_radius_by_label'].items()}
    if soft_core_votes:
        from gmmapro.core.object_responsibility import grouped_object_mass
        from gmmapro.outdoor.ellipsoid_instances import merge_instance_cores_by_entity_evidence
        mapping=config.get('online_instance_graph',{})
        if mapping.get('core_partition',{}).get('enabled',False):
            raise ValueError('soft grouped query requires unsplit reference cores')
        mass={}
        for begin in range(0,len(values['xyz']),8192):
            selected=slice(begin,begin+8192)
            votes=grouped_object_mass(query.query(values['xyz'][selected]),values['core_ids'][selected])
            for core,row in votes.items():
                target=mass.setdefault(core,{})
                for entity,weight in row.items():target[entity]=target.get(entity,0.)+weight
        xyz,labels,confidence=values['xyz'],values['labels'],values['confidence']
        keys=('minimum_core_support_fraction','minimum_entity_purity','minimum_entity_margin',
              'minimum_cores_per_merge','require_same_semantic_label')
        identity,audit=merge_instance_cores_by_entity_evidence(values['core_ids'],labels,
            np.zeros(len(xyz),np.int64),core_entity_mass=mass,return_diagnostics=True,
            **{key:mapping[key] for key in keys if key in mapping})
        atomic_json(output/'soft_core_merges.json',audit)
    else:
        xyz,labels,confidence,identity=decode_surface(backend,values['xyz'],values['labels'],
            values['confidence'],values['core_ids'],config.get('online_instance_graph',{}),radii)
    original=replay/'raw_predictions/gmmap.npz'
    with np.load(original,allow_pickle=False) as z:
        for key,value in [('xyz',xyz),('labels',labels),('confidence',confidence)]:
            if not np.array_equal(value,z[key],equal_nan=True):raise ValueError('changed frozen '+key)
        changed=int(np.count_nonzero(identity!=z['instance_ids']))
    candidate=output/'candidate.npz'
    np.savez_compressed(candidate,xyz=xyz,labels=labels,confidence=confidence,instance_ids=identity)
    job=read(task_output(root,'score-R-'+scene)/'job.json');job['method']='unified-U1c' if causal_exclusion else ('unified-U1b' if soft_core_votes else 'unified-U1')
    atomic_json(output/'job.json',job)
    return dict(dataset=scene.split('-')[0],scene=scene,seed=0,points=len(xyz),
        changed_raw_labels=changed,candidate_surface=str(candidate),candidate_surface_sha256=digest(candidate),
        reference_score=str(task_output(root,'score-R-'+scene)/'evaluation'),
        sources={str(p):digest(p) for p in (source,original,replay/'field_map/field_resume.json',
            replay/'field_map/field_geometry.npz',capture/'startup_resolved_config.json')},
        identity_policy='committed sparse component distribution; same A@R operator',
        soft_core_votes=soft_core_votes,
        causal_exclusion=causal_exclusion,
        semantic_xyz_confidence_exactly_unchanged=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scene',required=True,choices=['office0','room0','kitti360-0000','semantickitti-0008'])
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--soft-core-votes',action='store_true',
                        help='U1b: aggregate posterior mass before core argmax; no threshold change')
    parser.add_argument('--causal-exclusion',action='store_true',
                        help='U1c: committed geometric seed vetoes co-visible different entity mass')
    parser.add_argument('--reference-root',type=Path,default=Path('/runs/outdoor-field-v1-full-20260929'))
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',condition=('U1b C@A@R soft core votes' if args.soft_core_votes else 'U1 same A@R frozen-map decoder ablation'),
        online_mapping_rerun=False,gt_used=False,failures=[],scene=args.scene)
    if args.causal_exclusion:status['condition']='U1c shared query with committed same-view exclusion; identity prior remains'
    status['source_files']={str(p.relative_to(ROOT)):digest(p) for p in (
        Path(__file__).resolve(),ROOT/'src/gmmapro/core/gaussian_object_query.py',
        ROOT/'src/gmmapro/core/object_responsibility.py',ROOT/'src/gmmapro/core/support_algebra.py',
        ROOT/'src/gmmapro/outdoor/ellipsoid_instances.py',ROOT/'src/gmmapro/core/causal_exclusion.py')}
    atomic_json(args.output/'manifest.json',status);start=time.perf_counter()
    try:
        row=indoor(args.scene,args.output) if args.scene in ('office0','room0') else outdoor(args.scene,args.output,args.reference_root,args.soft_core_votes,args.causal_exclusion)
        status.update(status='complete',result=row,elapsed_s=time.perf_counter()-start)
        print(json.dumps(dict(scene=args.scene,changed=row['changed_raw_labels'],elapsed_s=status['elapsed_s'])),flush=True)
    except BaseException as error:
        status.update(status='failed',failures=[dict(error=str(error),traceback=traceback.format_exc())]);raise
    finally:atomic_json(args.output/'manifest.json',status)


if __name__=='__main__':main()
