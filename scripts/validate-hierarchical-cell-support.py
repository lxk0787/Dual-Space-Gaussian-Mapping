#!/usr/bin/env python3
"""Finite-support topology correction and exact query-kernel parity.

Reuse complete frozen models, not a rerun of tracking or learned frontends.
The small-hole unit test motivates this condition; no scalar threshold search.
"""
import argparse
from dataclasses import replace
import importlib.util
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np

from gmmapro.core.observed_surface import ObservedSupportConfig,FiniteSurfaceQuery
from gmmapro.outdoor.field_replay import atomic_json,digest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('hierarchy_run',ROOT/'scripts/run-hierarchical-support-development.py')
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)


def compact_language(source, entities, output):
    from gmmapro.outdoor.object_language_bank import TrackLanguageBank
    bank=TrackLanguageBank.load(source)
    used=set(map(int,entities))
    records=[r for r in bank.records(stable_only=True) if r['track_id'] in used]
    ids=np.array([r['track_id'] for r in records],np.int64)
    features=np.array([r['prototype'] for r in records])
    np.savez_compressed(output,entity_ids=ids,features=features)
    with np.load(output,allow_pickle=False) as z:
        np.testing.assert_array_equal(features,z['features']);np.testing.assert_array_equal(ids,z['entity_ids'])
    atomic_json(output.with_suffix('.json'),dict(schema='query_only_region_prototypes_v1',
        source_sha256=digest(source),language_space=bank.feature_provenance,
        resume_supported=False,exact_prototypes=True,objects_regions=len(ids)))
    return bank


def run(args):
    source=args.source;meta=helper.read(source/'manifest.json')
    if meta['status']!='complete':raise ValueError('complete hierarchy candidate required')
    domain='indoor' if args.scene=='office0' else 'outdoor'
    original=helper.read(source/'resolved_config.json')
    cfg=ObservedSupportConfig(**original[domain])
    with np.load(source/'finite_support.npz',allow_pickle=False) as z:
        parts={k:z[k] for k in z.files}
    if domain=='indoor':
        from plyfile import PlyData
        reference=Path(meta['result']['reference_run'])
        ply=PlyData.read(reference/'cropformer_inst/instance_mesh_gmmap_common_surface_200.ply')
        xyz=np.column_stack([ply['vertex'][k] for k in ('x','y','z')]);base_ids=np.asarray(ply['vertex']['label']).copy()
    else:
        with np.load(helper.REF/args.scene/'candidate.npz',allow_pickle=False) as z:base={k:z[k] for k in z.files}
        xyz=base['xyz'];base_ids=base['instance_ids']
    query=FiniteSurfaceQuery(parts['entities'],parts['means'],parts['covariances'],cfg,views=parts['views'])
    t=time.perf_counter();before=query.decode(xyz);fast_seconds=time.perf_counter()-t
    with np.load(source/'local_readout.npz',allow_pickle=False) as z:
        for value,key in zip(before,('entity','score','margin')):
            np.testing.assert_array_equal(value,z[key])
    frozen=helper.read(ROOT/'configs/benchmark/hierarchical_observed_support_cell_gate_v1.json')
    new_cfg=replace(cfg,cell_m=frozen[domain+'_cell_m'],require_observed_cell=True)
    query=FiniteSurfaceQuery(parts['entities'],parts['means'],parts['covariances'],new_cfg,views=parts['views'])
    t=time.perf_counter();local,score,margin=query.decode(xyz);gate_seconds=time.perf_counter()-t
    np.savez_compressed(args.output/'local_readout.npz',entity=local,score=score,margin=margin)
    query.save(args.output/'finite_support.npz')
    if domain=='indoor':
        labels=np.where(local>0,local,base_ids)
        ply['vertex'].data['label']=labels.astype(np.uint16);ply.write(args.output/'candidate.ply')
        post=helper.read(reference/'postprocessed/postprocess.json')
        command=[sys.executable,str(ROOT/'scripts/postprocess-ovi-run.py'),'--surface',str(args.output/'candidate.ply'),
            '--instance-semantics',post['instance_semantics'],'--gt-instance',post['gt_instance'],
            '--output-dir',str(args.output/'postprocessed'),'--device','cpu',
            '--semantic-aggregation-policy',post['semantic_aggregation_policy'],
            '--semantic-text-prompt-policy',post['semantic_text_prompt_policy']]
        with (args.output/'postprocess.log').open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        gt=helper.read(reference/'scene_metrics.json')['inputs']
        command=[sys.executable,str(ROOT/'scripts/evaluate-ovi-scene.py'),'--scene',args.scene,'--seed','0',
            '--gt-instance',gt['gt_instance'],'--gt-semantic',gt['gt_semantic'],
            '--pred-instance',str(args.output/'postprocessed/instance_map_gt.ply'),
            '--pred-semantic',str(args.output/'postprocessed/semantic_map_gt.ply'),
            '--work-dir',str(args.output/'evaluation'),'--output',str(args.output/'scene_metrics.json')]
        with (args.output/'evaluation.log').open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        metrics=helper.read(args.output/'scene_metrics.json')['metrics']
        changed_ids=int(np.count_nonzero(labels!=base_ids));changed_semantics=None
    else:
        from gmmapro.outdoor.field_regions import REGION_BASE
        from gmmapro.outdoor.ellipsoid_instances import merge_instance_cores_by_entity_evidence
        from gmmapro.evaluation.outdoor_candidate import evaluate
        capture=helper.source_task('capture-'+args.scene)
        with np.load(capture/'raw_predictions/gmmap_instance_decode_inputs.npz',allow_pickle=False) as z:core=z['core_ids']
        mapping=helper.read(capture/'startup_resolved_config.json')['evaluation'].get('online_instance_graph',{})
        keys=('minimum_core_support_fraction','minimum_entity_purity','minimum_entity_margin','minimum_cores_per_merge','require_same_semantic_label')
        ids,audit=merge_instance_cores_by_entity_evidence(core,base['labels'],np.where(local<REGION_BASE,local,0),
            return_diagnostics=True,**{k:mapping[k] for k in keys if k in mapping})
        language=compact_language(source/'language_bank.npz',query.entities,args.output/'language_query.npz')
        with np.load(capture/'replay/query_features.npz',allow_pickle=False) as z:text,label_ids=z['features'],z['label_ids']
        labels,confidence,changed_semantics=helper.semantic_competition(local,score,base['labels'],base['confidence'],language,
            text,label_ids,original['semantic'])
        np.savez_compressed(args.output/'candidate.npz',xyz=xyz,labels=labels,confidence=confidence,instance_ids=ids)
        job=helper.read(source/'job.json');job['method']='hierarchical-observed-cell-support-v1'
        atomic_json(args.output/'job.json',job);atomic_json(args.output/'core_merges.json',audit)
        evaluate(args.output/'job.json',Path('/runs/outdoor-baselines-full-v4-20260922/queries')/args.scene,
            args.output/'candidate.npz',args.output/'evaluation',native_instances=True,primary_only=True,
            neighbor_cache=helper.FIELD/'shared-neighbors')
        report=helper.load_script('report-unified-query-development')
        all_metrics,_,_=report.extract(args.output/'evaluation');metrics=all_metrics['all']
        atomic_json(args.output/'ranges.json',all_metrics)
        changed_ids=int(np.count_nonzero(ids!=base_ids))
    atomic_json(args.output/'resolved_config.json',dict(source=original,correction=frozen))
    return dict(scene=args.scene,reference_metrics=meta['result']['reference_metrics'],metrics=metrics,
        patches=len(query.entities),points=len(xyz),planar_patches=int(query.planar.sum()),
        observed_semantic_regions=meta['result']['observed_semantic_regions'],
        observed_support_without_gate=int(np.count_nonzero(before[0])),observed_support_with_gate=int(np.count_nonzero(local)),
        changed_ids=changed_ids,changed_semantic_points=changed_semantics,
        exact_kernel_parity=True,ungated_query_s=fast_seconds,query_s=gate_seconds,
        coarse_reference_policy='unchanged; cell support only replaces well-supported local decisions')


def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True,choices=['office0','kitti360-0000'])
    p.add_argument('--source',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    m=dict(status='running',scene=args.scene,source=str(args.source),gt_used_by_method=False,online_mapping_rerun=False,
        source_receipts={str(p):digest(p) for p in (args.source/'manifest.json',args.source/'finite_support.npz',args.source/'local_readout.npz')},
        code={str(p):digest(p) for p in (Path(__file__).resolve(),ROOT/'src/gmmapro/core/observed_surface.py',
            ROOT/'scripts/run-hierarchical-support-development.py')},failures=[])
    atomic_json(args.output/'manifest.json',m)
    try:
        result=run(args);atomic_json(args.output/'result.json',result)
        m.update(status='complete',result=result);print(result,flush=True)
    except BaseException as error:
        m.update(status='failed',failures=[dict(error=str(error),traceback=traceback.format_exc())]);raise
    finally:atomic_json(args.output/'manifest.json',m)


if __name__=='__main__':main()
