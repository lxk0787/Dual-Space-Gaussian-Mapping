#!/usr/bin/env python3
"""Fixed two-scene development, reusing hashed observations/models, not GT fitting."""
import argparse
from dataclasses import asdict,replace
import importlib.util
from pathlib import Path
import subprocess
import sys
import time
import traceback
import numpy as np
from gmmapro.core.observed_surface import FiniteSurfaceQuery,ObservedSupportConfig
from gmmapro.core.ownership_semantics import residual_semantic_competition
from gmmapro.outdoor.field_replay import atomic_json,digest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('hierarchy_helper',ROOT/'scripts/run-hierarchical-support-development.py')
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
PREVIOUS=Path('/runs/hierarchical-observed-support-dev-20261009')


def run(a):
    config=h.read(a.config);domain='indoor' if a.scene=='office0' else 'outdoor'
    source=PREVIOUS/('office0-a1' if domain=='indoor' else 'kitti360-0000-a3')
    if h.read(source/'manifest.json')['status']!='complete':raise ValueError('incomplete source')
    old=h.read(source/'resolved_config.json')[domain]
    cfg=replace(ObservedSupportConfig(**old),cell_m=.04 if domain=='indoor' else .5,
        require_observed_cell=True,candidate_policy=config['candidate_policy'] if a.factor!='guard-only' else 'radius_knn',
        receipt_storage=config['receipt_storage'])
    atomic_json(a.output/'resolved_config.json',dict(development=config,support=asdict(cfg),factor=a.factor))
    receipts=[source/'manifest.json',source/'finite_support.npz']
    with np.load(source/'finite_support.npz',allow_pickle=False) as z:
        parts={k:z[k] for k in z.files}
    query=FiniteSurfaceQuery(parts['entities'],parts['means'],parts['covariances'],cfg,views=parts['views'])
    if domain=='indoor':
        from plyfile import PlyData
        reference=Path(h.read(source/'result.json')['reference_run'])
        input_surface=reference/'cropformer_inst/instance_mesh_gmmap_common_surface_200.ply'
        ply=PlyData.read(input_surface)
        xyz=np.column_stack([ply['vertex'][k] for k in ('x','y','z')]);base_ids=np.asarray(ply['vertex']['label']).copy()
        receipts.append(input_surface)
    else:
        receipts.append(h.REF/a.scene/'candidate.npz')
        with np.load(receipts[-1],allow_pickle=False) as z:base={k:z[k] for k in z.files}
        xyz=base['xyz'];base_ids=base['instance_ids']
    tick=time.perf_counter();local,score,margin=query.decode(xyz);seconds=time.perf_counter()-tick
    np.savez_compressed(a.output/'local_readout.npz',entity=local,score=score,margin=margin)
    query.save(a.output/'finite_support.npz')
    if domain=='indoor':
        labels=np.where(local>0,local,base_ids)
        if labels.max(initial=0)>65535:raise ValueError('instance ID overflow')
        ply['vertex'].data['label']=labels.astype(np.uint16);ply.write(a.output/'candidate.ply')
        post=h.read(reference/'postprocessed/postprocess.json');receipts.append(Path(post['instance_semantics']))
        command=[sys.executable,str(ROOT/'scripts/postprocess-ovi-run.py'),'--surface',str(a.output/'candidate.ply'),
            '--instance-semantics',post['instance_semantics'],'--gt-instance',post['gt_instance'],
            '--output-dir',str(a.output/'postprocessed'),'--device','cpu',
            '--semantic-aggregation-policy',post['semantic_aggregation_policy'],
            '--semantic-text-prompt-policy',post['semantic_text_prompt_policy']]
        with (a.output/'postprocess.log').open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        gt=h.read(reference/'scene_metrics.json')['inputs']
        command=[sys.executable,str(ROOT/'scripts/evaluate-ovi-scene.py'),'--scene',a.scene,'--seed','0',
            '--gt-instance',gt['gt_instance'],'--gt-semantic',gt['gt_semantic'],
            '--pred-instance',str(a.output/'postprocessed/instance_map_gt.ply'),
            '--pred-semantic',str(a.output/'postprocessed/semantic_map_gt.ply'),
            '--work-dir',str(a.output/'evaluation'),'--output',str(a.output/'scene_metrics.json')]
        with (a.output/'evaluation.log').open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        metrics=h.read(a.output/'scene_metrics.json')['metrics'];changed=int(np.count_nonzero(labels!=base_ids));semantic_audit=None
    else:
        from gmmapro.outdoor.field_regions import REGION_BASE
        from gmmapro.outdoor.ellipsoid_instances import merge_instance_cores_by_entity_evidence
        from gmmapro.evaluation.outdoor_candidate import evaluate
        capture=h.source_task('capture-'+a.scene)
        cores=capture/'raw_predictions/gmmap_instance_decode_inputs.npz';receipts.append(cores)
        with np.load(cores,allow_pickle=False) as z:core=z['core_ids']
        mapping=h.read(capture/'startup_resolved_config.json')['evaluation'].get('online_instance_graph',{})
        keys=('minimum_core_support_fraction','minimum_entity_purity','minimum_entity_margin','minimum_cores_per_merge','require_same_semantic_label')
        ids,merge=merge_instance_cores_by_entity_evidence(core,base['labels'],np.where(local<REGION_BASE,local,0),
            return_diagnostics=True,**{k:mapping[k] for k in keys if k in mapping})
        language=PREVIOUS/'kitti360-0000-cell/language_query.npz';textfile=capture/'replay/query_features.npz'
        receipts.extend([language,textfile])
        with np.load(language,allow_pickle=False) as z:entities,features=z['entity_ids'],z['features']
        with np.load(textfile,allow_pickle=False) as z:text,label_ids=z['features'],z['label_ids']
        if a.factor=='query-only':
            labels,confidence=base['labels'],base['confidence'];semantic_audit=dict(changed_points=0,policy='frozen semantics')
        else:
            labels,confidence,semantic_audit=residual_semantic_competition(local,base['labels'],base['confidence'],
                np.maximum(base_ids,ids),entities,features,text,label_ids,
                maximum_base_confidence=config['maximum_base_confidence'],minimum_cosine_margin=config['minimum_cosine_margin'])
        np.savez_compressed(a.output/'candidate.npz',xyz=xyz,labels=labels,confidence=confidence,instance_ids=ids)
        job=h.read(source/'job.json');job['method']='hierarchical-support-v2-'+a.factor
        atomic_json(a.output/'job.json',job);atomic_json(a.output/'core_merges.json',merge)
        evaluate(a.output/'job.json',Path('/runs/outdoor-baselines-full-v4-20260922/queries')/a.scene,
            a.output/'candidate.npz',a.output/'evaluation',native_instances=True,primary_only=True,neighbor_cache=h.FIELD/'shared-neighbors')
        report=h.load_script('report-unified-query-development');ranges,_,_=report.extract(a.output/'evaluation')
        atomic_json(a.output/'ranges.json',ranges);metrics=ranges['all'];changed=int(np.count_nonzero(ids!=base_ids))
    return dict(scene=a.scene,factor=a.factor,metrics=metrics,points=len(xyz),patches=len(parts['entities']),
        query_s=seconds,eligible_points=int(np.count_nonzero(local)),changed_ids=changed,semantic_audit=semantic_audit,
        sources={str(p):digest(p) for p in receipts},surface_fit_unchanged=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True,choices=['office0','kitti360-0000'])
    p.add_argument('--factor',choices=['both','guard-only','query-only'],default='both')
    p.add_argument('--config',type=Path,default=ROOT/'configs/benchmark/hierarchical_observed_support_dev_v2.json')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',scene=a.scene,seed=0,failures=[],gt_used_by_method=False,online_mapping_rerun=False,
        config_sha256=digest(a.config),integration_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source_sha256={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__).resolve(),ROOT/'src/gmmapro/core/observed_surface.py',ROOT/'src/gmmapro/core/ownership_semantics.py']})
    atomic_json(a.output/'manifest.json',state)
    try:
        result=run(a);atomic_json(a.output/'result.json',result);state.update(status='complete',result=result)
        print(result,flush=True)
    except BaseException as error:
        state.update(status='failed',failures=[dict(error=str(error),traceback=traceback.format_exc())]);raise
    finally:atomic_json(a.output/'manifest.json',state)


if __name__=='__main__':main()
