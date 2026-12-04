#!/usr/bin/env python3
"""Frozen one-indoor/one-outdoor development, no new model or GT fitting.

Indoor uses causal lineage sufficient statistics already stored by v25.
Outdoor consumes every hashed causal capture in order, including residual
region features. Scoring is a separate process/function, after export.
"""
import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np

from gmmapro.core.observed_surface import ObservedSurfaceBank, ObservedSupportConfig, FiniteSurfaceQuery
from gmmapro.outdoor.field_replay import atomic_json,digest

ROOT=Path(__file__).resolve().parents[1]
REF=Path('/runs/unified-u1c-development-20261008')
FIELD=Path('/runs/outdoor-field-v1-full-20260929')


def read(path):return json.loads(Path(path).read_text())


def load_script(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def source_task(task):
    record=read(FIELD/'tasks'/f'{task}.json')
    if record['status']!='complete':raise ValueError('incomplete source '+task)
    return Path(record['output'])


def indoor(config,out):
    from plyfile import PlyData
    from gmmapro.core.gaussian_object_query import from_object_model
    from gmmapro.evaluation.gmm_compression import load_model
    info=read(REF/'office0/manifest.json')['result'];source=Path(info['reference_run'])
    state=source/'serialized_map/lineage_gmm_observation_state.npz'
    resolved=read(source/'config.resolved.yaml') if (source/'config.resolved.yaml').read_text().lstrip().startswith('{') else None
    with np.load(state,allow_pickle=False) as z:
        keys=z['lineage_gmm_model_cell_keys'];mass=z['lineage_gmm_model_cell_counts'].astype(float)
        sums=z['lineage_gmm_model_cell_sums'];outer=z['lineage_gmm_model_cell_outer_sums']
        views=z['lineage_gmm_model_cell_view_counts']
        mapping=dict(zip(map(int,z['lineage_gmm_resolver_labels']),map(int,z['lineage_gmm_resolver_instances'])))
    entities=np.array([mapping.get(int(k),0) for k in keys[:,0]],np.int64)
    cfg=ObservedSupportConfig(**config['indoor']);keep=(entities>0)&(mass>0)&(views>=cfg.minimum_views)
    means=sums[keep]/mass[keep,None];full=np.empty((len(means),3,3));o=outer[keep]/mass[keep,None]
    # The lineage format explicitly stores xx,xy,xz,yy,yz,zz.
    full[:,0,0]=o[:,0];full[:,0,1]=full[:,1,0]=o[:,1];full[:,0,2]=full[:,2,0]=o[:,2]
    full[:,1,1]=o[:,3];full[:,1,2]=full[:,2,1]=o[:,4];full[:,2,2]=o[:,5]
    covariance=full-means[:,:,None]*means[:,None,:]
    eig,axes=np.linalg.eigh((covariance+covariance.transpose(0,2,1))*.5)
    if np.min(eig,initial=0)<-1e-7:raise ValueError('lineage covariance format/PSD mismatch')
    covariance=(axes*np.maximum(eig,0.)[:,None,:])@axes.transpose(0,2,1)
    fine=FiniteSurfaceQuery(entities[keep],means,covariance,cfg,views=views[keep])
    fine.save(out/'finite_support.npz')
    ply=PlyData.read(source/'cropformer_inst/instance_mesh_gmmap_common_surface_200.ply')
    xyz=np.column_stack([ply['vertex'][k] for k in ('x','y','z')])
    started=time.perf_counter();local,score,margin=fine.decode(xyz)
    old=np.asarray(ply['vertex']['label']).copy();labels=np.where(local>0,local,old)
    elapsed=time.perf_counter()-started
    if labels.max(initial=0)>65535:raise ValueError('OVI uint16 ID overflow')
    ply['vertex'].data['label']=labels.astype(np.uint16);ply.write(out/'candidate.ply')
    np.savez_compressed(out/'local_readout.npz',entity=local,score=score,margin=margin)
    post=read(source/'postprocessed/postprocess.json')
    command=[sys.executable,str(ROOT/'scripts/postprocess-ovi-run.py'),'--surface',str(out/'candidate.ply'),
        '--instance-semantics',str(info['frozen_semantic_features']),'--gt-instance',post['gt_instance'],
        '--output-dir',str(out/'postprocessed'),'--device','cpu',
        '--semantic-aggregation-policy',post['semantic_aggregation_policy'],
        '--semantic-text-prompt-policy',post['semantic_text_prompt_policy']]
    # Same fixed text classifier; only text inference may be repeated. No visual inference.
    with (out/'postprocess.log').open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    baseline=read(source/'scene_metrics.json')
    inputs=baseline['inputs']
    command=[sys.executable,str(ROOT/'scripts/evaluate-ovi-scene.py'),'--scene','office0','--seed','0',
        '--gt-instance',inputs['gt_instance'],'--gt-semantic',inputs['gt_semantic'],
        '--pred-instance',str(out/'postprocessed/instance_map_gt.ply'),
        '--pred-semantic',str(out/'postprocessed/semantic_map_gt.ply'),
        '--work-dir',str(out/'evaluation'),'--output',str(out/'scene_metrics.json')]
    with (out/'evaluation.log').open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    return dict(reference_run=str(source),source_sha256={str(p):digest(p) for p in (state,Path(info['frozen_semantic_features']))},
        points=len(xyz),patches=len(fine.entities),planar_patches=int(fine.planar.sum()),changed_ids=int(np.sum(labels!=old)),
        query_s=elapsed,observed_semantic_regions=0,view_counts='selected frames from frozen lineage, not independent pose counts',
        reference_metrics=baseline['metrics'],metrics=read(out/'scene_metrics.json')['metrics'])


def semantic_competition(local, score, base_labels, base_confidence, bank, text, label_ids, settings):
    labels=base_labels.copy(); confidence=base_confidence.copy()
    vectors={int(r['track_id']):np.asarray(r['prototype'],float) for r in bank.records(stable_only=True)}
    text=np.asarray(text,float);text/=np.maximum(np.linalg.norm(text,axis=1,keepdims=True),1e-12)
    label_ids=np.asarray(label_ids);lookup={int(k):i for i,k in enumerate(label_ids)}
    changed=0
    # Regions absent from the original thing tracker are valid language carriers.
    # Never infer object identity from the chosen class; IDs remain unchanged.
    for entity in sorted(set(map(int,np.unique(local)))-{0}):
        if entity not in vectors:continue
        feature=vectors[entity];feature/=max(np.linalg.norm(feature),1e-12)
        cosine=text@feature;winner=int(np.argmax(cosine));label=int(label_ids[winner])
        rows=np.flatnonzero((local==entity)&(base_confidence<settings['maximum_base_confidence']))
        if not len(rows):continue
        old=np.array([cosine[lookup[int(k)]] if int(k) in lookup else -1. for k in base_labels[rows]])
        rows=rows[cosine[winner]-old>=settings['minimum_cosine_margin']]
        labels[rows]=label
        # Preserve original confidence: do not invent calibration between the
        # baseline hybrid score and an unrelated cosine/softmax temperature.
        changed+=len(rows)
    return labels,confidence,changed


def outdoor(config,out,support_cache=None):
    from gmmapro.outdoor.field_replay import ReplayReader
    from gmmapro.outdoor.field_evidence import FieldConfig
    from gmmapro.outdoor.observation_consistency import ObservationConsistency
    from gmmapro.outdoor.object_language_bank import TrackLanguageBank,TrackLanguageObservation
    from gmmapro.outdoor.field_regions import REGION_BASE
    from gmmapro.outdoor.ellipsoid_instances import merge_instance_cores_by_entity_evidence
    from gmmapro.evaluation.outdoor_candidate import evaluate
    scene='kitti360-0000';capture=source_task('capture-'+scene)
    replay=ReplayReader(capture/'replay');provenance=replay.manifest['provenance']
    if not provenance.get('capture_regions'):raise ValueError('residual feature capture missing')
    bank=ObservedSurfaceBank(ObservedSupportConfig(**config['outdoor']))
    language=TrackLanguageBank(feature_provenance=provenance['feature_provenance'])
    consistency=ObservationConsistency(FieldConfig(**config['consistency']))
    timing=[];started=time.perf_counter();cache_receipt=None
    if support_cache is None:
        for obs,snapshot,lineage in replay:
            tick=time.perf_counter()
            weights,statistics=consistency.observe(obs,snapshot,lineage,obs.native_components,obs.entities)
            weights*=np.where(obs.boundary,.5,1.)
            bank.update(obs.index,obs.points,obs.entities,weights=weights)
            language.update_frame(obs.index,[TrackLanguageObservation(int(e),v,float(w))
                for e,v,w in zip(obs.feature_ids,obs.features,obs.feature_weights)])
            timing.append(dict(frame=obs.frame_id,update_s=time.perf_counter()-tick,cells=len(bank.cells),**statistics))
            if (obs.index+1)%100==0:
                atomic_json(out/'progress.json',dict(frames=obs.index+1,total=len(replay.manifest['records']),cells=len(bank.cells)))
                print(json.dumps(dict(frames=obs.index+1,cells=len(bank.cells))),flush=True)
        fine=bank.query_index()
    else:
        cached=read(support_cache/'resolved_config.json');manifest=read(support_cache/'manifest.json')
        if manifest['scene']!=scene or any(cached[k]!=config[k] for k in ('outdoor','consistency')):
            raise ValueError('incompatible support cache')
        for key in ('src/gmmapro/core/observed_surface.py','src/gmmapro/core/conditional_depth.py',
                    'src/gmmapro/outdoor/observation_consistency.py'):
            if manifest['source_sha256'][key]!=digest(ROOT/key):raise ValueError('support builder source changed')
        timing=read(support_cache/'timing.json')
        if [r['frame'] for r in timing]!=[r['frame_id'] for r in replay.manifest['records']]:
            raise ValueError('incomplete support cache frame sequence')
        with np.load(support_cache/'finite_support.npz',allow_pickle=False) as z:
            fine=FiniteSurfaceQuery(z['entities'],z['means'],z['covariances'],bank.config,views=z['views'])
        language=TrackLanguageBank.load(support_cache/'language_bank.npz')
        cache_receipt={str(p):digest(p) for p in (support_cache/'manifest.json',support_cache/'finite_support.npz',
            support_cache/'language_bank.npz',support_cache/'timing.json')}
        atomic_json(out/'cache_receipt.json',cache_receipt)
    fine.save(out/'finite_support.npz');language.save(out/'language_bank.npz')
    atomic_json(out/'timing.json',timing)
    replay_s=time.perf_counter()-started
    with np.load(REF/scene/'candidate.npz',allow_pickle=False) as z:base={k:z[k] for k in z.files}
    with np.load(capture/'raw_predictions/gmmap_instance_decode_inputs.npz',allow_pickle=False) as z:core=z['core_ids']
    started=time.perf_counter();local,score,margin=fine.decode(base['xyz']);query_s=time.perf_counter()-started
    np.savez_compressed(out/'local_readout.npz',entity=local,score=score,margin=margin)
    # Frozen core merger: local observed track support replaces only the source
    # of core evidence. Residual region IDs cannot become thing instances.
    mapping=read(capture/'startup_resolved_config.json')['evaluation'].get('online_instance_graph',{})
    keys=('minimum_core_support_fraction','minimum_entity_purity','minimum_entity_margin','minimum_cores_per_merge','require_same_semantic_label')
    ids,audit=merge_instance_cores_by_entity_evidence(core,base['labels'],np.where(local<REGION_BASE,local,0),
        return_diagnostics=True,**{k:mapping[k] for k in keys if k in mapping})
    atomic_json(out/'core_merges.json',audit)
    with np.load(capture/'replay/query_features.npz',allow_pickle=False) as z:
        text=z['features'];label_ids=z['label_ids']
    labels,confidence,changed=semantic_competition(local,score,base['labels'],base['confidence'],language,text,label_ids,config['semantic'])
    candidate=out/'candidate.npz';np.savez_compressed(candidate,xyz=base['xyz'],labels=labels,confidence=confidence,instance_ids=ids)
    job=read(source_task('score-R-'+scene)/'job.json');job['method']='hierarchical-observed-support-v1'
    atomic_json(out/'job.json',job)
    evaluate(out/'job.json',Path('/runs/outdoor-baselines-full-v4-20260922/queries')/scene,candidate,out/'evaluation',
        native_instances=True,primary_only=True,neighbor_cache=FIELD/'shared-neighbors')
    report=load_script('report-unified-query-development')
    metrics,_,_=report.extract(out/'evaluation');reference,_,_=report.extract(REF/scene/'evaluation')
    atomic_json(out/'ranges.json',dict(reference=reference,candidate=metrics))
    return dict(frames=len(timing),points=len(base['xyz']),patches=len(fine.entities),planar_patches=int(fine.planar.sum()),
        source_sha256={str(p):digest(p) for p in (capture/'replay/manifest.json',capture/'replay/query_features.npz',REF/scene/'candidate.npz')},
        query_s=query_s,replay_or_cache_load_s=replay_s,support_cache=cache_receipt,
        changed_ids=int(np.sum(ids!=base['instance_ids'])),changed_semantic_points=changed,
        observed_semantic_regions=int(np.sum(np.unique(fine.entities)>=REGION_BASE)),
        reference_metrics=reference['all'],metrics=metrics['all'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',choices=['office0','kitti360-0000'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--support-cache',type=Path,help='reuse complete hashed support build after export/scoring failure')
    p.add_argument('--config',type=Path,default=ROOT/'configs/benchmark/hierarchical_observed_support_dev_v1.json')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    config=read(args.config);atomic_json(args.output/'resolved_config.json',config)
    state=dict(status='running',scene=args.scene,seed=0,gt_used_by_method=False,online_mapping_rerun=False,
        condition=config['condition'],failures=[],config_sha256=digest(args.config),
        integration_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        upstream={name:subprocess.check_output(['git','-C',str(ROOT/'third_party'/name),'rev-parse','HEAD'],text=True).strip() for name in ('GMMap','OVI-MAP')},
        source_sha256={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__).resolve(),
            ROOT/'src/gmmapro/core/observed_surface.py',ROOT/'src/gmmapro/core/conditional_depth.py',
            ROOT/'src/gmmapro/outdoor/observation_consistency.py']})
    atomic_json(args.output/'manifest.json',state);start=time.perf_counter()
    try:
        result=indoor(config,args.output) if args.scene=='office0' else outdoor(config,args.output,args.support_cache)
        state.update(status='complete',result=result,elapsed_s=time.perf_counter()-start,
            serialized_layer_bytes={p.name:p.stat().st_size for p in args.output.glob('*.npz')})
        atomic_json(args.output/'result.json',result)
        print(json.dumps(result,sort_keys=True),flush=True)
    except BaseException as error:
        state.update(status='failed',failures=[dict(error=str(error),traceback=traceback.format_exc())]);raise
    finally:atomic_json(args.output/'manifest.json',state)


if __name__=='__main__':main()
