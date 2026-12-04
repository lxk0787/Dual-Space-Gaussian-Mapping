#!/usr/bin/env python3
"""Replay cached region features only and test two-view semantic veto on full queries."""
import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys
import time
import traceback
import numpy as np
from gmmapro.outdoor.field_replay import atomic_json,digest
from gmmapro.outdoor.object_language_bank import TrackLanguageObservation
from gmmapro.outdoor.view_split_language import ViewSplitLanguageBank,ViewSplitConfig,consensus_veto

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('hierarchy_helper',ROOT/'scripts/run-hierarchical-support-development.py')
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
V2=Path('/runs/hierarchical-observed-support-v2-20261009')


def run(a):
    cfg=h.read(a.config);atomic_json(a.output/'resolved_config.json',cfg)
    capture=h.source_task('capture-kitti360-0000')/'replay';manifest=h.read(capture/'manifest.json')
    if manifest['status']!='complete' or manifest.get('gt_used') is not False:raise ValueError('complete non-oracle capture required')
    bank=ViewSplitLanguageBank(ViewSplitConfig(**cfg['view_split']),feature_provenance=manifest['provenance']['feature_provenance'])
    timing=[]
    for index,rec in enumerate(manifest['records']):
        path=capture/rec['file']
        if path.parent!=capture or rec['index']!=index or digest(path)!=rec['sha256']:raise ValueError('capture order/path/hash mismatch')
        with np.load(path,allow_pickle=False) as z:
            if z['index'].item()!=index or z['frame_id'].item()!=rec['frame_id']:raise ValueError('observation identity mismatch')
            ids,features,weights=z['feature_ids'],z['features'],z['feature_weights']
            if not z['feature_fresh'].item() and len(ids):raise ValueError('stale features as new evidence')
            if features.ndim!=2 or len(ids)!=len(features) or weights.shape!=ids.shape:raise ValueError('feature alignment')
            tick=time.perf_counter()
            audit=bank.update(index,z['pose'],[TrackLanguageObservation(int(e),v,float(w)) for e,v,w in zip(ids,features,weights)])
            timing.append(dict(frame=rec['frame_id'],update_s=time.perf_counter()-tick,**audit))
        if (index+1)%200==0:print(dict(frames=index+1,total=len(manifest['records'])),flush=True)
    entities,features,counts=bank.query_arrays()
    np.savez_compressed(a.output/'view_split_query.npz',entity_ids=entities,features=features,counts=counts)
    atomic_json(a.output/'timing.json',timing)
    base_path=h.REF/'kitti360-0000/candidate.npz';v2=V2/'kitti360-both'
    with np.load(base_path) as z:base={k:z[k] for k in z.files}
    with np.load(v2/'candidate.npz') as z:new={k:z[k] for k in z.files}
    with np.load(v2/'local_readout.npz') as z:local=z['entity']
    with np.load(capture/'query_features.npz') as z:text,label_ids=z['features'],z['label_ids']
    np.testing.assert_array_equal(base['xyz'],new['xyz'])
    before=new['labels'].copy();tick=time.perf_counter()
    labels,audit=consensus_veto(local,base['labels'],before,entities,features,text,label_ids,margin=cfg['minimum_cosine_margin'])
    query_s=time.perf_counter()-tick
    np.testing.assert_array_equal(labels[base['labels']==before],base['labels'][base['labels']==before])
    protected=(base['instance_ids']>0)|(new['instance_ids']>0)
    np.testing.assert_array_equal(labels[protected],base['labels'][protected])
    new['labels']=labels;np.savez_compressed(a.output/'candidate.npz',**new)
    job=h.read(v2/'job.json');job['method']='hierarchical-support-v3-view-consensus';atomic_json(a.output/'job.json',job)
    from gmmapro.evaluation.outdoor_candidate import evaluate
    evaluate(a.output/'job.json','/runs/outdoor-baselines-full-v4-20260922/queries/kitti360-0000',
        a.output/'candidate.npz',a.output/'evaluation',native_instances=True,primary_only=True,neighbor_cache=h.FIELD/'shared-neighbors')
    report=h.load_script('report-unified-query-development');metrics,_,_=report.extract(a.output/'evaluation')
    atomic_json(a.output/'ranges.json',metrics)
    return dict(scene='kitti360-0000',frames=len(timing),points=len(labels),metrics=metrics['all'],audit=audit,
        two_stream_entities=len(entities),observed_entities=len(bank.routing),query_s=query_s,
        language_query_bytes=(a.output/'view_split_query.npz').stat().st_size,query_only=True,full_resume_supported=False,
        update_mean_s=float(np.mean([t['update_s'] for t in timing])),update_p95_s=float(np.quantile([t['update_s'] for t in timing],.95)),
        sources={str(p):digest(p) for p in [capture/'manifest.json',capture/'query_features.npz',base_path,v2/'candidate.npz',v2/'local_readout.npz']},
        condition='955 cached feature frames; frozen geometry/instances/query surface; no new frontend inference')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/benchmark/hierarchical_observed_support_dev_v3.json');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',failures=[],seed=0,gt_used_by_method=False,online_mapping_rerun=False,
        config_sha256=digest(a.config),integration_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        code_sha256={str(p):digest(p) for p in [Path(__file__).resolve(),ROOT/'src/gmmapro/outdoor/view_split_language.py',ROOT/'src/gmmapro/outdoor/object_language_bank.py']})
    atomic_json(a.output/'manifest.json',state)
    try:
        result=run(a);atomic_json(a.output/'result.json',result);state.update(status='complete',result=result);print(result,flush=True)
    except BaseException as e:
        state.update(status='failed',failures=[dict(error=str(e),traceback=traceback.format_exc())]);raise
    finally:atomic_json(a.output/'manifest.json',state)


if __name__=='__main__':main()
