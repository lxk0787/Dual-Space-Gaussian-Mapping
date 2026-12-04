#!/usr/bin/env python3
"""Report a full frozen KITTI-360 drive rerun without changing its evaluator."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,'/data/external/kitti360Scripts')

def read(p):return json.loads(Path(p).read_text())
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x
def write(p,x):Path(p).write_text(json.dumps(clean(x),indent=2,allow_nan=False)+'\n')
def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def record(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return dict(path=str(p),sha256=h.hexdigest())

def metrics(run,kind):
    from kitti360scripts.helpers.labels import name2label
    m=read(run/'scene_metrics.json')['gmmap']
    ev=m['official_eval_by_kind'][kind]
    s=read(ev['semantic_eval']['result']);i=read(ev['instance_eval']['result'])
    cm=np.asarray(s['confMatrix'],float)
    names=[n for n,v in s['classScores'].items() if np.isfinite(v)]
    ids=[name2label[n].trainId for n in names]
    mass=cm[ids].sum(1);tp=cm[ids,ids];ious=np.array([s['classScores'][n] for n in names])
    overlap=np.asarray(i['overlaps']);ap=np.asarray(i['resultApMatrix'])
    ix=np.flatnonzero(np.isclose(overlap,.75))
    return dict(semantic_miou=s['averageScoreClasses'],semantic_category_miou=s['averageScoreCategories'],
        semantic_fmiou=float(np.dot(mass,ious)/mass.sum()),
        semantic_macc=float(np.mean(tp[mass>0]/mass[mass>0])),
        semantic_accuracy=float(tp.sum()/mass.sum()),
        instance_ap=i['averages']['allAp'],instance_ap25=i['averages']['allAp25%'],instance_ap50=i['averages']['allAp50%'],
        instance_ap75=float(np.nanmean(ap[0,:,ix])) if len(ix) else None,
        class_iou=s['classScores'],metric_note='Official confidence-weighted confusion matrix; supplementary f-mIoU/mAcc/OA on evaluated class rows',
        sources=[record(ev[t]['result']) for t in ('semantic_eval','instance_eval')])

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    manifests={k:read(r/'manifest.json') for k,r in [('new',a.run),('old_full',a.reference)]}
    if manifests['new']['selected_frames']!=manifests['old_full']['selected_frames']:raise ValueError('different full selected frames')
    for key in ('eval_k','eval_max_distance_m','instance_decoder','instance_radius_by_label'):
        if manifests['new'][key]!=manifests['old_full'][key]:raise ValueError(f'protocol mismatch {key}')
    result={k:{kind:metrics(r,kind) for kind in ('static','dynamic')} for k,r in [('new',a.run),('old_full',a.reference)]}
    result['selected_frame_count']=len(manifests['new']['selected_frames'])
    result['scene_bootstrap95']=None;result['seed_std']=None
    before=manifests['old_full']['effective_gaussian_semantic_config'];after=manifests['new']['effective_gaussian_semantic_config']
    result['runtime_config_audit']=dict(changed_existing_fields={k:dict(old=before[k],new=after[k]) for k in before if k in after and before[k]!=after[k]},newly_recorded_fields={k:v for k,v in after.items() if k not in before})
    result['provenance']=dict(binding=record(ROOT/'third_party/GMMap/build-cuda/python/gmmap_cpp.cpython-38-x86_64-linux-gnu.so'),
        runner=record(ROOT/'scripts/run-kitti360-semantic-benchmark.py'),report=record(__file__),
        config=record(a.run/'resolved_config.json'),reference_config=record(a.reference/'resolved_config.json'),
        environment_note='Environment snapshot was captured after launch, not before; see /runs/kitti360-v22-full0000-recheck-20260914/environment-after-launch')
    result['note']='One full registered sampled drive, seed 0; cached semantics excludes frontend inference. Not all raw camera frames.'
    write(a.output/'metrics.json',result);write(a.output/'manifest.json',manifests['new']);write(a.output/'resolved_config.json',read(a.run/'resolved_config.json'))
    from gmmapro.evaluation.kitti360 import discover_windows,read_window_points
    helper=load('generate-kitti360-v21-instance-report')
    directory=a.run/'official_predictions/gmmap/instance/static'
    rows={};failures=[];prediction_comparison=[]
    for w in discover_windows(Path('/data/datasets/kitti360'),0,'train'):
        if w.kind!='static':continue
        pred=directory/f'{w.prediction_stem}.npy'
        if not pred.exists():
            failures.append(dict(window=str(w.path),reason='no exported prediction; inspect runner empty-window manifest'));continue
        gt=read_window_points(w.path)
        rows[w.prediction_stem]=helper.diagnostics(gt,helper.mask_ids(directory,w.prediction_stem))
        differences={}
        for task in ('semantic','instance'):
            relative=Path('official_predictions/gmmap')/task/'static'/f'{w.prediction_stem}.npy'
            before=np.load(a.reference/relative,mmap_mode='r');after=np.load(a.run/relative,mmap_mode='r')
            differences[task]=dict(shape_equal=before.shape==after.shape,changed_values=int(np.count_nonzero(before!=after)) if before.shape==after.shape else None)
        prediction_comparison.append(dict(window=w.prediction_stem,comparison=differences))
        if len(rows)%10==0:print('diagnostic windows',len(rows),flush=True)
    write(a.output/'instance_per_window.json',rows)
    result['new']['static']['supplementary_instance_window_macro']={k:float(np.mean([v[k] for v in rows.values()])) for k in ('instance_miou','foreground_unlabeled_fraction','fragmentation_error','merge_error')} if rows else None
    result['window_failures']=failures
    result['full_static_prediction_comparison']=prediction_comparison
    scene=read(a.run/'scene_metrics.json')['gmmap'];summary=read(a.run/'summary.json')
    result['resources']={k:scene.get(k) for k in ('timing_s','mapping_plus_instance_timing_s','end_to_end_timing_s','serialized_bytes','memory_bytes','statistics','official_surface_points','official_predicted_instances')}
    result['resources']['peak_rss_bytes']=summary['peak_rss_kib']*1024
    result['resources']['timing_note']='Cached frontend; end_to_end_timing_s in legacy runner is not total wall nor full network timing.'
    write(a.output/'metrics.json',result)
    write(a.output/'timing_per_frame.json',summary['frames'])
    fig,ax=plt.subplots(figsize=(9,3));ax.plot([r['frame_id'] for r in summary['frames']],[r['gmmap_integration_s'] for r in summary['frames']],linewidth=.7);ax.set_xlabel('frame ID');ax.set_ylabel('GMMap integration seconds');fig.tight_layout();fig.savefig(a.output/'timing.png',dpi=150);plt.close(fig)
    names=list(result['new']['static']['class_iou']);x=np.arange(len(names));fig,ax=plt.subplots(figsize=(12,4))
    for k,offset in [('old_full',-.18),('new',.18)]:ax.bar(x+offset,[result[k]['static']['class_iou'][n] for n in names],.36,label=k)
    ax.set_xticks(x);ax.set_xticklabels(names,rotation=60,ha='right');ax.set_ylabel('official class IoU');ax.legend();fig.tight_layout();fig.savefig(a.output/'class_iou.png',dpi=150);plt.close(fig)
    # Native ellipsoids overview, x-y is KITTI world ground plane.
    ep=a.run/'raw_predictions/gmmap_ellipsoids.npz'
    if ep.exists():
        from matplotlib.patches import Ellipse
        with np.load(ep) as z:
            means=z['means'];covariances=z['covariances'];is_free=z['is_free'].astype(bool)
            fig,axes=plt.subplots(1,2,figsize=(13,5))
            for ax,free in zip(axes,(False,True)):
                idx=np.flatnonzero(is_free==free);sel=idx[np.linspace(0,len(idx)-1,min(1000,len(idx)),dtype=int)]
                for j in sel:
                    vals,vec=np.linalg.eigh(covariances[j,:2,:2]);vals=np.maximum(vals,0);theta=np.degrees(np.arctan2(vec[1,1],vec[0,1]))
                    ax.add_patch(Ellipse(means[j,:2],4*np.sqrt(vals[1]),4*np.sqrt(vals[0]),angle=theta,fill=False,alpha=.3,linewidth=.4))
                ax.autoscale();ax.set_aspect('equal');ax.set_title(('free' if free else 'occupied')+' 2σ, ≤1000 sampled');ax.set_xlabel('world x (m)');ax.set_ylabel('world y (m)')
            fig.tight_layout();fig.savefig(a.output/'occupied_free_ellipsoids.png',dpi=150);plt.close(fig)
            from gmmapro.outdoor.kitti360 import Kitti360Dataset,Kitti360DatasetConfig
            dataset=Kitti360Dataset(Kitti360DatasetConfig(Path('/data/datasets/kitti360'),sequence=0,start=22,end=23))
            center=dataset._world_from_camera[22][:2,3]
            fig,axes=plt.subplots(1,2,figsize=(12,6))
            for ax,free in zip(axes,(False,True)):
                idx=np.flatnonzero((is_free==free)&(np.linalg.norm(means[:,:2]-center,axis=1)<=30))
                sel=idx[np.linspace(0,len(idx)-1,min(1000,len(idx)),dtype=int)]
                for j in sel:
                    vals,vec=np.linalg.eigh(covariances[j,:2,:2]);theta=np.degrees(np.arctan2(vec[1,1],vec[0,1]));vals=np.maximum(vals,0)
                    ax.add_patch(Ellipse(means[j,:2]-center,4*np.sqrt(vals[1]),4*np.sqrt(vals[0]),angle=theta,fill=False,color='tab:blue' if free else 'tab:orange',alpha=.45,linewidth=.55))
                ax.set_xlim(-30,30);ax.set_ylim(-30,30);ax.set_aspect('equal');ax.set_title(('free' if free else 'occupied')+' 2σ near first selected camera');ax.set_xlabel('world x offset (m)');ax.set_ylabel('world y offset (m)')
            fig.tight_layout();fig.savefig(a.output/'occupied_free_first_camera_zoom.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()
