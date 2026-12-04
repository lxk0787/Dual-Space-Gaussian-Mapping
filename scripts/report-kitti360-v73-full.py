#!/usr/bin/env python3
"""Validate and report the frozen full v73/control official KITTI comparison."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]

def read(p):return json.loads(p.read_text())
def load(name):
    s=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    helper=load('report-kitti360-full-recheck');diag=load('generate-kitti360-v21-instance-report')
    write=helper.write
    ref=Path('/runs/kitti360-v22-full0000-recheck-20260914/seq0000/seed-0')
    prior=read(ref/'manifest.json')
    runs={k:a.root/k for k in ('control','consensus')}
    manifests={k:read(r/'manifest.json') for k,r in runs.items()}
    for k,m in manifests.items():
        if m['status']!='complete':
            recovery=read(runs[k]/'evaluation_recovery.json')
            if recovery['status']!='complete' or recovery['verified_integrated_frames']!=len(prior['selected_frames']):raise ValueError('incomplete recovery')
            from gmmapro.outdoor.object_language_bank import TrackLanguageBank
            bank_path=runs[k]/'object_language_bank.npz'
            bank=TrackLanguageBank.load(bank_path).statistics();bank['serialized_bytes']=bank_path.stat().st_size
            files={f.name:f.stat().st_size for f in (runs[k]/k).iterdir() if f.is_file()}
            with np.load(runs[k]/f'{k}_ellipsoids.npz') as z:
                free=z['is_free'].astype(bool);stats=dict(occupied_components=int((~free).sum()),free_components=int(free.sum()))
            m=dict(m,status='complete_evaluation_recovered',recovery=recovery,
                original_manifest_not_modified=True,official_evaluation=recovery['official_evaluation'],
                object_language_bank=bank,maps={k:dict(serialized=dict(files,total_serialized=sum(files.values())),
                    statistics=stats,identity_graph={'unavailable':'in-memory graph diagnostics were not saved after JSON failure'})})
            manifests[k]=m
        if m['status'] not in ('complete','complete_evaluation_recovered') or m['failures']:raise ValueError(f'{k} failed/incomplete')
        if m['selected_frames']!=prior['selected_frames']:raise ValueError('frame mismatch')
        ev=m['official_evaluation']
        if ev['windows']!=prior['official_eval_windows']:raise ValueError('window mismatch')
        for key in ('eval_k','eval_max_distance_m'):
            if ev[key]!=prior[key]:raise ValueError('protocol mismatch')
    for x,y in zip(manifests['control']['frames'],manifests['consensus']['frames']):
        for key in ('frame_id','cache','proposals','rgb_sha','depth_sha','pose_sha'):
            if x[key]!=y[key]:raise ValueError(f'paired evidence mismatch {key}')
    # Geometry exactness is measured, not assumed for semantic/support effects.
    with np.load(runs['control']/'control_ellipsoids.npz') as x,np.load(runs['consensus']/'consensus_ellipsoids.npz') as y:
        geometry={key:np.array_equal(x[key],y[key]) for key in ('means','covariances','is_free')}
        for z in (x,y):assert not np.count_nonzero(z['semantic_labels'][z['is_free'].astype(bool)])
    a.output.mkdir(parents=True,exist_ok=True)
    result=dict(runs={k:str(v) for k,v in runs.items()},frames=len(prior['selected_frames']),geometry_exact=geometry,
        scene_bootstrap95=None,seed_std=None,
        limitations='One development drive, seed 0. NARADIO cache reused. v22 lacks v73 native fix/graph/B16 bank: only control-v73 isolates consensus.')
    result['metrics']={k:{kind:helper.metrics(r,kind) for kind in ('static','dynamic')} for k,r in dict(v22=ref,**runs).items()}
    from gmmapro.evaluation.kitti360 import discover_windows,read_window_points
    per_window={k:{} for k in runs}
    for w in discover_windows(Path('/data/datasets/kitti360'),0,'train'):
        if w.kind!='static':continue
        gt=read_window_points(w.path)
        for k,r in runs.items():
            directory=r/'official_predictions/gmmap/instance/static'
            per_window[k][w.prediction_stem]=diag.diagnostics(gt,diag.mask_ids(directory,w.prediction_stem))
    result['resources']={}
    for k,m in manifests.items():
        rows=per_window[k]
        result['metrics'][k]['static']['instance_window_macro']={key:float(np.mean([v[key] for v in rows.values()])) for key in ('instance_miou','foreground_unlabeled_fraction','fragmentation_error','merge_error')}
        time=np.array([f[k+'_mapping_s'] for f in m['frames']]);enc=np.array([f['frontend_s'] for f in m['frames']])
        result['resources'][k]=dict(mapping_graph_s=dict(mean=time.mean(),p50=np.median(time),p95=np.percentile(time,95)),
            timing_records=len(m['frames']),missing_timing_records=len(m['selected_frames'])-len(m['frames']),
            supplemental_encoder_s=dict(mean=enc.mean(),p50=np.median(enc),p95=np.percentile(enc,95)),
            map_bytes=m['maps'][k]['serialized'],object_bank=m['object_language_bank'],
            total_map_plus_bank_bytes=m['maps'][k]['serialized']['total_serialized']+m['object_language_bank']['serialized_bytes'],
            serialization_limitation='Map plus language-bank subtotal only. Tracker/identity-graph rollback state is not exported by this gate; not a full resumable-state byte count.',
            gaussian_statistics=m['maps'][k]['statistics'],identity_graph=m['maps'][k]['identity_graph'],
            peak_rss_bytes=m.get('peak_rss_bytes'),peak_torch_reserved_bytes=m.get('peak_torch_reserved_bytes'),
            timing_scope='mapping+graph excludes tracker, bank, old frontend, IO, export and evaluation; not end-to-end FPS',
            consensus_proposed_changed_image_pixels=sum(f['consensus']['changed_pixels'] for f in m['frames']),
            consensus_applied_changed_image_pixels=sum(f['consensus']['changed_pixels'] for f in m['frames']) if k=='consensus' else 0)
        write(a.output/f'{k}_manifest.json',m);write(a.output/f'{k}_resolved_config.json',read(runs[k]/'resolved_config.json'))
    result['paired_delta']={metric:result['metrics']['consensus']['static'][metric]-result['metrics']['control']['static'][metric]
        for metric in ('semantic_miou','semantic_fmiou','semantic_macc','semantic_accuracy','instance_ap25','instance_ap50','instance_ap75','instance_ap')}
    write(a.output/'metrics.json',result);write(a.output/'instance_per_window.json',per_window)
    fig,ax=plt.subplots(figsize=(10,3))
    for k,m in manifests.items():ax.plot([f['frame_id'] for f in m['frames']],[f[k+'_mapping_s'] for f in m['frames']],label=k,linewidth=.6)
    ax.set_xlabel('frame ID');ax.set_ylabel('map + graph seconds');ax.legend();fig.tight_layout();fig.savefig(a.output/'timing.png',dpi=150);plt.close(fig)
    names=list(result['metrics']['v22']['static']['class_iou']);x=np.arange(len(names));fig,ax=plt.subplots(figsize=(13,4))
    for k,offset in [('v22',-.25),('control',0),('consensus',.25)]:ax.bar(x+offset,[result['metrics'][k]['static']['class_iou'][n] for n in names],.25,label=k)
    ax.set_xticks(x);ax.set_xticklabels(names,rotation=60,ha='right');ax.set_ylabel('official semantic IoU');ax.legend();fig.tight_layout();fig.savefig(a.output/'class_iou.png',dpi=150);plt.close(fig)
    # Keep a reproducible fixed camera close-up rather than choosing by metric.
    from gmmapro.outdoor.kitti360 import Kitti360Dataset,Kitti360DatasetConfig
    from matplotlib.patches import Ellipse
    data=Kitti360Dataset(Kitti360DatasetConfig(Path('/data/datasets/kitti360'),sequence=0,start=22,end=23));center=data._world_from_camera[22][:2,3]
    fig,axes=plt.subplots(2,2,figsize=(12,12))
    for row,k in enumerate(('control','consensus')):
        with np.load(runs[k]/f'{k}_ellipsoids.npz') as z:means=z['means'];cov=z['covariances'];free=z['is_free'].astype(bool)
        for col,kind in enumerate((False,True)):
            ax=axes[row,col];eligible=np.flatnonzero((free==kind)&(np.linalg.norm(means[:,:2]-center,axis=1)<=30))
            selected=eligible[np.linspace(0,len(eligible)-1,min(len(eligible),1000),dtype=int)]
            for i in selected:
                val,vec=np.linalg.eigh(cov[i,:2,:2]);val=np.maximum(val,0);angle=np.degrees(np.arctan2(vec[1,1],vec[0,1]))
                ax.add_patch(Ellipse(means[i,:2]-center,4*np.sqrt(val[1]),4*np.sqrt(val[0]),angle=angle,fill=False,linewidth=.5,alpha=.4,color='tab:blue' if kind else 'tab:orange'))
            ax.set_xlim(-30,30);ax.set_ylim(-30,30);ax.set_aspect('equal');ax.set_title(k+(' free' if kind else ' occupied')+' 2σ ≤1000 sampled');ax.set_xlabel('world x offset (m)');ax.set_ylabel('world y offset (m)')
    fig.tight_layout();fig.savefig(a.output/'occupied_free_first_camera.png',dpi=150);plt.close(fig)

if __name__=='__main__':main()
