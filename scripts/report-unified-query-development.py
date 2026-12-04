#!/usr/bin/env python3
"""Validated per-scene U1/U1b development report; no pooling across protocols."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from gmmapro.evaluation.unification_gate import non_regression_gate,HIGHER,LOWER
from gmmapro.outdoor.field_replay import atomic_json,digest

ROOT=Path(__file__).resolve().parents[1]
CONDITION='native-native-0.5m'
SCENES=('kitti360-0000','semantickitti-0008')


def read(path):return json.loads(Path(path).read_text())


def extract(root):
    manifest=read(root/'manifest.json')
    if manifest['status']!='complete':raise ValueError('incomplete evaluation '+str(root))
    for key in ('aggregate','ap','ap_availability'):
        receipt=manifest[key]
        if digest(receipt['path'])!=receipt['sha256']:raise ValueError('mutated scoring artifact')
    quality=read(root/'aggregate.json')[CONDITION]
    aps=read(root/'ap_aggregate.json')[CONDITION]
    availability=read(root/'ap_availability.json')[CONDITION]
    result={}
    for scope,q in quality.items():
        ap=aps[scope];av=availability[scope]
        classes=[c for c in ap if c!='agnostic' and av[c]['0.5']['gt_count']>0]
        def mean_ap(threshold):
            values=[ap[c][threshold] for c in classes]
            return float(np.mean(values)) if values and all(v is not None for v in values) else None
        result[scope]=dict(instance_miou=q['instance']['miou'],instance_fmiou=q['instance']['f_miou'],
            **{'ap'+s:ap['agnostic'][t] for s,t in [('25','0.25'),('50','0.5'),('75','0.75')]},
            semantic_miou=q['semantic']['miou'],semantic_fmiou=q['semantic']['frequency_weighted_iou'],
            semantic_macc=q['semantic']['mean_accuracy'],semantic_accuracy=q['semantic']['accuracy'],
            semantic_instance_ap25=mean_ap('0.25'),semantic_instance_ap50=mean_ap('0.5'),
            semantic_instance_ap75=mean_ap('0.75'),
            unlabeled=q['diagnostics']['unlabeled_thing_frame_mean'],
            fragment=q['diagnostics']['fragment_error_frame_mean'],merge=q['diagnostics']['merge_error_frame_mean'],
            evaluated_semantic_instance_classes=classes,
            absent_instance_gt_classes=[c for c in ap if c!='agnostic' and c not in classes])
    return result,quality,aps


def cohort_stats(rows):
    # Descriptive scene uncertainty, not seed variance; do not combine protocols.
    stats={}
    for dataset in sorted({r['dataset'] for r in rows}):
        cohort=[r for r in rows if r['dataset']==dataset]
        stats[dataset]={}
        for metric in HIGHER+LOWER:
            values=np.asarray([r['metrics'][metric] for r in cohort],float)
            if not np.isfinite(values).all():continue
            draws=np.random.default_rng(0).choice(values,size=(10000,len(values))).mean(axis=1)
            stats[dataset][metric]=dict(mean=float(values.mean()),scene_std=float(values.std()),
                scene_bootstrap_95ci=np.quantile(draws,[.025,.975]).tolist(),n_scenes=len(values),
                uncertainty_warning='single scene degenerate CI; no generalization inference' if len(values)==1 else 'two development scenes only',
                seed_std=None)
    return stats


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    all_rows=[];gates={};raw={};indoor=[]
    for scene in ('office0','room0'):
        m=read(Path('/runs/unified-u1c-development-20261008')/scene/'manifest.json')
        if m['status']!='complete' or m['result']['changed_raw_labels']!=0:
            raise ValueError('indoor parity not established')
        r=m['result'];metrics=dict(r['published_reference_metrics'])
        for path,expected in r['sources'].items():
            if digest(path)!=expected:raise ValueError('mutated indoor reference '+path)
        aliases={'ap25':'instance_ap25','ap50':'instance_ap50','ap75':'instance_ap75',
            'unlabeled':'foreground_unlabeled_fraction','fragment':'fragmentation_error','merge':'merge_error'}
        metrics.update({a:metrics[b] for a,b in aliases.items()})
        fingerprint=hashlib.sha256(json.dumps(r['sources'],sort_keys=True).encode()).hexdigest()
        indoor.append(dict(dataset='replica',scene=scene,seed=0,status='complete',metrics=metrics,
            protocol_input_sha256=fingerprint,metric_status='inherited only after full-surface exact label parity; semantic pipeline untouched',
            protocol='OVI official instance mP aliases; not outdoor PR-AP',parity_manifest=m))
    for condition,folder in [('U1','unified-u1-development-20261008'),('U1b','unified-u1b-development-20261008'),('U1c','unified-u1c-development-20261008')]:
        references=[];candidates=[]
        for scene in SCENES:
            root=Path('/runs')/folder/scene
            export=read(root/'manifest.json')
            if export['status']!='complete' or digest(root/'candidate.npz')!=export['result']['candidate_surface_sha256']:
                raise ValueError('invalid candidate export')
            reference=Path(export['result']['reference_score'])
            candidate=root/'evaluation'
            ref_manifest=read(reference/'manifest.json');cand_manifest=read(candidate/'manifest.json')
            ref_query=ref_manifest['signature']['queries'];cand_query=cand_manifest['signature']['queries']
            if ref_query!=cand_query:raise ValueError('different query protocol')
            job=read(root/'job.json')
            fingerprint=hashlib.sha256((job['input_hash']+ref_query['sha256']+
                digest(ROOT/'configs/benchmark/outdoor_static_unified_v2.lock.json')+CONDITION).encode()).hexdigest()
            for method,path,collection in [('R',reference,references),(condition,candidate,candidates)]:
                metrics,quality,ap=extract(path)
                row=dict(dataset=job['dataset'],scene=scene,seed=0,status='complete',method=method,
                    protocol_input_sha256=fingerprint,metrics=metrics['all'],ranges=metrics,
                    frames=len(job['query_frames']),source=str(path),protocol=CONDITION,
                    metric_status='rescored full frozen trajectory' if method!='R' else 'frozen reference')
                collection.append(row)
                if method!='R' or not any(r['method']=='R' and r['scene']==scene for r in all_rows):
                    all_rows.append(row)
                raw[condition+'/'+scene+'/'+method]=dict(quality=quality,ap=ap)
        references.extend(dict(r,method='v25') for r in indoor)
        candidates.extend(dict(r,method=condition) for r in indoor)
        keys=[(r['dataset'],r['scene'],r['seed']) for r in references]
        gates[condition]=non_regression_gate(references,candidates,expected_keys=keys)
        gates[condition]['descriptive_candidate_stats']=cohort_stats(candidates)
    atomic_json(args.output/'scene_wise.json',dict(outdoor=all_rows,indoor=indoor))
    atomic_json(args.output/'full_metrics.json',raw)
    atomic_json(args.output/'acceptance.json',gates)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics=['instance_miou','ap25','ap50','ap75','semantic_miou','semantic_fmiou','merge']
    fig,axes=plt.subplots(1,2,figsize=(15,5),layout='constrained')
    for ax,scene in zip(axes,SCENES):
        ref=next(r for r in all_rows if r['scene']==scene and r['method']=='R')
        for i,method in enumerate(['U1','U1b','U1c']):
            row=next(r for r in all_rows if r['scene']==scene and r['method']==method)
            delta=[100*(row['metrics'][m]-ref['metrics'][m]) for m in metrics]
            ax.bar(np.arange(len(metrics))+(i-1)*.25,delta,width=.25,label=method)
        ax.axhline(0,color='black',lw=.8);ax.set_xticks(np.arange(len(metrics)),metrics,rotation=45,ha='right')
        ax.set_title(scene+' full trajectory seed 0');ax.set_ylabel('Change vs R (percentage points)');ax.legend()
    fig.savefig(args.output/'metric_deltas.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    ranges=['0-10m','10-20m','20-40m','40-80m']
    for col,scene in enumerate(SCENES):
        for rowidx,metric in enumerate(['instance_miou','ap50']):
            for method in ['R','U1','U1b','U1c']:
                r=next(r for r in all_rows if r['scene']==scene and r['method']==method)
                axes[rowidx,col].plot(ranges,[r['ranges'][scope][metric] for scope in ranges],marker='o',label=method)
            axes[rowidx,col].set_title(scene+' '+metric);axes[rowidx,col].legend();axes[rowidx,col].grid(alpha=.2)
    fig.savefig(args.output/'distance_bands.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
    from gmmapro.evaluation.outdoor_full import taxonomy
    for ax,scene in zip(axes,SCENES):
        baseline=raw['U1/'+scene+'/R']['quality']['all']['instance_by_class']
        classes=[c for c,r in baseline.items() if r['instance_miou'] is not None]
        names,_,_=taxonomy(scene.split('-')[0])
        for i,method in enumerate(['U1','U1b','U1c']):
            current=raw[method+'/'+scene+'/'+method]['quality']['all']['instance_by_class']
            ax.bar(np.arange(len(classes))+(i-1)*.25,
                [100*(current[c]['instance_miou']-baseline[c]['instance_miou']) for c in classes],
                width=.25,label=method)
        ax.set_xticks(np.arange(len(classes)),[str(names.get(int(c),c)) for c in classes],rotation=45,ha='right')
        ax.axhline(0,color='black',lw=.8);ax.set_ylabel('Instance mIoU change (pp)');ax.set_title(scene);ax.legend()
    fig.savefig(args.output/'per_class_instance_changes.png',dpi=180);plt.close(fig)
    qualitative(args.output)
    print(json.dumps({k:dict(accepted=v['accepted'],errors=v['errors']) for k,v in gates.items()},indent=2))


def qualitative(output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    fig,axes=plt.subplots(6,2,figsize=(12,23),layout='constrained')
    receipts=[]
    folders=['unified-u1-development-20261008','unified-u1b-development-20261008','unified-u1c-development-20261008']
    for col,scene in enumerate(SCENES):
        base=Path('/runs/outdoor-field-v1-full-20260929/attempts')
        paths=[base/('replay-R-'+scene)/'a1/raw_predictions/gmmap.npz']
        paths += [Path('/runs')/folder/scene/'candidate.npz' for folder in folders]
        with np.load(paths[0]) as z:
            xyz=z['xyz'];ref=z['instance_ids']
        spread=np.quantile(xyz,.95,axis=0)-np.quantile(xyz,.05,axis=0)
        dims=np.sort(np.argsort(spread)[-2:])
        projected=xyz[:,dims]
        center=np.median(projected,axis=0)
        selected=np.flatnonzero(np.all(abs(projected-center)<30,axis=1))
        selected=selected[::max(1,int(np.ceil(len(selected)/40000)))]
        for row,(name,path) in enumerate(zip(['R','U1','U1b','U1c'],paths)):
            with np.load(path) as z:ids=z['instance_ids'][selected]
            ax=axes[row,col];colors=plt.get_cmap('tab20')((ids*37%20)/19)
            colors[ids==0]=[.7,.7,.7,1]
            ax.scatter(projected[selected,0],projected[selected,1],c=colors,s=.5,rasterized=True)
            changed=ids!=ref[selected]
            if row and changed.any():
                ax.scatter(projected[selected[changed],0],projected[selected[changed],1],s=10,
                    facecolors='none',edgecolors='red',linewidths=.4,label='ID changed (not GT error)');ax.legend(fontsize=7)
            ax.set_title(scene+' '+name+' instance IDs')
        source=base/('capture-'+scene)/'a1/raw_predictions/gmmap_ellipsoids.npz'
        with np.load(source) as z:
            means=z['means'];cov=z['covariances'];free=z['is_free'].astype(bool)
        crop=np.all(abs(means[:,dims]-center)<30,axis=1)
        drawn=[]
        for row,kind,color in [(4,False,'#1f77b4'),(5,True,'#d88725')]:
            indices=np.flatnonzero(crop&(free==kind))
            indices=indices[::max(1,int(np.ceil(len(indices)/200)))];drawn.append(indices.tolist())
            ax=axes[row,col]
            for i in indices:
                eigen,vectors=np.linalg.eigh(cov[i][np.ix_(dims,dims)]);order=np.argsort(eigen)[::-1]
                eigen=np.maximum(eigen[order],0);vec=vectors[:,order[0]]
                angle=np.degrees(np.arctan2(vec[1],vec[0]))
                ax.add_patch(Ellipse(means[i,dims],4*np.sqrt(eigen[0]),4*np.sqrt(eigen[1]),
                    angle=angle,fill=False,lw=.45,color=color,alpha=.65))
            plane=''.join('xyz'[d] for d in dims).upper()
            ax.set_title(('Free' if kind else 'Occupied')+' geometry: 2-sigma '+plane+' projection')
        for ax in axes[:,col]:
            ax.set_xlim(center[0]-30,center[0]+30);ax.set_ylim(center[1]-30,center[1]+30)
            ax.set_aspect('equal');ax.set_xlabel('world '+'xyz'[dims[0]]+' [m]');ax.set_ylabel('world '+'xyz'[dims[1]]+' [m]')
        receipts.append(dict(scene=scene,projection_axes=dims.tolist(),center=center.tolist(),point_indices_sha256=hashlib.sha256(selected.tobytes()).hexdigest(),
            selection='fixed 60m box about median; two axes with largest 5-95 percentile spread; no GT selection',geometry_source=str(source),
            geometry_sha256=digest(source),occupied_indices=drawn[0],free_indices=drawn[1],axis_inversion=False,
            note='subsampled final maps; maximal-spread world plane is not a camera view or calibrated gravity alignment'))
    fig.savefig(output/'instance_and_ellipsoid_views.png',dpi=150);plt.close(fig)
    atomic_json(output/'visualization_manifest.json',receipts)


if __name__=='__main__':main()
