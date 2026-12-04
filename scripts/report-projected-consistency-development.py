#!/usr/bin/env python3
"""Validate frozen two-scene evidence-weighting runs and report all outcomes."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
from gmmapro.outdoor.field_replay import atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]
SCENES = ('kitti360-0000', 'semantickitti-0008')
METRICS = ('instance_miou','instance_fmiou','ap25','ap50','ap75','semantic_miou',
    'semantic_fmiou','semantic_macc','semantic_accuracy','semantic_instance_ap25',
    'semantic_instance_ap50','semantic_instance_ap75','unlabeled','fragment','merge')


def read(path): return json.loads(Path(path).read_text())


def distribution(values):
    a=np.asarray(values,float)
    return dict(mean=float(a.mean()),p50=float(np.quantile(a,.5)),p95=float(np.quantile(a,.95)),
                maximum=float(a.max()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--smoke',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--failed-attempt',type=Path,action='append',default=[])
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('u1_report',ROOT/'scripts/report-unified-query-development.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    rows=[];evidence={};all_timing={}
    smoke=read(args.smoke/'smoke.json')
    if smoke['status']!='complete':raise ValueError('paired smoke gate incomplete')
    for scene in SCENES:
        root=args.runs/scene;manifest=read(root/'manifest.json')
        if manifest['status']!='complete':raise ValueError('incomplete full run '+scene)
        candidate=root/'candidate'
        cm=read(candidate/'manifest.json')
        if cm['status']!='complete' or digest(candidate/'raw_predictions/gmmap.npz')!=cm['surface_sha256']:
            raise ValueError('unvalidated raw predictions')
        base=Path('/runs/unified-u1c-development-20261008')/scene
        before,baseline_quality,baseline_ap=helper.extract(base/'evaluation')
        after,quality,ap=helper.extract(root/'evaluation')
        bm=read(base/'evaluation/manifest.json');em=read(root/'evaluation/manifest.json')
        if bm['signature']['queries']!=em['signature']['queries']:
            raise ValueError('different frozen evaluation query inputs')
        timing=read(candidate/'frame_timing.json');all_timing[scene]=timing
        if len(timing)!=cm['frames']:raise ValueError('incomplete frame timings')
        row=dict(scene=scene,seed=0,frames=cm['frames'],protocol='native-native-0.5m',
            baseline=before,candidate=after,
            delta={scope:{m:after[scope][m]-before[scope][m] if before[scope][m] is not None and after[scope][m] is not None else None
                          for m in METRICS} for scope in after},
            timing={k:distribution([t[k] for t in timing]) for k in ('update_s','support_query_s','consistency_s')},
            matched_patches=sum(t['consistency_matched'] for t in timing),
            weighted_observed_points=sum(t['consistency_weighted'] for t in timing),
            final_history_patches=timing[-1]['consistency_history_patches'],
            serialization=dict(field_checkpoint_bytes=sum(f.stat().st_size for f in (candidate/'field_map').rglob('*') if f.is_file()),
                frozen_native_bundle_bytes=sum(f.stat().st_size for f in (Path(manifest['reference'])/'maps/gmmap').rglob('*') if f.is_file()),
                scope='actual saved field checkpoint plus frozen native bundle; includes resume/query duplication, excludes replay and raw predictions'),
            source=str(root),baseline_source=str(base),
            validity='full causal evidence replay; frozen geometry/frontend/semantic features, not a fresh end-to-end run')
        # Same query packet and point count are mandatory. Semantic export must
        # not quietly become a new frontend in this evidence-only experiment.
        with np.load(base/'candidate.npz',allow_pickle=False) as a, np.load(candidate/'raw_predictions/gmmap.npz',allow_pickle=False) as b:
            row['surface_xyz_equal']=bool(np.array_equal(a['xyz'],b['xyz']))
            row['surface_semantic_equal']=bool(np.array_equal(a['labels'],b['labels']))
            if not row['surface_xyz_equal'] or not row['surface_semantic_equal']:
                raise ValueError('geometry or semantic intervention beyond candidate scope')
            row['changed_surface_instances']=int(np.count_nonzero(a['instance_ids']!=b['instance_ids']))
            row['published_instance_ids']=int(len(np.unique(b['instance_ids'][b['instance_ids']>0])))
            row['published_surface_points']=int(len(b['xyz']))
            changed=a['instance_ids']!=b['instance_ids']
            pairs,counts=np.unique(np.column_stack((a['instance_ids'][changed],b['instance_ids'][changed])),axis=0,return_counts=True)
            row['largest_changed_id_pairs']=[dict(before=int(pairs[i,0]),after=int(pairs[i,1]),points=int(counts[i]))
                for i in np.argsort(-counts,kind='stable')[:20]]
            labels,counts=np.unique(b['labels'][changed],return_counts=True)
            row['changed_points_by_predicted_class']={str(int(k)):int(v) for k,v in zip(labels,counts)}
        with np.load(Path(manifest['reference'])/'raw_predictions/gmmap_ellipsoids.npz',allow_pickle=False) as z:
            free=z['is_free']
            row['geometry_counts']=dict(published_occupied=int(np.count_nonzero(~free)),published_free=int(np.count_nonzero(free)),
                nonzero_free_semantic_labels=int(np.count_nonzero(z['semantic_labels'][free])))
            if row['geometry_counts']['nonzero_free_semantic_labels']:
                raise ValueError('free Gaussian semantic-label contamination')
        with np.load(candidate/'field_map/field_geometry.npz',allow_pickle=False) as z:
            row['geometry_counts']['field_snapshot_occupied']=len(z['ids'])
        row['nonregression']={m:row['delta']['all'][m]>=-1e-12 for m in ('instance_miou','ap25','ap50')}
        row['serialization']['combined_actual_bytes']=row['serialization']['field_checkpoint_bytes']+row['serialization']['frozen_native_bundle_bytes']
        row['nonregression'].update({m:row['delta']['all'][m]<=1e-12 for m in ('merge','fragment','unlabeled')})
        rows.append(row);evidence[scene]=dict(manifest=manifest,quality=quality,ap=ap,
            baseline_quality=baseline_quality,baseline_ap=baseline_ap)
    atomic_json(args.output/'scene_wise.json',rows)
    atomic_json(args.output/'raw_metrics.json',evidence)
    # One sequence per dataset: CIs are necessarily degenerate; do not create
    # spurious evidence by treating frames as independent scene samples.
    statistics={r['scene']:{m:dict(mean=r['candidate']['all'][m],scene_std=0.,
        scene_bootstrap_95ci=[r['candidate']['all'][m]]*2,seed_std=None,n_scenes=1,n_seeds=1)
        for m in METRICS} for r in rows}
    accepted=all(all(r['nonregression'].values()) for r in rows)
    summary=dict(status='complete',candidate='projected_consistency_dev_v1',
        default_enabled=False,passes_strict_nonregression=accepted,statistics=statistics,
        warning='one development sequence per dataset and seed 0; degenerate scene CI, no generalization claim',
        smoke=smoke,missing=['end-to-end timing','peak RSS and VRAM','independent multi-seed test-set validation'])
    summary['failed_attempts']=[dict(path=str(path),record=read(path)) for path in args.failed_attempt]
    atomic_json(args.output/'summary.json',summary)
    artifacts={}
    for name in ('batch-real50-parity.json','full-snapshot-hash-validation.json','snapshot-benchmark.json',
                 'microbenchmark-with-batch.json','microbenchmark-optimized.json','correct-plane-crop.json'):
        path=args.runs.parent/name
        artifacts[name]=dict(source=str(path),sha256=digest(path),result=read(path))
    atomic_json(args.output/'optimization_evidence.json',artifacts)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selected=['instance_miou','ap25','ap50','ap75','semantic_miou','merge','fragment','unlabeled']
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
    for ax,r in zip(axes,rows):
        d=[100*r['delta']['all'][m] for m in selected]
        ax.bar(np.arange(len(d)),d);ax.axhline(0,color='black',lw=.8)
        ax.set_xticks(np.arange(len(d)),selected,rotation=45,ha='right')
        ax.set_title(r['scene']);ax.set_ylabel('Change vs accepted U1c (percentage points)')
    fig.savefig(args.output/'metric_deltas.png',dpi=160);plt.close(fig)
    from gmmapro.evaluation.outdoor_full import taxonomy
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for ax,scene in zip(axes,SCENES):
        before=evidence[scene]['baseline_quality']['all']['instance_by_class']
        after=evidence[scene]['quality']['all']['instance_by_class']
        ids=[k for k in after if after[k]['instance_miou'] is not None]
        names,_,_=taxonomy(scene.rsplit('-',1)[0])
        ax.bar(np.arange(len(ids)),[100*(after[k]['instance_miou']-before[k]['instance_miou']) for k in ids])
        ax.set_xticks(np.arange(len(ids)),[names.get(int(k),k) for k in ids],rotation=45,ha='right')
        ax.axhline(0,color='black',lw=.8);ax.set_title(scene);ax.set_ylabel('Instance mIoU change (percentage points)')
    fig.savefig(args.output/'instance_class_deltas.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(14,9),layout='constrained')
    for col,scene in enumerate(SCENES):
        t=all_timing[scene];x=[r['index'] for r in t]
        for name in ('update_s','consistency_s'):
            axes[0,col].plot(x,[r[name] for r in t],lw=.6,label=name)
        axes[0,col].legend();axes[0,col].set_ylabel('seconds, cached update only')
        axes[1,col].plot(x,[r['consistency_matched'] for r in t],lw=.6)
        axes[1,col].set_ylabel('matched independent-view patches')
        axes[2,col].plot(x,[r['consistency_weighted'] for r in t],lw=.6)
        axes[2,col].set_ylabel('downweighted observation points')
        axes[2,col].set_xlabel('selected frame index');axes[0,col].set_title(scene)
    fig.savefig(args.output/'timing_and_activation.png',dpi=160);plt.close(fig)
    plot_supports(rows,args.output)
    plot_instance_changes(rows,args.output)
    plot_engineering(artifacts,args.output)
    print(json.dumps(dict(passes_strict_nonregression=accepted,scenes=[dict(scene=r['scene'],delta=r['delta']['all'],timing=r['timing']) for r in rows]),indent=2))


def plot_supports(rows,output):
    """Actual 2-sigma world-XY marginal ellipses, not a reconstructed mesh."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse,Patch
    fig,axes=plt.subplots(2,2,figsize=(13,10),layout='constrained')
    for col,row in enumerate(rows):
        root=Path(row['source']);manifest=read(root/'manifest.json')
        state=read(root/'candidate/field_map/field_resume.json')['observation_consistency']
        patches=[p for f in state['history'] for p in f['patches']]
        if not patches:
            for ax in axes[:,col]:ax.text(.5,.5,'No recent observed patches',ha='center')
            continue
        patches=[patches[i] for i in np.linspace(0,len(patches)-1,min(180,len(patches)),dtype=int)]
        centers=np.array([p['mean'] for p in patches]);xy=centers[:,:2]
        lo,hi=xy.min(0)-2,xy.max(0)+2
        def ellipse(ax,mean,cov,color,alpha):
            vals,vecs=np.linalg.eigh(np.asarray(cov)[:2,:2]);vals=np.maximum(vals,0)
            angle=np.degrees(np.arctan2(vecs[1,1],vecs[0,1]))
            ax.add_patch(Ellipse(np.asarray(mean)[:2],4*np.sqrt(vals[1]),4*np.sqrt(vals[0]),
                angle=angle,fill=False,edgecolor=color,lw=.6,alpha=alpha))
        source=Path(manifest['reference'])/'raw_predictions/gmmap_ellipsoids.npz'
        with np.load(source,allow_pickle=False) as z:
            means,cov,free=z['means'],z['covariances'],z['is_free']
            in_box=np.all((means[:,:2]>=lo)&(means[:,:2]<=hi),axis=1)
            for is_free,color in ((True,'#999999'),(False,'#177cba')):
                selected=np.flatnonzero(in_box&(free==is_free))
                selected=selected[np.linspace(0,len(selected)-1,min(250,len(selected)),dtype=int)] if len(selected) else selected
                for i in selected:ellipse(axes[0,col],means[i],cov[i],color,.5)
        palette=plt.get_cmap('tab20')
        for patch in patches:
            ellipse(axes[1,col],patch['mean'],patch['covariance'],palette(patch['entity']%20),.7)
        axes[0,col].set_title(row['scene']+' native occupied and free support')
        axes[0,col].legend(handles=[Patch(color='#177cba',label='occupied'),Patch(color='#999999',label='free')])
        axes[1,col].set_title('Recent observed local patches, existing entity colors')
        for ax in axes[:,col]:
            ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_aspect('equal')
            ax.set_xlabel('world X (m)');ax.set_ylabel('world Y (m)')
    fig.suptitle('2-sigma XY projections; finite display subsampling, no axis inversion or GT selection')
    fig.savefig(output/'gaussian_and_observed_patch_support.png',dpi=180);plt.close(fig)


def plot_instance_changes(rows,output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    fig,axes=plt.subplots(3,2,figsize=(13,12),layout='constrained')
    for col,row in enumerate(rows):
        root=Path(row['source']);baseline=Path(row['baseline_source'])
        with np.load(root/'candidate/raw_predictions/gmmap.npz',allow_pickle=False) as z:
            xyz,ids=z['xyz'],z['instance_ids']
        with np.load(baseline/'candidate.npz',allow_pickle=False) as z:old=z['instance_ids']
        if not row['largest_changed_id_pairs']:
            for ax in axes[:,col]:ax.text(.5,.5,'No changed surface IDs',ha='center')
            continue
        pair=row['largest_changed_id_pairs'][0]
        changed=(old==pair['before'])&(ids==pair['after'])
        lo=xyz[changed,:2].min(0)-3;hi=xyz[changed,:2].max(0)+3
        inside=np.flatnonzero(np.all((xyz[:,:2]>=lo)&(xyz[:,:2]<=hi),axis=1))
        inside=inside[np.linspace(0,len(inside)-1,min(12000,len(inside)),dtype=int)]
        local_ids=np.unique(np.r_[old[inside],ids[inside]])
        colors=plt.get_cmap('tab20' if len(local_ids)<=20 else 'gist_ncar')
        for ax,values,name in ((axes[0,col],old,'accepted'),(axes[1,col],ids,'candidate')):
            rank=np.searchsorted(local_ids,values[inside])
            rgba=colors(rank if len(local_ids)<=20 else rank/max(1,len(local_ids)-1))
            rgba[values[inside]==0]=[.65,.65,.65,1]
            ax.scatter(xyz[inside,0],xyz[inside,1],c=rgba,s=2)
            ax.set_title(row['scene']+' '+name+' instance IDs')
        manifest=read(root/'manifest.json')
        with np.load(Path(manifest['reference'])/'raw_predictions/gmmap_ellipsoids.npz',allow_pickle=False) as z:
            means,cov,free=z['means'],z['covariances'],z['is_free']
            select=np.flatnonzero(np.all((means[:,:2]>=lo)&(means[:,:2]<=hi),axis=1))
            select=select[np.linspace(0,len(select)-1,min(400,len(select)),dtype=int)] if len(select) else select
            for i in select:
                vals,vecs=np.linalg.eigh(cov[i,:2,:2]);vals=np.maximum(vals,0)
                axes[2,col].add_patch(Ellipse(means[i,:2],4*np.sqrt(vals[1]),4*np.sqrt(vals[0]),
                    angle=np.degrees(np.arctan2(vecs[1,1],vecs[0,1])),fill=False,lw=.5,
                    edgecolor='#999999' if free[i] else '#177cba',alpha=.5))
        axes[2,col].scatter(xyz[changed,0],xyz[changed,1],s=4,c='red',label='changed IDs, not GT errors')
        axes[2,col].set_title('Same native Gaussian support; blue occupied, grey free')
        axes[2,col].legend(fontsize=8)
        for ax in axes[:,col]:
            ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_aspect('equal')
            ax.set_xlabel('world X (m)');ax.set_ylabel('world Y (m)')
    fig.suptitle('Largest changed-ID pair per scene; 2-sigma XY ellipses, no GT-based case selection')
    fig.savefig(output/'instance_changes_and_gaussians.png',dpi=180);plt.close(fig)


def plot_engineering(artifacts,output):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    rows=artifacts['snapshot-benchmark.json']['result']['rows'];x=np.arange(len(rows))
    for offset,key in ((-.18,'dictionary'),(.18,'arrays')):
        axes[0].bar(x+offset,[r['timing'][key]['mean_s'] for r in rows],width=.36,label=key)
    axes[0].set_xticks(x,['KITTI-360','SemanticKITTI']);axes[0].set_title('Frozen-map snapshot construction');axes[0].legend()
    paired=artifacts['batch-real50-parity.json']['result']['scenes']
    for offset,key in ((-.18,'scalar_s'),(.18,'batch_s')):
        axes[1].bar(x+offset,[np.mean([f[key] for f in paired[s]['frames']]) for s in SCENES],width=.36,label=key)
    axes[1].set_xticks(x,['KITTI-360','SemanticKITTI']);axes[1].set_title('Consistency only, same 50 frames');axes[1].legend()
    for name,label in (('microbenchmark-with-batch.json','scalar module'),('microbenchmark-optimized.json','batched module')):
        rows=artifacts[name]['result']['rows']
        axes[2].plot([r['patches_per_frame'] for r in rows],[r['mean_s'] for r in rows],marker='o',label=label)
    axes[2].set_xlabel('patches per frame');axes[2].set_title('Synthetic history budget stress');axes[2].legend()
    for ax in axes:ax.set_ylabel('seconds');ax.grid(axis='y',alpha=.2)
    fig.suptitle('Module timings only, not end-to-end mapping FPS')
    fig.savefig(output/'engineering_performance.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
