#!/usr/bin/env python3
"""Validated scene metrics, class analysis and native/fine Gaussian figures."""
import argparse
import importlib.util
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from gmmapro.outdoor.field_replay import atomic_json,digest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('hierarchy',ROOT/'scripts/run-hierarchical-support-development.py')
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
METRICS=('instance_miou','instance_fmiou','ap25','ap50','ap75','semantic_miou','semantic_fmiou',
         'semantic_macc','semantic_accuracy','semantic_instance_ap25','semantic_instance_ap50',
         'semantic_instance_ap75','semantic_instance_ap_all','unlabeled','fragment','merge')


def normalize(values,full=None):
    result=dict(values)
    for a,b in [('ap25','instance_ap25'),('ap50','instance_ap50'),('ap75','instance_ap75'),
                ('instance_fmiou','instance_weighted_iou'),('unlabeled','foreground_unlabeled_fraction'),
                ('fragment','fragmentation_error'),('merge','merge_error')]:
        if b in values:result[a]=values[b]
    if full is not None:
        d=full['instance_partition_diagnostics']['fragmentation_merge']
        result.update(unlabeled=d['foreground_unlabeled_fraction'],fragment=d['fragmentation_error'],merge=d['merge_error'])
    return {k:result.get(k) for k in METRICS}


def save(fig,out,name):
    fig.savefig(out/name,dpi=170,bbox_inches='tight');plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    rows=[];roots={};sources={};classes={};native_counts={}
    for scene,first in [('office0','office0-a1'),('kitti360-0000','kitti360-0000-a3')]:
        roots[scene]={'hierarchy':args.runs/first,'cell-gated':args.runs/(scene+'-cell')}
        for name,root in roots[scene].items():
            m=h.read(root/'manifest.json')
            if m['status']!='complete':raise ValueError('incomplete '+str(root))
            r=h.read(root/'result.json');sources[str(root)]=dict(manifest=m,result=r)
            if scene=='office0':
                full=h.read(root/'scene_metrics.json');metrics=normalize(r['metrics'],full)
                reference=Path(h.read(args.runs/first/'result.json')['reference_run'])
                ref_full=h.read(reference/'scene_metrics.json')
                before=normalize(r['reference_metrics'],ref_full)
                classes.setdefault(scene,{})[name]={k:v['iou'] for k,v in full['semantic_per_class'].items()}
                classes[scene]['reference']={k:v['iou'] for k,v in ref_full['semantic_per_class'].items()}
                protocol='OVI Replica 200 selected frames, common TSDF surface; AP aliases are mean precision'
            else:
                em=h.read(root/'evaluation/manifest.json')
                bm=h.read(h.REF/scene/'evaluation/manifest.json')
                if em['signature']['queries']!=bm['signature']['queries']:raise ValueError('different evaluation query set')
                for key in ('aggregate','ap','ap_availability'):
                    if digest(em[key]['path'])!=em[key]['sha256']:raise ValueError('scoring artifact mutation')
                from gmmapro.evaluation.outdoor_full import taxonomy
                tax,_,_=taxonomy('kitti360');names=[tax[k] for k in sorted(tax)]
                q=h.read(root/'evaluation/aggregate.json')['native-native-0.5m']['all']['semantic']
                bq=h.read(h.REF/scene/'evaluation/aggregate.json')['native-native-0.5m']['all']['semantic']
                if len(q['class_iou'])!=len(names):raise ValueError('class order mismatch')
                classes.setdefault(scene,{})[name]=dict(zip(names,q['class_iou']))
                classes[scene]['reference']=dict(zip(names,bq['class_iou']))
                metrics=normalize(r['metrics']);before=normalize(r['reference_metrics'])
                protocol='frozen static observed 0-80m, 5-NN <=0.5m, native vocabulary, native instances, all955 query frames'
            if name=='hierarchy':rows.append(dict(scene=scene,method='reference',protocol=protocol,metrics=before))
            rows.append(dict(scene=scene,method=name,protocol=protocol,metrics=metrics,
                delta={k:None if metrics[k] is None or before[k] is None else metrics[k]-before[k] for k in METRICS},
                patches=r['patches'],query_s=r['query_s'],changed_ids=r['changed_ids'],
                actual_additional_bytes={f.name:f.stat().st_size for f in root.glob('*.npz')},source=str(root)))
    atomic_json(args.output/'scene_wise.json',rows);atomic_json(args.output/'semantic_classes.json',classes)
    atomic_json(args.output/'provenance.json',sources)
    capture=h.source_task('capture-kitti360-0000')
    replay_manifest=h.read(capture/'replay/manifest.json');binding=replay_manifest['publication_binding']
    checks={str(capture/name):digest(capture/name)==sha for name,sha in binding['reference_files'].items()}
    checks[str(capture/'replay/query_features.npz')]=digest(capture/'replay/query_features.npz')==binding['query_features_sha256']
    if not all(checks.values()):raise ValueError('capture publication/encoder binding changed')
    atomic_json(args.output/'input_binding_audit.json',dict(all_match=True,checks=checks,
        feature_provenance=replay_manifest['provenance']['feature_provenance']))
    failed=[]
    for root in sorted(args.runs.glob('*')):
        if root.is_dir() and (root/'manifest.json').exists():
            m=h.read(root/'manifest.json')
            if m['status']=='failed':failed.append(dict(path=str(root),manifest=m))
    statistics={r['scene']+' / '+r['method']:{k:dict(mean=v,scene_std=0.,scene_bootstrap_95ci=[v,v],
        seed_std=None,n_scenes=1,n_seeds=1) for k,v in r['metrics'].items() if v is not None} for r in rows}
    accepted=all(all(d is None or (d<=1e-12 if k in ('merge','fragment','unlabeled') else d>=-1e-12)
                     for k,d in r.get('delta',{}).items()) for r in rows if r['method']=='cell-gated')
    atomic_json(args.output/'summary.json',dict(status='complete',default_promoted=False,
        strict_nonregression=accepted,statistics=statistics,failed_attempts=failed,
        limitations=['one development scene per dataset, seed0; no significance claim',
            'indoor frozen causal lineage model; not a new 200-frame online run',
            'outdoor full causal observation replay; frozen geometry/tracker/frontend',
            'finite support layer adds memory; not yet a replacement for coarse geometry',
            'region prototypes are object-level, free geometry remains unlabeled',
            'no end-to-end FPS or peak VRAM experiment in this CPU readout ablation',
            'indoor snapshot cell_m field unused; actual frozen model support cells are0.04m']))
    fig,axes=plt.subplots(1,2,figsize=(14,4.5),layout='constrained')
    fields=['instance_miou','ap25','ap50','semantic_miou','semantic_fmiou','semantic_macc']
    for ax,scene in zip(axes,roots):
        selected=[r for r in rows if r['scene']==scene]
        for j,r in enumerate(selected):ax.bar(np.arange(len(fields))+(j-1)*.25,[r['metrics'][f] for f in fields],.24,label=r['method'])
        ax.set_xticks(range(len(fields)),['inst mIoU','AP25','AP50','sem mIoU','sem f-mIoU','sem mAcc'],rotation=25)
        ax.set_title(scene);ax.set_ylim(0,1);ax.legend(fontsize=8)
    save(fig,args.output,'metrics.png')
    fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for ax,(scene,data) in zip(axes,classes.items()):
        names=sorted(data['reference'],key=lambda n:abs(data['cell-gated'][n]-data['reference'][n]),reverse=True)[:16]
        for j,name in enumerate(('reference','hierarchy','cell-gated')):
            ax.barh(np.arange(len(names))+(j-1)*.25,[data[name][c] for c in names],height=.24,label=name)
        ax.set_yticks(range(len(names)),names);ax.invert_yaxis();ax.set_xlim(0,1);ax.set_title(scene+' semantic IoU');ax.legend(fontsize=8)
    save(fig,args.output,'semantic_classes.png')
    timing=h.read(roots['kitti360-0000']['hierarchy']/'timing.json')
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    axes[0].plot([r['update_s'] for r in timing]);axes[0].set_ylabel('CPU support update seconds (no frontend/geometry)')
    axes[1].plot([r['cells'] for r in timing]);axes[1].set_ylabel('all cell receipts before >=2-view publication')
    axes[2].plot([r['consistency_trust_mean'] for r in timing]);axes[2].set_ylabel('common-ray trust mean')
    for ax in axes:ax.set_xlabel('selected observation index');ax.grid(alpha=.2)
    save(fig,args.output,'replay_timing_growth.png')
    elapsed=np.array([r['update_s'] for r in timing])
    atomic_json(args.output/'timing_summary.json',dict(mean_s=float(elapsed.mean()),p50_s=float(np.median(elapsed)),
        p95_s=float(np.quantile(elapsed,.95)),cells=timing[-1]['cells'],frames=len(timing),
        scope='cached observation consistency + local support + language aggregation only'))
    for scene in roots:
        native_counts[scene]=plot_geometry(scene,roots[scene],args.output)
        plot_predictions(scene,roots[scene],args.output)
    atomic_json(args.output/'geometry_counts.json',native_counts)
    # Previously validated comparison rows, not newly rerun baselines.
    indoor=h.read(ROOT/'reports/latest/indoor_ovi_protocol_v25/scene_wise.json')['replica']
    baseline_context=[r for name in ('ovi_tsdf','old_causal_gmmap','ovo_slam') for r in indoor[name] if r['scene']=='office0' and r['seed']==0]
    outdoor=h.read(ROOT/'reports/latest/outdoor_baselines_full_v4/final_20260927/scene_summary.json')
    baseline_context.extend(r for r in outdoor if r['dataset']=='kitti360' and r['sequence']==0)
    atomic_json(args.output/'historical_baseline_context.json',baseline_context)
    report=h.load_script('report-unified-query-development');factor_rows={}
    for factor in ('identity','semantics'):
        folder=args.runs/('kitti360-'+factor+'-only')
        if not (folder/'manifest.json').exists():raise ValueError('missing factor ablation '+factor)
        if h.read(folder/'manifest.json')['status']!='complete':raise ValueError('failed factor ablation '+factor)
        values,_,_=report.extract(folder/'evaluation');factor_rows[factor]=values
    atomic_json(args.output/'outdoor_factor_ablation.json',factor_rows)
    fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
    names=['Reference','Identity only','Semantics only','Both']
    comparison=[next(r['metrics'] for r in rows if r['scene']=='kitti360-0000' and r['method']=='reference'),
        factor_rows['identity']['all'],factor_rows['semantics']['all'],
        next(r['metrics'] for r in rows if r['scene']=='kitti360-0000' and r['method']=='cell-gated')]
    for j,key in enumerate(['ap50','semantic_miou','semantic_instance_ap25']):
        ax.bar(np.arange(4)+(j-1)*.25,[r[key] for r in comparison],.24,label=key)
    ax.set_xticks(range(4),names);ax.legend();ax.set_ylim(0,.4);ax.set_title('Frozen KITTI-360 0000 factor ablation')
    save(fig,args.output,'outdoor_factor_ablation.png')
    benchmark_path=args.runs/'query_benchmark.json'
    if benchmark_path.exists():
        benchmark=h.read(benchmark_path)
        if not all(v['exact_labels_scores_margins'] for v in benchmark['scenes'].values()):
            raise ValueError('query benchmark changed results')
        atomic_json(args.output/'query_benchmark.json',benchmark)
        fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
        scenes=list(benchmark['scenes'])
        for offset,key,title in [(-.18,'reference','Original reduction'),(.18,'segmented','Exact segmented reduction')]:
            ax.bar(np.arange(len(scenes))+offset,[benchmark['scenes'][s]['timings'][key]['mean'] for s in scenes],.35,label=title)
        ax.set_xticks(range(len(scenes)),scenes);ax.set_ylabel('CPU seconds / 300k points')
        ax.set_title('Local query only; 5 paired repetitions; exact labels and scores');ax.legend()
        save(fig,args.output,'query_benchmark.png')
    print(dict(strict_nonregression=accepted,report=str(args.output)),flush=True)


def plot_geometry(scene,roots,out):
    with np.load(roots['cell-gated']/'finite_support.npz',allow_pickle=False) as z:
        means,cov,entities=z['means'],z['covariances'],z['entities']
    dimensions=[0,2] if scene=='office0' else [0,1]
    if scene=='office0':
        from gmmapro.backends.gmmap_instance import GMMapInstanceBackend
        reference=Path(h.read(roots['hierarchy']/'result.json')['reference_run'])
        backend=GMMapInstanceBackend.from_saved_native_map(str(reference/'serialized_map/map.gmmap'))
        records=[]
        for occupied in (True,False):
            raw=backend._map.query_components(np.full(3,-1e6,np.float32),np.full(3,1e6,np.float32),occupied)
            records.extend((backend._component_from_native(c),not occupied) for c in raw)
        nm=np.array([c.mean_xyz for c,f in records]);nc=np.array([c.covariance_xyz for c,f in records]);free=np.array([f for c,f in records])
    else:
        capture=h.source_task('capture-'+scene)
        with np.load(capture/'raw_predictions/gmmap_ellipsoids.npz',allow_pickle=False) as z:
            nm,nc,free=z['means'],z['covariances'],z['is_free']
            if np.any(z['semantic_labels'][free]):raise ValueError('free semantics contamination')
    lo,hi=np.quantile(means[:,dimensions],[.1,.9],axis=0)
    if scene!='office0':
        median=np.median(means[:,dimensions],axis=0)
        center=means[np.argmin(np.sum((means[:,dimensions]-median)**2,axis=1)),dimensions]
        lo=center-20;hi=center+20
    fig,axes=plt.subplots(2,1,figsize=(10,10),layout='constrained')
    def ellipses(ax,m,c,ids,colors):
        eligible=np.flatnonzero(np.all((m[:,dimensions]>=lo)&(m[:,dimensions]<=hi),axis=1))
        selected=eligible[np.linspace(0,len(eligible)-1,min(len(eligible),650),dtype=int)] if len(eligible) else []
        for i in selected:
            vals,vec=np.linalg.eigh(c[i][np.ix_(dimensions,dimensions)]);vals=np.maximum(vals,0)
            ax.add_patch(Ellipse(m[i,dimensions],4*np.sqrt(vals[1]),4*np.sqrt(vals[0]),
                angle=np.degrees(np.arctan2(vec[1,1],vec[0,1])),fill=False,edgecolor=colors(ids[i]),lw=.6,alpha=.65))
    ellipses(axes[0],nm,nc,free,lambda f:'#999999' if f else '#177cba')
    ellipses(axes[1],means,cov,entities,lambda e:plt.get_cmap('tab20')(int(e)%20))
    axes[0].set_title('Native occupied (blue) and free (grey) Gaussian geometry')
    axes[1].set_title('Observed local support Gaussians, object/region colors (no embeddings per Gaussian)')
    for ax in axes:
        ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_aspect('equal');ax.grid(alpha=.15)
        ax.set_xlabel('world '+ 'XYZ'[dimensions[0]]+' (m)');ax.set_ylabel('world '+'XYZ'[dimensions[1]]+' (m)')
    fig.suptitle(scene+' 2-sigma projected ellipsoids; fixed viewport, display subsampling only')
    save(fig,out,scene+'_ellipsoid_rows.png')
    return dict(occupied=int((~free).sum()),free=int(free.sum()),local_support=len(means),
        local_language_regions=int(np.sum(np.unique(entities)>=2**40)))


def plot_predictions(scene,roots,out):
    from plyfile import PlyData
    if scene=='office0':
        reference=Path(h.read(roots['hierarchy']/'result.json')['reference_run'])
        meta=h.read(reference/'scene_metrics.json');gt=PlyData.read(meta['inputs']['gt_semantic'])['vertex']
        xyz=np.column_stack([gt[k] for k in ('x','y','z')]);truth=gt['label'];dimensions=[0,2]
        labels=[truth,PlyData.read(meta['inputs']['pred_semantic'])['vertex']['label']]
        for name in ('hierarchy','cell-gated'):labels.append(PlyData.read(roots[name]/'postprocessed/semantic_map_gt.ply')['vertex']['label'])
    else:
        query=Path('/runs/outdoor-baselines-full-v4-20260922/queries')/scene
        m=h.read(query/'manifest.json');idx=len(m['packets'])//2;rec=m['packets'][idx];frame=m['frames'][idx]
        from gmmapro.evaluation.outdoor_full import taxonomy
        tax,_,mapper=taxonomy('kitti360')
        with np.load(rec['path'],allow_pickle=False) as z:
            xyz,truth=z['query_xyz'],mapper(z['gt_semantic_raw'])
            eligible=z['observed_mask']&z['static_mask']&(z['ranges_m']<=80)&np.isin(truth,list(tax))
        dimensions=[0,1];labels=[truth]
        for root in (h.REF/scene,roots['hierarchy'],roots['cell-gated']):
            with np.load(root/'evaluation/predictions/native'/f'{frame:06d}-0.5m.npz',allow_pickle=False) as z:labels.append(z['semantic'])
        xyz=xyz[eligible];labels=[np.asarray(label)[eligible] for label in labels]
    selected=np.linspace(0,len(xyz)-1,min(45000,len(xyz)),dtype=int)
    fig,axes=plt.subplots(2,2,figsize=(12,10),layout='constrained');palette=plt.get_cmap('tab20')
    for ax,label,title in zip(axes.flat,labels,['Ground truth','Frozen reference','Hierarchy','Observed-cell hierarchy']):
        xy=xyz[selected][:,dimensions];ax.scatter(xy[:,0],xy[:,1],c=palette(np.asarray(label)[selected]%20),s=.6)
        ax.set_aspect('equal');ax.set_title(title);ax.set_xlabel('world '+'XYZ'[dimensions[0]]+' (m)');ax.set_ylabel('world '+'XYZ'[dimensions[1]]+' (m)')
    fig.suptitle(scene+' semantic support, same coordinates and class palette; full indoor / fixed middle outdoor query')
    save(fig,out,scene+'_semantic_qualitative.png')


if __name__=='__main__':main()
