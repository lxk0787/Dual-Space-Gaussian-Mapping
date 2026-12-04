#!/usr/bin/env python3
"""Validated partial/final tables, scene bootstrap and fixed-view field figures."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from gmmapro.evaluation.field_suite import BASE,DEV,ROOT,read,states,output
from gmmapro.outdoor.field_replay import atomic_json,digest


def metrics(directory,variant='native',vocabulary='native',radius='0.5',scope='all'):
    key=f'{variant}-{vocabulary}-{radius}m'
    q=read(directory/'aggregate.json').get(key,{}).get(scope)
    if q is None:return None
    ap=read(directory/'ap_aggregate.json')[key][scope]
    ag=ap['agnostic'];classes=[v for k,v in ap.items() if k!='agnostic']
    def mean(values):
        values=[v for v in values if v is not None and np.isfinite(v)]
        return float(np.mean(values)) if values else None
    s=q['semantic'];inst=q['instance'];diag=q['diagnostics'];pq=q['panoptic']
    return dict(semantic_miou=s['miou'],semantic_fmiou=s['frequency_weighted_iou'],semantic_macc=s['mean_accuracy'],semantic_oa=s['accuracy'],
        instance_miou=inst['miou'],instance_fmiou=inst['f_miou'],ap25=ag['0.25'],ap50=ag['0.5'],ap75=ag['0.75'],
        semantic_instance_ap25=mean([v['0.25'] for v in classes]),semantic_instance_ap50=mean([v['0.5'] for v in classes]),
        semantic_instance_apall=mean([v.get(str(round(x,2))) for v in classes for x in np.arange(.5,.96,.05)]),
        fragment=diag['fragment_error_frame_mean'],merge=diag['merge_error_frame_mean'],unlabeled=diag['unlabeled_thing_frame_mean'],
        pq=pq['pq'],sq=pq['sq'],rq=pq['rq'],points=q['points'])


def bootstrap(rows):
    """Seed average first, then scenes, never frame bootstrap."""
    groups={}
    for row in rows:
        groups.setdefault((row['dataset'],row['method'],row['identity'],row['vocabulary'],row['radius_m'],row['range']),{}).setdefault(row['scene'],[]).append(row)
    result=[];rng=np.random.RandomState(0)
    for key,scenes in sorted(groups.items()):
        records=[]
        for metric in next(iter(scenes.values()))[0]['metrics']:
            values=[];missing=[]
            for scene,seeds in sorted(scenes.items()):
                finite=[r['metrics'][metric] for r in seeds if r['metrics'][metric] is not None and np.isfinite(r['metrics'][metric])]
                if not finite:missing.append(scene)
                else:values.append(float(np.mean(finite)))
            if not values:summary=dict(mean=None,std=None,ci95=None)
            else:
                v=np.asarray(values);sample=v[rng.randint(0,len(v),(10000,len(v)))].mean(1)
                summary=dict(mean=float(v.mean()),std=float(v.std(ddof=1)) if len(v)>1 else 0.,ci95=np.percentile(sample,[2.5,97.5]).tolist())
            records.append(dict(metric=metric,scenes=len(values),missing=missing,**summary))
        result.append(dict(dataset=key[0],method=key[1],identity=key[2],vocabulary=key[3],radius_m=key[4],range=key[5],metrics=records))
    return result


def paired_intervals(rows):
    """Preregistered coprimary paired scene intervals, including multiplicity."""
    primary=[r for r in rows if r['vocabulary']=='native' and r['radius_m']==.5 and r['range']=='all']
    comparators=['OVI','RayFronts','NACLIP-3D','Trident-3D','ConceptFusion'];result=[]
    # Two datasets x two coprimary metrics x five intended comparisons. Missing
    # cells stay missing; they do not silently reduce the multiplicity penalty.
    family=20;alpha=.05/family;rng=np.random.RandomState(0)
    for dataset in ('kitti360','semantickitti'):
        for identity in ('native','cc26'):
            for method in comparators:
                if identity=='native' and method!='OVI':continue
                for metric in ('semantic_miou','ap50'):
                    values={};missing=[]
                    for r in primary:
                        if r['dataset']!=dataset or r['identity']!=identity or r['method'] not in ('selected',method):continue
                        v=r['metrics'][metric]
                        if v is not None and np.isfinite(v):values.setdefault(r['scene'],{}).setdefault(r['method'],[]).append(v)
                    differences=[]
                    for scene,v in sorted(values.items()):
                        if 'selected' in v and method in v:differences.append(np.mean(v['selected'])-np.mean(v[method]))
                        else:missing.append(scene)
                    row=dict(dataset=dataset,identity=identity,comparator=method,metric=metric,paired_scenes=len(differences),missing_scenes=missing,
                        scope='exposed public sequences; not unseen-test generalization',resamples=50000,family_size=family)
                    if differences:
                        d=np.array(differences);boot=d[rng.randint(0,len(d),(50000,len(d)))].mean(1)
                        row.update(mean_delta=float(d.mean()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),simultaneous_ci=np.quantile(boot,[alpha/2,1-alpha/2]).tolist())
                    else:row.update(mean_delta=None,ci95=None,simultaneous_ci=None)
                    result.append(row)
    return result


def comparison_panels(scene,paths,destination):
    """Fixed first/middle/last GT packets; no best-frame selection."""
    import matplotlib.pyplot as plt
    qm=read(BASE/'queries'/scene/'manifest.json');frames=qm['frames']
    selected=[0,len(frames)//2,len(frames)-1]
    fig,axes=plt.subplots(len(paths)+2,3,figsize=(15,3*(len(paths)+2)),squeeze=False)
    rng=np.random.RandomState(17);palette=rng.uniform(.15,.9,(256,3));palette[0]=.75
    for col,index in enumerate(selected):
        frame=frames[index]
        with np.load(qm['packets'][index]['path']) as z:
            keep=z['observed_mask']&z['static_mask'];xyz=z['query_xyz'][keep];gt=z['gt_semantic_raw'][keep]
        sample=np.arange(0,len(xyz),max(1,len(xyz)//30000));xy=xyz[sample,:2]
        axes[0,col].scatter(xy[:,0],xy[:,1],s=.3,c=palette[gt[sample]%256]);axes[0,col].set_title(f'GT static / frame {frame}')
        candidate=None
        for row,(name,directory,variant) in enumerate(paths,1):
            pred=directory/'predictions'/variant/f'{frame:06d}-0.5m.npz'
            if not pred.exists():axes[row,col].set_title(name+' missing');continue
            with np.load(pred) as z:labels=z['semantic'][keep]
            axes[row,col].scatter(xy[:,0],xy[:,1],s=.3,c=palette[labels[sample]%256]);axes[row,col].set_title(name)
            if name=='candidate':candidate=labels
        if candidate is not None:
            color=np.where((candidate[sample]==gt[sample])[:,None],[.1,.6,.25],[.85,.15,.15])
            axes[-1,col].scatter(xy[:,0],xy[:,1],s=.3,c=color)
        axes[-1,col].set_title('candidate: green correct / red error')
        for ax in axes[:,col]:ax.set_aspect('equal',adjustable='box');ax.set_xlabel('world x');ax.set_ylabel('world y')
    fig.tight_layout();fig.savefig(destination,dpi=170);plt.close(fig)


def ellipsoids(path,modes,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    with np.load(path,allow_pickle=False) as z:
        means=z['means'];cov=z['covariances'];free=z['is_free']
    with np.load(modes,allow_pickle=False) as z:
        local=z['means'];lc=z['covariance'];active=z['active']
    fig,axes=plt.subplots(2,2,figsize=(12,9),sharex='col',sharey='col')
    for col,dims in enumerate(([0,1],[0,2])):
        for row,(mu,cv) in enumerate(((means,cov),(local,lc))):
            selected=np.linspace(0,max(0,len(mu)-1),min(3000,len(mu)),dtype=int)
            ax=axes[row,col]
            for i in selected:
                c=cv[i][np.ix_(dims,dims)];v,r=np.linalg.eigh(c);v=np.maximum(v,0)
                angle=np.degrees(np.arctan2(r[1,1],r[0,1]))
                color=('#39a6bd' if free[i] else '#d48325') if row==0 else ('#8e3eb7' if active[i] else '#c7c7c7')
                ax.add_patch(Ellipse(mu[i,dims],4*np.sqrt(v[1]),4*np.sqrt(v[0]),angle=angle,fill=False,linewidth=.25,color=color,alpha=.5))
            if len(means):
                lo=means[:,dims].min(0)-2;hi=means[:,dims].max(0)+2
                ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1])
            ax.set_aspect('equal',adjustable='box');ax.set_xlabel('world x (m)');ax.set_ylabel('world '+('y' if col==0 else 'z')+' (m)')
            ax.set_title('occupied/free (2 sigma)' if row==0 else 'local modes: active purple / tentative grey')
    fig.suptitle('Deterministic global subsample; world axes unchanged, no y flip')
    fig.tight_layout();fig.savefig(destination,dpi=170);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);task_states=states(a.root);rows=[];failures=[];sources=[];per_class=[]
    def collect(directory,method,scene,seed):
        manifest=read(directory/'manifest.json')
        if manifest['status']!='complete':raise ValueError('incomplete scorer '+str(directory))
        sources.append(dict(path=str(directory),aggregate_sha256=digest(directory/'aggregate.json'),ap_sha256=digest(directory/'ap_aggregate.json')))
        summary=read(directory/'aggregate.json')
        for identity in ('native','cc26'):
            k=f'{identity}-native-0.5m'
            if k in summary:
                row=summary[k]['all']
                per_class.append(dict(scene=scene,method=method,seed=seed,identity=identity,semantic=row['semantic'],instance_by_class=row['instance_by_class']))
        for identity in ('native','cc26'):
            for vocabulary in ('native','common13'):
                for radius in ('0.5','1.0','2.0'):
                    for scope in ('all','0-10m','10-20m','20-40m','40-80m'):
                        value=metrics(directory,identity,vocabulary,radius,scope)
                        if value is not None:rows.append(dict(dataset=scene.rsplit('-',1)[0],scene=scene,method=method,seed=seed,identity=identity,vocabulary=vocabulary,radius_m=float(radius),range=scope,metrics=value))
    for task in task_states.values():
        if task['status'] in ('failed','blocked'):failures.append(dict(id=task['id'],status=task['status'],error=task.get('error',task.get('reason'))))
        if task['status']=='complete' and task['operation'] in ('score_reference','score'):
            params=task['params'];method=params.get('base',params.get('variant','selected'))
            collect(Path(task['output'])/'evaluation',method,task['scene'],params.get('seed',0))
    # Baseline native capability is not fabricated for semantic-only methods.
    for job_path in sorted((BASE/'jobs').glob('*.json')):
        job=read(job_path);directory=BASE/'evaluation'/job_path.stem
        if (directory/'manifest.json').is_file() and read(directory/'manifest.json')['status']=='complete':
            collect(directory,job['method'],job['key'],job['seed'])
        else:failures.append(dict(id=job_path.stem,status='missing_baseline'))
    atomic_json(a.output/'scene_wise.json',rows);atomic_json(a.output/'aggregate.json',bootstrap(rows))
    atomic_json(a.output/'per_class.json',per_class);atomic_json(a.output/'paired_intervals.json',paired_intervals(rows))
    atomic_json(a.output/'manifest.json',dict(status='complete' if all(t['status']=='complete' for t in task_states.values() if t['id']!='final-report') else 'partial',
        sources=sources,failures=failures,pending=[k for k,t in task_states.items() if t['status'] not in ('complete','failed','blocked')],
        uncertainty='scene bootstrap after seed averaging; exposed public sequences are not unseen tests',
        instance_protocol='retrospective observation-wise static AP; not persistent online tracking AP; native and CC26 separate'))
    main=[r for r in rows if r['vocabulary']=='native' and r['radius_m']==.5 and r['range']=='all']
    if main:
        names=list(main[0]['metrics'])
        with (a.output/'metrics.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=['dataset','scene','method','seed','identity']+names);writer.writeheader()
            for r in main:writer.writerow(dict({k:r[k] for k in ('dataset','scene','method','seed','identity')},**r['metrics']))
    # Lifecycle/timing and full occupied/free + local-mode rows per scene.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    diagnostics=[]
    for key in DEV:
        name='online-'+key
        if name not in task_states or task_states[name]['status']!='complete':continue
        directory=output(a.root,name);out=a.output/key;out.mkdir(exist_ok=True)
        ellipsoids(directory/'raw_predictions/gmmap_ellipsoids.npz',directory/'field_map/field_modes.npz',out/'ellipsoids.png')
        timing=read(directory/'field_observations.json');fig,axes=plt.subplots(2,1,figsize=(11,7))
        for metric in ('support_query_s','update_s'):axes[0].plot([r[metric] for r in timing],label=metric)
        for metric in ('active','tentative','rolled_back'):axes[1].plot([r[metric] for r in timing],label=metric)
        for ax in axes:ax.legend();ax.set_xlabel('selected frame');ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(out/'timing_lifecycle.png',dpi=150);plt.close(fig)
        diagnostics.append(dict(scene=key,field_files=read(directory/'field_export.json')['files'],
            full_map_accounting=read(directory/'scene_metrics.json')['gmmap']['serialized'],timing=timing,
            limitation='field_query alone excludes native free geometry and hybrid semantic support; do not use it as total map size'))
        candidate='score-map-'+key+'-s0'
        if task_states.get(candidate,{}).get('status')=='complete':
            paths=[('OVI',BASE/'evaluation'/f'{key}-OVI-s0','native'),('RayFronts',BASE/'evaluation'/f'{key}-RayFronts-s0','cc26'),
                ('B18',output(a.root,'score-B18-'+key)/'evaluation','native'),('candidate',output(a.root,candidate)/'evaluation','native')]
            comparison_panels(key,paths,out/'qualitative.png')
    atomic_json(a.output/'runtime.json',diagnostics)
    (a.output/'README.md').write_text('# Outdoor responsibility-field evaluation\n\n'
        'Read manifest.json for completion, failures and missing cells. metrics.csv contains the main 0.5 m/native-vocabulary comparison; scene_wise.json retains both vocabularies, three radii and all distance bands. '
        'Native identities and semantic-only +CC26 are distinct conditions. NaN/null AP is unavailable, never zero. '
        'This v4 protocol is retrospective static reconstruction, not an official leaderboard or online tracking score. '
        'Timing is cached-front-end unless explicitly accompanied by a live frontend profile; query bytes exclude the separately reported native free map.\n')


if __name__=='__main__':main()
