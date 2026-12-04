#!/usr/bin/env python3
"""Audit missing-baseline receipts and publish immutable numeric supplements.

No inference or score changes. A final report requires every scheduled task to
be terminal. Failed cells are explicit and invalidate the full-cohort mean.
"""
import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path
import numpy as np
from gmmapro.evaluation.aggregate import aggregate_scene_metrics
from gmmapro.evaluation.outdoor_full import digest, write_json, taxonomy
from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]
SEEDS=(0,1,2)


def read(path):return json.loads(Path(path).read_text())


def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/(name+'.py'))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def checked(rec):
    if digest(rec['path'])!=rec['sha256']:raise ValueError('changed evidence '+rec['path'])
    return read(rec['path'])


def indoor_summary(rows,scenes):
    result=aggregate_scene_metrics(rows,scenes,SEEDS,bootstrap_samples=20000,bootstrap_seed=20260908)
    for scene in result['per_scene'].values():
        for stat in scene['metrics'].values():
            if stat['successful_seeds']!=len(SEEDS):
                stat['available_case_mean']=stat['mean'];stat['mean']=None
    keys=sorted({k for row in rows for k in row.get('metrics',{})})
    for key in keys:
        missing=[dict(scene=s,seed=i) for s in scenes for i in SEEDS
                 if not any(r['scene']==s and r['seed']==i and r['status']=='success'
                            and r.get('metrics',{}).get(key) is not None
                            and np.isfinite(r['metrics'][key]) for r in rows)]
        stat=result['aggregate'].setdefault(key,{})
        stat['missing_cells']=missing
        if missing:
            stat['available_case']=dict(stat)
            stat.update(macro_mean=None,std_across_scenes=None,scene_bootstrap_95_ci=None)
    return result


def collect(root,output,partial=False):
    plan=read(root/'plan.json');states={t['id']:read(root/'tasks'/(t['id']+'.json')) for t in plan['tasks']}
    counts=Counter(s['status'] for s in states.values())
    if not partial and any(counts.get(k) for k in ('pending','running')):raise ValueError('queue still running')
    output.mkdir(parents=True,exist_ok=False)
    audit=module('audit-outdoor-field-final-report');strict=module('audit-field-semantic-ap-availability')
    indoor=[];outdoor=[];classes=[];runtime=[];failures=[];receipts=[];rf=[];scenes={}
    for task in plan['tasks']:
        state=states[task['id']];job=read(task['job'])
        if task['family']=='outdoor':scenes[job['key']]=dict(key=job['key'],dataset=job['dataset'])
        if state['status']!='complete':
            failures.append(dict(id=task['id'],status=state['status'],attempts=state['attempts']))
            if task['kind']=='eval' and task['family']=='indoor':
                row=dict(dataset=job['dataset'],protocol=job['protocol'],scene=job['scene'],seed=job['seed'],method=job['method'],status=state['status'],metrics={})
                if job['protocol']!='rayfronts12':indoor.append(row)
                else:
                    for c in ('without_structure','with_structure'):rf.append(dict(row,condition=c))
            continue
        path=Path(state['output']);manifest=checked(state['manifest'])
        if manifest['status']!='complete':raise ValueError('receipt not complete')
        receipts.append(record(path/'manifest.json'))
        if task['kind']=='map':
            if manifest.get('smoke'):raise ValueError('smoke in full report')
            map_bytes=manifest.get('map',{}).get('bytes')
            if task['family']=='outdoor':
                checkpoint=path/'map/ovo_map.ckpt'
                map_bytes=checkpoint.stat().st_size if checkpoint.is_file() else manifest.get('reused_checkpoint',{}).get('bytes')
            runtime.append(dict(dataset=job['dataset'],scene=job.get('scene',job['key']),method=job['method'],seed=job['seed'],protocol=job.get('protocol','outdoor_v4'),
                wall_s=manifest.get('wall_s'),peak_rss_bytes=manifest.get('peak_rss_bytes'),peak_torch_vram_bytes=manifest.get('peak_torch_vram_bytes'),
                frames=len(job['selected_frames']),surface_points=manifest.get('surface_points'),map_bytes=map_bytes,
                map_bytes_scope='native checkpoint, excluding evaluation surfaces and debug files',
                timing_scope=manifest.get('timing_scope','mapping and export; includes load; excludes scoring'),reused=bool(manifest.get('reused_map') or manifest.get('reused_checkpoint'))))
            continue
        if task['family']=='indoor':
            base=dict(dataset=job['dataset'],protocol=job['protocol'],scene=job['scene'],seed=job['seed'],method=job['method'],status='success')
            if job['protocol']=='rayfronts12':
                for condition,rec in manifest['summaries'].items():
                    payload=checked(rec);m=payload['metrics'];frequencies=np.asarray(m['tp'])+np.asarray(m['fn'])
                    recalls=np.asarray(m['per_class_accuracy']);valid=frequencies>0
                    rf.append(dict(base,condition=condition,metrics=dict(semantic_miou=m['miou'],semantic_fmiou=m['fmiou'],semantic_accuracy=m['accuracy'],semantic_macc=float(recalls[valid].mean()) if valid.any() else None),raw=payload,source=rec))
            else:
                payload=checked(manifest['metrics']);metrics=dict(payload['metrics']);d=payload['instance_partition_diagnostics']['fragmentation_merge']
                metrics.update({k:d[k] for k in ('foreground_unlabeled_fraction','fragmentation_error','merge_error')})
                indoor.append(dict(base,metrics=metrics,raw=payload,source=manifest['metrics']))
            continue
        problems=audit.score_issue(path,Path(task['job']),job['key'],job['seed'],job['method'],Path('/runs/outdoor-baselines-full-v4-20260922/queries')/job['key']/'manifest.json',job['query_frames'])
        if problems:raise ValueError(problems)
        q=checked(manifest['aggregate']);ap=checked(manifest['ap']);availability=checked(manifest['ap_availability'])
        for identity in ('native','cc26'):
            for vocabulary in ('native','common13'):
                for radius in (.5,1.,2.):
                    condition=f'{identity}-{vocabulary}-{radius}m'
                    for scope in audit.RANGES:
                        metrics=audit.metric_payload(q,ap,identity,vocabulary,str(radius),scope)
                        strict_values,details=strict.strict_metrics(ap,availability,condition,scope,job['dataset'],vocabulary)
                        metrics.update(strict_values)
                        outdoor.append(dict(dataset=job['dataset'],scene=job['key'],seed=job['seed'],method='OVO-SLAM',identity=identity,vocabulary=vocabulary,radius_m=radius,range=scope,metrics=metrics,semantic_ap_availability=details))
            condition=f'{identity}-native-0.5m';sem=q[condition]['all']['semantic']
            for i,(cid,name) in enumerate(sorted(taxonomy(job['dataset'])[0].items())):
                classes.append(dict(dataset=job['dataset'],scene=job['key'],seed=job['seed'],method='OVO-SLAM',identity=identity,class_id=cid,class_name=name,iou=sem['class_iou'][i],recall=sem['class_recall'][i],target_points=sem['target_points'][i],instance=q[condition]['all']['instance_by_class'].get(str(cid))))
    indoor_aggregate={}
    for protocol,key in [('ovi8','replica_ovi8'),('ovi18_nyu40','scannet_ovi18_nyu40')]:
        rows=[r for r in indoor if r['protocol']==protocol];expected=sorted({r['scene'] for r in rows})
        indoor_aggregate[key]={m+' +CC26':indoor_summary([r for r in rows if r['method']==m],expected) for m in ('NACLIP-3D','Trident-3D','ConceptFusion')}
    rf_aggregate={}
    for condition in ('without_structure','with_structure'):
        rows=[r for r in rf if r['condition']==condition];expected=sorted({r['scene'] for r in rows})
        rf_aggregate[condition]={}
        for m in ('NACLIP-3D','Trident-3D','ConceptFusion'):
            a=indoor_summary([r for r in rows if r['method']==m],expected)
            rf_aggregate[condition][m]=dict(a,per_scene={s:{k:v['mean'] for k,v in x['metrics'].items()} for s,x in a['per_scene'].items()})
    specs=[dict(dataset=d,method='OVO-SLAM',identity=i,vocabulary=v,radius_m=r,range=s) for d in ('kitti360','semantickitti') for i in ('native','cc26') for v in ('native','common13') for r in (.5,1.,2.) for s in audit.RANGES]
    full=audit.summarize(outdoor,list(scenes.values()),specs=specs)
    eligible=read(ROOT/'reports/latest/outdoor_field_v1/full_sequences_20260930/gt_eligibility.json')['counts']
    selected=[s for key,s in scenes.items() if eligible[key]['eligible']]
    sub=audit.summarize(outdoor,selected,specs=[s for s in specs if s['vocabulary']=='native' and s['radius_m']==.5 and s['range']=='all'])
    artifacts={'indoor_aggregate.json':indoor_aggregate,'indoor_scene_wise.json':indoor,'rf12_aggregate.json':rf_aggregate,'rf12_scene_wise.json':rf,
        'outdoor_full_cohort.json':full,'outdoor_scene_wise.json':outdoor,'outdoor_aggregate_primary.json':[r for r in full if r['vocabulary']=='native' and r['radius_m']==.5],
        'outdoor_scene_wise_primary.json':[r for r in outdoor if r['vocabulary']=='native' and r['radius_m']==.5],
        'outdoor_gt_positive_instance_supplement.json':sub,'outdoor_class_scene_primary.json':classes,'runtime.json':runtime,'failures.json':failures,
        'execution_history.json':{'counts':dict(counts),'retried_tasks':[dict(id=key,**state) for key,state in states.items() if len(state['attempts'])>1],
            'environment_fixes':[record(p) for p in sorted(root.glob('source_lock.*.json'))],
            'bounded_cosine_parity':read(root/'bounded-cosine-parity.json') if (root/'bounded-cosine-parity.json').exists() else None}}
    for name,payload in artifacts.items():write_json(output/name,payload)
    figures=[]
    if not partial:
        figures=plot_comparisons(output,indoor_aggregate,full)
    write_json(output/'manifest.json',dict(status='partial' if partial else ('complete' if counts.get('complete')==len(plan['tasks']) else 'complete_with_failures'),counts=dict(counts),plan=record(root/'plan.json'),source_lock=record(root/'source_lock.json'),source=record(__file__),receipts=receipts,outputs=[record(output/name) for name in artifacts],
        figures=[record(p) for p in figures],scope='RayFronts released baseline encoders/mapping, OVI CC26 proxy instances; OVO native sparse-depth adapter. Not original-paper metric reproduction.'))
    print(json.dumps(dict(counts=counts,output=str(output))))


def plot_comparisons(output,indoor,outdoor):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    prior=read(ROOT/'reports/latest/indoor_ovi_protocol_v25/aggregate.json')
    files=[]
    for protocol,added in indoor.items():
        methods={m:prior[protocol][m] for m in ('ovi_tsdf','indoor_online_v25')};methods.update(added)
        fig,axes=plt.subplots(2,2,figsize=(13,9))
        for ax,key in zip(axes.flat,('semantic_miou','semantic_fmiou','instance_miou','instance_ap50')):
            names=list(methods);values=[methods[m]['aggregate'].get(key,{}).get('macro_mean') for m in names]
            ax.bar(range(len(names)),[v if v is not None else np.nan for v in values]);ax.set_xticks(range(len(names)),names,rotation=18,ha='right');ax.set_title(key+' (CC26: proxy identity)');ax.set_ylim(0,1)
        fig.suptitle(protocol+' / scene macro / seeds 0,1,2');fig.tight_layout()
        path=output/(protocol+'_comparison.png');fig.savefig(path,dpi=170);plt.close(fig);files.append(path)
    existing=read(ROOT/'reports/latest/outdoor_field_v1/full_sequences_20260930/aggregate_primary.json')
    for dataset in ('kitti360','semantickitti'):
        rows=[r for r in existing+outdoor if r['dataset']==dataset and r['vocabulary']=='native' and r['radius_m']==.5 and r['range']=='all' and r['identity']=='cc26']
        fig,axes=plt.subplots(2,2,figsize=(13,9))
        for ax,key in zip(axes.flat,('semantic_miou','semantic_fmiou','instance_miou','ap50')):
            values=[next(s['full_cohort'] for s in r['metrics'] if s['metric']==key) for r in rows]
            ax.bar(range(len(rows)),[v['mean'] if v else np.nan for v in values]);ax.set_xticks(range(len(rows)),[r['method'] for r in rows],rotation=20,ha='right');ax.set_title(key);ax.set_ylim(0,1)
            if not any(values):ax.text(.5,.5,'N/A: full-cohort metric undefined',transform=ax.transAxes,ha='center')
        fig.suptitle(dataset+' / full cohort / common CC26 / no missing-scene removal');fig.tight_layout()
        path=output/(dataset+'_comparison.png');fig.savefig(path,dpi=170);plt.close(fig);files.append(path)
    return files


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('/runs/missing-baselines-unified-20260930'));p.add_argument('--output',type=Path,required=True);p.add_argument('--partial',action='store_true')
    a=p.parse_args();collect(a.root,a.output,a.partial)
