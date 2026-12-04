#!/usr/bin/env python3
"""Validated complete-scene development results; missing candidates stay missing."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
from gmmapro.evaluation.field_suite import BASE, DEV, states, output
from gmmapro.evaluation.outdoor_full import taxonomy
from gmmapro.outdoor.field_replay import atomic_json, digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--control',action='append',default=[],metavar='NAME=ROOT',
                   help='explicit independent development control; absent scenes stay pending')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    spec=importlib.util.spec_from_file_location('report',Path(__file__).with_name('report-outdoor-field.py'))
    report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)
    sys.path.insert(0,'/data/external/kitti360Scripts')
    tasks=states(args.root);sources=[];rows=[];classes=[];pending=[]
    for scene in DEV:
        dataset=scene.rsplit('-',1)[0];tax,_,_=taxonomy(dataset)
        queries=BASE/'queries'/scene/'manifest.json';query_sha=digest(queries)
        frames=len(json.loads(queries.read_text())['frames'])
        methods=[]
        for name,task in tasks.items():
            if task['scene']!=scene or task['operation'] not in ('score_reference','score'):continue
            params=task['params'];method=params.get('base',params.get('variant','selected'))
            if task['status']!='complete':
                pending.append(dict(scene=scene,method=method,status=task['status']));continue
            methods.append((method,output(args.root,name)/'evaluation'))
        methods += [(method,BASE/'evaluation'/f'{scene}-{method}-s0') for method in
                    ('OVI','RayFronts','NACLIP-3D','Trident-3D','ConceptFusion')]
        for specification in args.control:
            name,folder=specification.split('=',1);directory=Path(folder)/scene/'evaluation'
            manifest=directory/'manifest.json'
            if manifest.exists() and json.loads(manifest.read_text()).get('status')=='complete':
                methods.append((name,directory))
            else:
                pending.append(dict(scene=scene,method=name,status='missing_or_incomplete_independent_control'))
        for method,path in methods:
            manifest=json.loads((path/'manifest.json').read_text())
            if manifest['status']!='complete' or manifest['evaluated_frames']!=frames:
                raise ValueError('not a complete matching scene: '+str(path))
            provenance=manifest.get('signature',manifest)
            if provenance['queries']['sha256']!=query_sha:raise ValueError('query protocol mismatch')
            for key,filename in [('aggregate','aggregate.json'),('ap','ap_aggregate.json')]:
                if digest(path/filename)!=manifest[key]['sha256']:raise ValueError('modified scores')
            sources.append(dict(scene=scene,method=method,path=str(path),manifest_sha256=digest(path/'manifest.json')))
            aggregate=json.loads((path/'aggregate.json').read_text())
            for identity in ('native','cc26'):
                key=identity+'-native-0.5m'
                if key not in aggregate:continue
                for band in ('all','0-10m','10-20m','20-40m','40-80m'):
                    rows.append(dict(scene=scene,method=method,identity=identity,seed=0,range=band,
                                     metrics=report.metrics(path,identity,scope=band)))
                quality=aggregate[key]['all'];sem=quality['semantic'];conf=np.asarray(sem['confusion'])
                names=list(tax.values())+['unknown']
                for i,(class_id,name) in enumerate(tax.items()):
                    # Confusion rows are prediction, columns are ground truth.
                    errors=conf[:,i].copy();errors[i]=0
                    order=np.argsort(-errors,kind='stable')[:3]
                    classes.append(dict(scene=scene,method=method,identity=identity,class_id=int(class_id),name=name,
                        iou=sem['class_iou'][i],recall=sem['class_recall'][i],target_points=sem['target_points'][i],
                        top_errors=[dict(predicted=names[int(j)],points=int(errors[j])) for j in order if errors[j]>0],
                        instance=quality['instance_by_class'].get(str(class_id))))
    atomic_json(args.output/'scene_wise.json',rows);atomic_json(args.output/'per_class.json',classes)
    atomic_json(args.output/'manifest.json',dict(status='development_partial_not_full_suite',sources=sources,pending=pending,
        independent_controls=args.control,
        source_root=str(args.root),protocol='v4 static observed 80m, 0.5m publication / 5NN / 0.5m radius, native vocabulary',
        limitation='two exposed development sequences seed0; no final main-table CI; native and CC26 separate'))
    text=['# 完整开发序列阶段结果（不是全序列最终主表）','',
          '仅收录已完整结束并通过来源/hash检查的场景。固定v4协议；seed 0。',
          'CC26 是语义-only方法的统一实例适配，不是原论文原生实例能力。',
          '缺失候选见 manifest.json，N/A不填零。完整距离带和全部指标见 scene_wise.json。','',
          '|场景|方法|实例类型|sem mIoU|sem f-mIoU|inst mIoU|AP25|AP50|AP75|',
          '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        if row['range']!='all':continue
        v=row['metrics'];fmt=lambda x:'N/A' if x is None or not np.isfinite(x) else f'{x:.4f}'
        text.append('|'+ '|'.join([row['scene'],row['method'],row['identity']]+[fmt(v[k]) for k in
             ('semantic_miou','semantic_fmiou','instance_miou','ap25','ap50','ap75')])+'|')
    (args.output/'README.md').write_text('\n'.join(text)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for scene in DEV:
        selected=[r for r in rows if r['scene']==scene and r['range']=='all' and
                  (r['identity']=='native' or r['method'] in ('RayFronts','NACLIP-3D','Trident-3D','ConceptFusion'))]
        tax,_,_=taxonomy(scene.rsplit('-',1)[0]);names=list(tax.values());matrix=[]
        for row in selected:
            matrix.append([next(c['iou'] for c in classes if c['scene']==scene and c['method']==row['method']
                         and c['identity']==row['identity'] and c['name']==name) for name in names])
        fig,ax=plt.subplots(figsize=(max(12,len(names)*.65),max(4,len(selected)*.45)))
        im=ax.imshow(matrix,vmin=0,vmax=1,cmap='viridis');fig.colorbar(im,ax=ax,label='semantic IoU')
        ax.set_xticks(range(len(names)));ax.set_xticklabels(names,rotation=60,ha='right')
        ax.set_yticks(range(len(selected)));ax.set_yticklabels([r['method'] for r in selected])
        for i,row in enumerate(matrix):
            for j,value in enumerate(row):ax.text(j,i,f'{value:.2f}',ha='center',va='center',fontsize=7,
                                                  color='white' if value<.5 else 'black')
        ax.set_title(scene+' / full registered sequence / seed 0 / development only')
        fig.tight_layout();fig.savefig(args.output/(scene+'-class-iou.png'),dpi=150);plt.close(fig)


if __name__=='__main__':main()
