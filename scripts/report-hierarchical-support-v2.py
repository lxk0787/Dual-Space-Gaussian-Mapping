#!/usr/bin/env python3
"""Validated two-scene development report, including unsuccessful candidates."""
import argparse
import importlib.util
import shutil
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gmmapro.outdoor.field_replay import atomic_json,digest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('hierarchy_report',ROOT/'scripts/report-hierarchical-support-development.py')
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
read=h.h.read
OLD=ROOT/'reports/latest/hierarchical_observed_support_20261009'


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    previous=read(OLD/'scene_wise.json');rows=[];sources={};classes=read(OLD/'semantic_classes.json')
    for row in previous:
        if row['method'] in ('reference','cell-gated'):
            row=dict(row);row['method']='original' if row['method']=='reference' else 'v1-cell';rows.append(row)
    for scene,folder in [('office0','office0-both'),('kitti360-0000','kitti360-both'),('kitti360-0000','kitti360-guard-only')]:
        root=a.runs/folder;manifest=read(root/'manifest.json')
        if manifest['status']!='complete':raise ValueError('incomplete '+str(root))
        result=read(root/'result.json')
        for path,sha in result['sources'].items():
            if digest(path)!=sha:raise ValueError('input changed: '+path)
        for path,sha in manifest['source_sha256'].items():
            if digest(ROOT/path)!=sha:raise ValueError('code changed: '+path)
        if scene=='office0':
            full=read(root/'scene_metrics.json');metrics=h.normalize(result['metrics'],full)
            classes[scene]['v2']={k:v['iou'] for k,v in full['semantic_per_class'].items()}
        else:
            evaluation=read(root/'evaluation/manifest.json');reference=read(h.h.REF/scene/'evaluation/manifest.json')
            if evaluation['signature']['queries']!=reference['signature']['queries']:raise ValueError('changed evaluation queries')
            for key in ('aggregate','ap','ap_availability'):
                if digest(evaluation[key]['path'])!=evaluation[key]['sha256']:raise ValueError('score artifact mutation')
            metrics=h.normalize(result['metrics'])
            if folder=='kitti360-both':
                from gmmapro.evaluation.outdoor_full import taxonomy
                tax,_,_=taxonomy('kitti360')
                scores=read(root/'evaluation/aggregate.json')['native-native-0.5m']['all']['semantic']['class_iou']
                classes[scene]['v2']=dict(zip([tax[k] for k in sorted(tax)],scores))
        method='v2-guard-only' if folder.endswith('guard-only') else 'v2'
        before=next(r['metrics'] for r in rows if r['scene']==scene and r['method']=='v1-cell')
        rows.append(dict(scene=scene,method=method,metrics=metrics,query_s=result['query_s'],source=str(root),
            delta_from_v1={k:None if metrics[k] is None or before[k] is None else metrics[k]-before[k] for k in h.METRICS}))
        sources[str(root)]=dict(manifest=manifest,config=read(root/'resolved_config.json'))
    reuse=read(a.runs/'identity_reuse.json')
    if not reuse['all_prediction_arrays_exact']:raise ValueError('unsafe score reuse')
    for path,sha in reuse['source_sha256'].items():
        if digest(path)!=sha:raise ValueError('reuse source changed')
    rows.append(dict(scene='kitti360-0000',method='v2-identity-only',metrics=h.normalize(reuse['metrics']['all']),
        source=reuse['evaluation_source'],evaluation_reused=True,pointwise_parity=True))
    memory=read(a.runs/'packed-parity/result.json');packed_manifest=read(a.runs/'packed-parity/manifest.json')
    if packed_manifest['status']!='complete' or not all(memory[k] for k in ('all_receipts_exact','restore_exact','frozen_published_model_exact')):
        raise ValueError('receipt parity failed')
    for path,sha in packed_manifest['source'].items():
        if digest(path)!=sha:raise ValueError('receipt code changed')
    benchmark=read(a.runs/'query_benchmark.json')
    if digest(ROOT/'src/gmmapro/core/observed_surface.py')!=benchmark['source_sha256']:raise ValueError('benchmark code changed')
    for filename,value in [('scene_wise.json',rows),('semantic_classes.json',classes),('provenance.json',sources),
            ('packed_receipts.json',memory),('query_benchmark.json',benchmark),('identity_reuse.json',reuse)]:
        atomic_json(a.output/filename,value)
    tests={}
    for name,filename in [('python','tests-final.xml'),('gmmap_cpu','ctest.xml')]:
        path=a.runs/filename;xml=ET.parse(path).getroot()
        suites=[xml] if xml.tag=='testsuite' else list(xml.iter('testsuite'))
        counts={key:sum(int(s.get(key,0)) for s in suites) for key in ('tests','failures','errors','skipped')}
        if counts['failures'] or counts['errors']:raise ValueError('regression tests failed')
        tests[name]=dict(counts=counts,source=str(path),sha256=digest(path))
    import scipy
    atomic_json(a.output/'validation_environment.json',dict(tests=tests,python=sys.version,platform=platform.platform(),
        numpy=np.__version__,scipy=scipy.__version__,execution='CPU; CUDA_VISIBLE_DEVICES empty; no new GPU jobs',
        upstream={name:subprocess.check_output(['git','-C',str(ROOT/'third_party'/name),'rev-parse','HEAD'],text=True).strip() for name in ('OVI-MAP','GMMap')}))
    atomic_json(a.output/'summary.json',dict(status='complete',default_promoted=False,
        conditions=['office0 frozen 200-frame model readout','KITTI full955 frozen query frames',
            '955-frame complete causal receipt replay','no fresh frontend/geometry or end-to-end FPS'],
        failures=[dict(path=str(p.parent),manifest=read(p)) for p in a.runs.glob('*/manifest.json') if read(p)['status']=='failed'],
        statistics={r['scene']+'/'+r['method']:{k:dict(mean=v,scene_std=0.,seed_std=None,n_scenes=1,n_seeds=1,
            scene_bootstrap_95ci=[v,v],ci_informative=False) for k,v in r['metrics'].items() if v is not None} for r in rows},
        decision='keep packed receipt option and cell-first dev candidate; semantic override still not promoted'))
    fig,axes=plt.subplots(1,2,figsize=(15,4.7),layout='constrained')
    fields=['instance_miou','ap25','ap50','semantic_miou','semantic_fmiou','semantic_instance_ap50']
    for ax,scene in zip(axes,('office0','kitti360-0000')):
        selected=[r for r in rows if r['scene']==scene and r['method']!='v2-guard-only']
        width=.8/len(selected)
        for j,r in enumerate(selected):ax.bar(np.arange(len(fields))+width*(j-(len(selected)-1)/2),[r['metrics'][k] for k in fields],width,label=r['method'])
        ax.set_xticks(range(len(fields)),['inst mIoU','AP25','AP50','sem mIoU','sem f-mIoU','SI AP50'],rotation=25)
        ax.set_ylim(0,.8);ax.set_title(scene);ax.legend(fontsize=8)
    h.save(fig,a.output,'metrics.png')
    fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for ax,(scene,data) in zip(axes,classes.items()):
        names=sorted(data['reference'],key=lambda n:abs(data['v2'][n]-data['reference'][n]),reverse=True)[:16]
        for j,key in enumerate(('reference','cell-gated','v2')):
            ax.barh(np.arange(len(names))+(j-1)*.25,[data[key][c] for c in names],.24,label=key)
        ax.set_yticks(range(len(names)),names);ax.invert_yaxis();ax.set_xlim(0,1);ax.set_title(scene);ax.legend()
    h.save(fig,a.output,'semantic_classes.png')
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for j,key in enumerate(('legacy','cell_first')):
        axes[0].bar(np.arange(2)+(j-.5)*.3,[benchmark['scenes'][s]['timings'][key]['mean'] for s in ('office0','kitti360-0000')],.3,label=key)
    axes[0].set_xticks([0,1],['office0','KITTI0000']);axes[0].set_ylabel('CPU query seconds / 300k points');axes[0].legend()
    axes[1].bar(['dictionary','packed'],[memory[k]/1e6 for k in ('dictionary_value_owned_bytes','packed_value_owned_bytes')])
    axes[1].set_ylabel('MB owned receipt values (keys excluded)')
    t=read(a.runs/'packed-parity/timing.json')
    for name in ('dictionary','packed'):axes[2].plot([r[name] for r in t],label=name,alpha=.7)
    axes[2].set_xlabel('selected frame');axes[2].set_ylabel('support update seconds (no geometry/frontend)');axes[2].legend()
    h.save(fig,a.output,'performance_memory.png')
    # Geometry is exactly unchanged; reuse the verified ellipsoid visualizations
    # explicitly, not render them as a new reconstruction.
    copied={}
    for scene in ('office0','kitti360-0000'):
        name=scene+'_ellipsoid_rows.png';shutil.copy2(OLD/name,a.output/name);copied[name]=dict(source=str(OLD/name),sha256=digest(OLD/name),geometry_unchanged=True)
        plot_semantics(scene,a.runs,a.output)
    atomic_json(a.output/'reused_visualizations.json',copied)
    atomic_json(a.output/'historical_baseline_context.json',read(OLD/'historical_baseline_context.json'))
    print(dict(report=str(a.output),rows=len(rows),receipt_values_saved=memory['dictionary_value_owned_bytes']-memory['packed_value_owned_bytes']),flush=True)


def plot_semantics(scene,runs,out):
    from plyfile import PlyData
    if scene=='office0':
        source=Path('/runs/indoor-v25-responsibility-decoder-full200-dev/gmmap_ovi_instance_gmm/office0/seed-0')
        meta=read(source/'scene_metrics.json')['inputs'];gt=PlyData.read(meta['gt_semantic'])['vertex']
        xyz=np.column_stack([gt[k] for k in ('x','y','z')]);dimensions=[0,2]
        predictions=[gt['label'],PlyData.read(meta['pred_semantic'])['vertex']['label']]
        for root in (Path('/runs/hierarchical-observed-support-dev-20261009/office0-cell'),runs/'office0-both'):
            predictions.append(PlyData.read(root/'postprocessed/semantic_map_gt.ply')['vertex']['label'])
    else:
        from gmmapro.evaluation.outdoor_full import taxonomy
        tax,_,mapper=taxonomy('kitti360')
        q=read(Path('/runs/outdoor-baselines-full-v4-20260922/queries')/scene/'manifest.json');idx=len(q['packets'])//2;frame=q['frames'][idx]
        with np.load(q['packets'][idx]['path']) as z:
            xyz=z['query_xyz'];truth=mapper(z['gt_semantic_raw'])
            keep=z['observed_mask']&z['static_mask']&(z['ranges_m']<=80)&np.isin(truth,list(tax))
        predictions=[truth];dimensions=[0,1]
        for root in (h.h.REF/scene,Path('/runs/hierarchical-observed-support-dev-20261009/kitti360-0000-cell'),runs/'kitti360-both'):
            with np.load(root/f'evaluation/predictions/native/{frame:06d}-0.5m.npz') as z:predictions.append(z['semantic'])
        xyz=xyz[keep];predictions=[r[keep] for r in predictions]
    selected=np.linspace(0,len(xyz)-1,min(45000,len(xyz)),dtype=int)
    label_ids=np.unique(np.concatenate(predictions));palette=np.r_[plt.get_cmap('tab20').colors,plt.get_cmap('tab20b').colors,plt.get_cmap('tab20c').colors]
    if len(label_ids)>len(palette):palette=plt.get_cmap('hsv')(np.arange(len(label_ids))/len(label_ids))[:,:3]
    fig,axes=plt.subplots(2,2,figsize=(12,10),layout='constrained')
    for ax,label,title in zip(axes.flat,predictions,('GT','Original','v1 cell gate','v2 cell-first + ownership guard')):
        colors=palette[np.searchsorted(label_ids,label[selected])]
        ax.scatter(xyz[selected,dimensions[0]],xyz[selected,dimensions[1]],c=colors,s=.6)
        ax.set_aspect('equal');ax.set_title(title);ax.set_xlabel('world '+'XYZ'[dimensions[0]]);ax.set_ylabel('world '+'XYZ'[dimensions[1]])
    fig.suptitle(scene+' same view and non-repeating semantic palette (display subsampling only)')
    h.save(fig,out,scene+'_semantic_qualitative.png')


if __name__=='__main__':main()
