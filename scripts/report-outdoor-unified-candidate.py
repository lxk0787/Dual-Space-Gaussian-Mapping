#!/usr/bin/env python3
"""Validate full U1 outputs and compare with pinned, same-protocol references."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.unified_candidate import SCENES, SUITE, ROOT, SK_NAMES

RUNS=Path('/runs/outdoor-unified-20260915')


def read(path):return json.loads(Path(path).read_text())
def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def finite(value):
    if isinstance(value,dict):return {k:finite(v) for k,v in value.items()}
    if isinstance(value,list):return [finite(v) for v in value]
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def compact_resources(value):
    """Keep summary counters; per-object/per-component traces stay in /runs."""
    if isinstance(value,dict):return {k:compact_resources(v) for k,v in value.items()}
    if isinstance(value,list):
        if len(value)>100:return dict(record_count=len(value),details='See hashed raw scene_metrics.json')
        return [compact_resources(v) for v in value]
    return value


def evaluate_metrics(dataset,run,evaluation_root=None,scope=None):
    evaluation_root=run/'evaluation' if evaluation_root is None else evaluation_root
    if dataset=='kitti360':
        spec=importlib.util.spec_from_file_location('reference_report',ROOT/'scripts/report-outdoor-three-fullscene.py')
        helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
        m=read(evaluation_root/'scene_metrics.json')
        if m['status']!='complete' or m['windows']!=44:raise ValueError('incomplete KITTI official evaluation')
        out=helper.kitti_semantic(m['semantic_eval']['result'])
        inst=read(m['instance_eval']['result']);overlap=np.asarray(inst['overlaps']);ap=np.asarray(inst['resultApMatrix'])
        out.update(instance_ap=inst['averages']['allAp'],instance_ap25=inst['averages']['allAp25%'],
            instance_ap50=inst['averages']['allAp50%'],instance_ap75=float(np.nanmean(ap[0,:,np.flatnonzero(np.isclose(overlap,.75))])))
        return out
    if dataset=='semantickitti':
        m=read(run/'evaluation/metrics.json');api=m['official_api'];s=m['semantic_official']
        if m['frames']!=4071 or not api['ran'] or any(c['returncode'] for c in api['commands']):
            raise ValueError('incomplete SemanticKITTI official API')
        if not np.isclose(api['scores']['official_semantic']['iou_mean'],s['miou']):
            raise ValueError('official semantic mIoU mismatch')
        return dict(semantic_miou=s['miou'],semantic_fmiou=s['frequency_weighted_iou'],
            semantic_macc=s['mean_accuracy'],semantic_accuracy=s['accuracy'],
            per_class_iou=s['class_iou'],instance=m['instance_official_scan_macro'],
            panoptic=api['scores']['official_panoptic'],four_d_panoptic=api['scores']['four_d_panoptic'])
    m=read(run/'evaluation/summary.json');s=m['metrics']
    if scope is None:scope=read(SUITE)['scenes'][SCENES[dataset]]
    if m['artifacts']['ground_truth']['sha256']!=scope['ground_truth_sha256'] or m['protocol']!=dict(knn_k=5,voxel_m=1.):
        raise ValueError('TartanGround evaluation protocol mismatch')
    return dict(semantic_miou=s['miou'],semantic_fmiou=s['fmiou'],semantic_accuracy=s['accuracy'],
        semantic_macc=float(np.mean([t/(t+f) for t,f in zip(s['tp'],s['fn']) if t+f>0])),
        per_class_iou=s['per_class_iou'],instance=None)


def plot_ellipsoids(dataset,run,output):
    """Deterministic bird's-eye projection, with explicitly labelled world axes."""
    from matplotlib.patches import Ellipse
    axes=(0,1) if dataset=='kitti360' else (0,2)
    with np.load(run/'raw_predictions/gmmap_ellipsoids.npz') as z:
        means=z['means'];cov=z['covariances'];free=np.asarray(z['is_free'],bool)
    fig,axs=plt.subplots(2,1,figsize=(10,8),sharex=True,sharey=True)
    for ax,kind,color in zip(axs,(False,True),('tab:orange','tab:blue')):
        selected=np.flatnonzero(free==kind)
        if len(selected)>1000:selected=selected[np.linspace(0,len(selected)-1,1000).astype(int)]
        for i in selected:
            values,vectors=np.linalg.eigh(cov[i][np.ix_(axes,axes)])
            sizes=4*np.sqrt(np.maximum(values,0))
            v=vectors[:,1];angle=np.degrees(np.arctan2(v[1],v[0]))
            ax.add_patch(Ellipse(means[i,list(axes)],sizes[1],sizes[0],angle=angle,
                fill=False,edgecolor=color,lw=.35,alpha=.4))
        ax.autoscale_view();ax.set_aspect('equal',adjustable='box')
        ax.set_title(('Free' if kind else 'Occupied')+f' Gaussian projected 2σ contours: {len(selected)} displayed of {int(np.sum(free==kind))}')
        ax.set_ylabel('World '+('Y' if axes[1]==1 else 'Z')+' (m)')
    axs[-1].set_xlabel('World X (m)');fig.suptitle(dataset+' — bird’s-eye, not image coordinates')
    fig.tight_layout();fig.savefig(output/f'ellipsoids-{dataset}.png',dpi=160);plt.close(fig)


def plot_class_comparison(scene,rows,output,primary_method='GMMap-U1'):
    selected=[r for r in rows if r['scene']==scene and r['method'] in (primary_method,'RayFronts','FindAnything-adapted','FindAnything-StereoSmall-adapted','OVI-adapted') and r.get('metrics')]
    if not any(r['method']==primary_method for r in selected):return
    reference=next((r for r in selected if r['method']=='RayFronts'),None)
    if reference is None:return
    named=reference['metrics'].get('class_iou')
    if not named:return
    names=list(named)
    fig,ax=plt.subplots(figsize=(max(10,len(names)*.36),4))
    width=.8/len(selected);x=np.arange(len(names))
    for j,r in enumerate(selected):
        metrics=r['metrics'];values=metrics.get('class_iou')
        if values is None:
            values=metrics.get('per_class_iou')
            if not isinstance(values,list) or len(values)!=len(names):continue
            if scene=='semantickitti_08':
                by_name={n.replace(' ','-'):v for n,v in zip(SK_NAMES,values)}
                values=[by_name.get(n.replace(' ','-')) for n in names]
        else:values=[values.get(n) for n in names]
        ax.bar(x+(j-(len(selected)-1)/2)*width,[float('nan') if v is None else v for v in values],width,label=r['method'])
    ax.set_xticks(x);ax.set_xticklabels(names,rotation=65,ha='right')
    ax.set(ylabel='Semantic IoU',ylim=(0,1),title=scene+' — full registered trajectory');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(output/f'class-comparison-{scene}.png',dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'reports/latest/outdoor_unified_candidates')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    suite=read(SUITE);rows=[];failures=[];contracts=[]
    baseline_path=ROOT/'reports/latest/outdoor_three_fullscene/scene_wise.json'
    baselines=read(baseline_path)['rows']
    for dataset,scene in SCENES.items():
        run=RUNS/f'full-{dataset}';row=dict(scene=scene,method='GMMap-U1',status='pending',metrics=None)
        rows.append(row)
        status=run/'unified_status.json'
        if not status.exists():continue
        m=read(status);row['status']=m['status'];row['source']=record(status)
        if m['status']=='failed':failures.extend(m['failures']);continue
        if m['status']!='complete':continue
        try:
            manifest=read(run/'manifest.json');expected=suite['scenes'][scene]
            if len(manifest['selected_frames'])!=expected['expected_frames'] or manifest['failures']:
                raise ValueError('incomplete mapping manifest')
            if dataset=='kitti360' and manifest['selected_frames']!=read(Path(expected['frame_reference']))['selected_frames']:
                raise ValueError('changed KITTI frame IDs')
            if dataset!='kitti360' and manifest['selected_frames']!=list(range(expected['start'],expected['end'],expected['step'])):
                raise ValueError('changed source frame IDs')
            contracts.append(manifest['unified_contract'])
            row['metrics']=finite(evaluate_metrics(dataset,run))
            row['sources']=[record(run/f) for f in ('manifest.json','resolved_config.json','scene_metrics.json')]
            row['resources']=dict(peak_rss_bytes=manifest['peak_rss_bytes'],peak_vram_bytes=manifest['peak_vram_bytes'],
                wall_timing=manifest['wall_timing'],map=compact_resources(read(run/'scene_metrics.json')['gmmap']))
            row['status']='validated_complete'
            timing=read(run/'frame_timing.json');row['timing']={}
            for key in ('frame_processing_wall_s','frame_input_s','segmentation_s','gmmap_integration_s','online_instance_s','object_language_bank_s'):
                values=[x[key] for x in timing if key in x]
                if values:row['timing'][key]=dict(mean=float(np.mean(values)),p50=float(np.median(values)),p95=float(np.percentile(values,95)))
            fig,ax=plt.subplots(figsize=(8,3));ax.plot([x['frame_processing_wall_s'] for x in timing],lw=.7)
            ax.set(xlabel='Selected frame index',ylabel='Mapping pipeline seconds',title=scene+' (cached proposals; not end-to-end FPS)')
            fig.tight_layout();fig.savefig(a.output/f'timing-{dataset}.png',dpi=140);plt.close(fig)
            plot_ellipsoids(dataset,run,a.output)
        except Exception as e:
            row.update(status='validation_failed',metrics=None);failures.append(dict(scene=scene,error=str(e)))
    if contracts and any(len({c[k] for c in contracts})!=1 for k in ('candidate','base_resolved_sha','policy_sha')):
        raise ValueError('refusing report with mixed candidate contracts')
    rows += [r for r in baselines if r['method'] in ('RayFronts','FindAnything-adapted','OVI-adapted','GMMap-v22','GMMap-v56','GMMap-v17','NACLIP-3D','Trident-3D')]
    stereo_status=RUNS/'findanything-small-lane.json'
    retry=RUNS/'findanything-small-lane-r2.json'
    if retry.exists():stereo_status=retry
    if stereo_status.exists() and read(stereo_status)['status']=='complete':
        evaluation=RUNS/'findanything-small-evaluation'
        m=read(evaluation/'scene_metrics.json')
        if m['selected_frames']!=read(Path(suite['scenes']['kitti360_0000']['frame_reference']))['selected_frames']:
            raise ValueError('FindAnything stereo frame mismatch')
        rows.append(dict(scene='kitti360_0000',method='FindAnything-StereoSmall-adapted',status='validated_complete',
            metrics=finite(evaluate_metrics('kitti360',RUNS,evaluation)),
            sources=[record(stereo_status),record(evaluation/'scene_metrics.json')],
            note='User-approved existing Small weights, dense stereo + native mapping with GT poses; not default UniMatch stereo-SLAM'))
    result=dict(status='complete' if all(r['status']=='validated_complete' for r in rows[:3]) else 'in_progress',
        rows=rows,failures=failures,reference_registry=record(baseline_path),
        cross_dataset_macro=None,seed_std=None,bootstrap95=None,
        limitation='Full DEVELOPMENT scenes, seed0; native protocols differ, no pooled metric or significance claim; FindAnything adaptations separately qualified')
    write(a.output/'u1_scene_wise.json',finite(result))
    for scene in SCENES.values():plot_class_comparison(scene,finite(rows),a.output)
    lines=['# U1 full-scene comparison','',
        'U1 is one frozen candidate on all three scenes. Pending is not zero. Old GMMap versions are historical references, not one system.','',
        '| Scene | Method | Status | mIoU | f-mIoU | mAcc | OA |','|---|---|---|---:|---:|---:|---:|']
    fmt=lambda v:'N/A' if v is None else f'{v:.5f}'
    for scene in SCENES.values():
        for r in rows:
            if r['scene']!=scene:continue
            m=r['metrics'] or {}
            lines.append('| '+' | '.join([scene,r['method'],r['status']]+[fmt(m.get(k)) for k in ('semantic_miou','semantic_fmiou','semantic_macc','semantic_accuracy')])+' |')
    lines += ['', '## KITTI-360 instance AP (official building/car)', '',
        '| Method | AP25 | AP50 | AP75 | APall |','|---|---:|---:|---:|---:|']
    for r in rows:
        if r['scene']=='kitti360_0000':
            m=r['metrics'] or {}
            lines.append('| '+' | '.join([r['method']]+[fmt(m.get(k)) for k in ('instance_ap25','instance_ap50','instance_ap75','instance_ap')])+' |')
    lines += ['', '## SemanticKITTI instance / panoptic (F1 is not AP)', '',
        '| Method | Matched mIoU | F1@25 | F1@50 | F1@75 | PQ | LSTQ |','|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['scene']=='semantickitti_08':
            m=r['metrics'] or {};inst=m.get('instance') or {};pq=m.get('panoptic') or {};four=m.get('four_d_panoptic') or {}
            values=[inst.get('matched_instance_miou',inst.get('matched_miou'))]
            values += [inst.get('one_to_one_f1_'+k,inst.get('f1_'+k)) for k in ('25','50','75')]
            values += [pq.get('pq_mean',pq.get('pq')),four.get('lstq')]
            lines.append('| '+' | '.join([r['method']]+[fmt(v) for v in values])+' |')
    lines += ['','Downtown has no verified persistent instance GT: instance scores are N/A.',
        'Full instance metrics and per-class semantics, timing and resources: `u1_scene_wise.json`.',
        'KITTI FindAnything reference is sparse-LiDAR, SK is FoundationStereo-Small, Downtown is native RGB-D; not a uniform paper-stereo reproduction.',
        'Only two-frame engineering tests do not enter this table. No three-seed CI or held-out claims.']
    (a.output/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status=result['status'],u1=[{k:r[k] for k in ('scene','status','metrics')} for r in rows[:3]],failures=failures)))


if __name__=='__main__':main()
