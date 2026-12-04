#!/usr/bin/env python3
"""Validate the fixed three-scene TartanGround extension without remapping."""
import argparse
import csv
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import yaml

from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.unified_candidate import ROOT, SUITE, digest

RUNS=Path('/runs/outdoor-unified-20260915')
CONFIG=ROOT/'configs/benchmark/tartanground_unified_u1_three_v1.json'


def read(path):return json.loads(Path(path).read_text())


def scene_aggregate(rows,scenes):
    """Never silently average just the successful subset."""
    out={}
    for method in sorted({r['method'] for r in rows}):
        selected=[next((r for r in rows if r['scene']==s and r['method']==method),None) for s in scenes]
        if any(r is None or r.get('metrics') is None for r in selected):
            out[method]=dict(status='incomplete',scene_count=sum(r is not None and r.get('metrics') is not None for r in selected))
            continue
        metrics={}
        indices=np.random.default_rng(0).integers(0,len(scenes),(10000,len(scenes)))
        for key in ('semantic_miou','semantic_fmiou','semantic_macc','semantic_accuracy'):
            values=np.asarray([r['metrics'][key] for r in selected],float)
            metrics[key]=dict(mean=float(values.mean()),scene_std=float(values.std(ddof=1)),
                scene_bootstrap95=np.percentile(values[indices].mean(axis=1),[2.5,97.5]).tolist())
        out[method]=dict(status='complete',scene_count=len(scenes),metrics=metrics,seed_std=None)
    return out


def plot_surface_error(scene,run,output,plt,method='U1'):
    """Only visualize saved official-aligned predictions; no second evaluator."""
    from matplotlib.colors import ListedColormap
    with np.load(run/'evaluation/official_aligned_prediction.npz') as z:
        xyz=z['xyz'];gt=z['ground_truth'];pred=z['prediction']
    # Plot a deterministic subset for readability; scores always use all points.
    chosen=np.arange(len(gt))
    if len(chosen)>50000:chosen=chosen[np.linspace(0,len(chosen)-1,50000).astype(int)]
    xyz=xyz[chosen];gt=gt[chosen];pred=pred[chosen]
    colors=np.random.default_rng(17).uniform(.12,.9,(int(max(gt.max(),pred.max()))+1,3));colors[0]=(.7,.7,.7)
    fig,axs=plt.subplots(3,2,figsize=(11,10),sharex='col',sharey='col')
    for col,axes in enumerate(((0,2),(0,1))):
        for row,(label,values) in enumerate((('GT semantic',gt),(method+' semantic',pred),('Error / correct / ignored',np.where(gt==0,0,np.where(gt==pred,1,2))))):
            ax=axs[row,col]
            cmap=ListedColormap(colors) if row<2 else ListedColormap(['gray','seagreen','crimson'])
            vertical=xyz[:,axes[1]] if col==0 else -xyz[:,axes[1]]
            ax.scatter(xyz[:,axes[0]],vertical,c=values,cmap=cmap,vmin=0,vmax=len(colors)-1 if row<2 else 2,s=.3,rasterized=True)
            ax.set(title=label,ylabel='World Z (m)' if col==0 else 'Height = -world Y (m)',aspect='equal')
        axs[-1,col].set_xlabel('World X (m)')
    fig.suptitle(scene+' — same GT surface / colors; XZ top and X(-Y) height views (RDF frame)')
    fig.tight_layout();fig.savefig(output/f'surface-errors-{scene}.png',dpi=170);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'reports/latest/outdoor_unified_candidates/tartan_three')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('u1_report',ROOT/'scripts/report-outdoor-unified-candidate.py')
    report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)
    cfg=read(CONFIG);old=read(ROOT/'reports/latest/outdoor_three_fullscene/scene_wise.json')['rows']
    rows=[];failures=[];contracts=[];diagnostics={}
    for lane in ('tartan-extra-lane.json','tartan-extra-lane-r2.json','tartan-extra-lane-r3.json','findanything-tartan-extra-lane.json'):
        if (RUNS/lane).exists():failures.extend(dict(lane=lane,**f) for f in read(RUNS/lane)['failures'])
    for scene,entry in cfg['scenes'].items():
        run=Path(entry.get('reuse',str(RUNS/f'full-{scene}')))
        row=dict(scene=scene,method='GMMap-U1',status='pending',frames=entry['expected_frames'],metrics=None)
        rows.append(row)
        status=run/'unified_status.json'
        if status.exists():
            state=read(status);row.update(status=state['status'],source=record(status))
            if state['status']=='failed':failures.extend(dict(scene=scene,**f) for f in state['failures'])
            if state['status']=='complete':
                try:
                    manifest=read(run/'manifest.json');contract=manifest['unified_contract'];scope=contract['scope']
                    if manifest['failures'] or manifest['selected_frames']!=list(range(0,entry['end'],11)):
                        raise ValueError('incomplete or different mapping frame list')
                    if contract['candidate']!='U1' or contract['gt_in_mapping'] or contract['smoke_frames']:
                        raise ValueError('not the frozen sensor-only full candidate')
                    if contract['base_resolved_sha']!=digest(read(ROOT/'configs/benchmark/outdoor_unified_u1_v1.json')):
                        raise ValueError('base parameter hash mismatch')
                    if scope['scene']!=scene or scope['max_depth_m']!=100 or scope['expected_frames']!=entry['expected_frames']:
                        raise ValueError('different sensor scope')
                    if record(scope['ground_truth'])['sha256']!=scope['ground_truth_sha256']:
                        raise ValueError('GT artifact changed')
                    row['metrics']=report.finite(report.evaluate_metrics('tartanground',run,scope=scope))
                    row.update(status='validated_complete',sources=[record(run/f) for f in
                        ('manifest.json','resolved_config.json','scene_metrics.json','evaluation/summary.json')],
                        resources=report.compact_resources(read(run/'scene_metrics.json')['gmmap']))
                    contracts.append(contract)
                    timing=read(run/'frame_timing.json')
                    row['timing']={k:dict(mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.percentile(v,95)))
                        for k in ('frame_processing_wall_s','frame_input_s','segmentation_s','gmmap_integration_s','online_instance_s','object_language_bank_s')
                        for v in [[t[k] for t in timing if k in t]] if v}
                    report.plot_ellipsoids(scene,run,a.output)
                    plot_surface_error(scene,run,a.output,report.plt)
                    fig,ax=report.plt.subplots(figsize=(8,3));ax.plot([t['frame_processing_wall_s'] for t in timing])
                    ax.set(xlabel='Selected frame',ylabel='Mapping time (s)',title=scene+' (cached frontend; not end-to-end)')
                    fig.tight_layout();fig.savefig(a.output/f'timing-{scene}.png',dpi=140);report.plt.close(fig)
                except Exception as e:
                    row.update(status='validation_failed',metrics=None);failures.append(dict(scene=scene,error=str(e)))
        if scene=='Downtown':
            rows.extend(dict(r,scene=scene) for r in old if r['scene']=='tartanground_Downtown_P0000')
        else:
            baseline=dict(scene=scene,method='RayFronts',status='pending',metrics=None,frames=entry['expected_frames'])
            rows.append(baseline)
            ray=RUNS/f'rayfronts-{scene}'/'TartanAirDataset'/scene
            if (ray/'semseg_final_summary_results.csv').exists():
                try:
                    c=yaml.safe_load((ray/'cfg.yaml').read_text());d=c['dataset']
                    if (d['scene_name'],d['sequence'],d['frame_skip'],d['depth_cutoff'],c['k'])!=(scene,'P0000',10,100,5):
                        raise ValueError('RayFronts sensor/evaluation config mismatch')
                    if c['classes_to_eval'] or c['classes_to_ignore']:raise ValueError('unexpected class filter')
                    lane=read(RUNS/'tartan-extra-lane.json')
                    stage=next(s for s in lane['stages'] if s['scene']==scene and s['name']=='rayfronts')
                    if stage['status']!='complete':raise ValueError('RayFronts did not exit successfully')
                    log=Path(stage['log']['path']).read_text()
                    reported=[int(v) for v in re.findall(r'\[\s*(\d+)\]\s+miou=',log)]
                    if not reported or reported[-1]!=entry['expected_frames']:raise ValueError('RayFronts final frame count mismatch')
                    with (ray/'semseg_final_summary_results.csv').open() as f:s=next(csv.DictReader(f))
                    with (ray/'semseg_final_class_results.csv').open() as f:classes=list(csv.DictReader(f))
                    baseline.update(status='validated_complete',seed=c['seed'],metrics=dict(
                        semantic_miou=float(s['miou']),semantic_fmiou=float(s['fmiou']),semantic_accuracy=float(s['acc']),
                        semantic_macc=float(np.mean([float(t['tp'])/(float(t['tp'])+float(t['fn'])) for t in classes if float(t['tp'])+float(t['fn'])>0])),
                        class_iou={t['label']:float(t['iou']) for t in classes},instance=None),
                        sources=[record(ray/f) for f in ('cfg.yaml','semseg_final_summary_results.csv','semseg_final_class_results.csv','semseg_gt.pt')])
                    if row['metrics'] and record(ray/'semseg_gt.pt')['sha256']!=scope['ground_truth_sha256']:
                        raise ValueError('methods use different GT surface')
                except Exception as e:
                    baseline.update(status='validation_failed',metrics=None);failures.append(dict(scene=scene,method='RayFronts',error=str(e)))
            for method in ('OVI-adapted','FindAnything-adapted'):
                rows.append(dict(scene=scene,method=method,status='pending_full_run',metrics=None,
                    reason='No validated identical step11 full run; old step12 runs not substituted'))
            find_row=rows[-1];evaluation=RUNS/f'findanything-{scene}-evaluation'
            if (evaluation/'summary.json').exists():
                try:
                    source=RUNS/f'findanything-{scene}-surface/manifest.json';export=read(source)
                    if export['frames']!=entry['expected_frames'] or export['selected_frames']!=list(range(0,entry['end'],11)):
                        raise ValueError('FindAnything full step11 frame mismatch')
                    if export['gt_used'] or not export['native_instance_ids']:raise ValueError('invalid native FindAnything source')
                    gt=ray/'semseg_gt.pt'
                    s=read(evaluation/'summary.json')
                    if s['artifacts']['ground_truth']['sha256']!=record(gt)['sha256'] or s['protocol']!=dict(knn_k=5,voxel_m=1.):
                        raise ValueError('FindAnything evaluation protocol mismatch')
                    surface=RUNS/f'findanything-{scene}-surface/surface.npz'
                    if s['artifacts']['prediction']['sha256']!=record(surface)['sha256']:
                        raise ValueError('FindAnything prediction changed')
                    metrics=s['metrics']
                    find_row.update(status='validated_complete',metrics=dict(semantic_miou=metrics['miou'],
                        semantic_fmiou=metrics['fmiou'],semantic_accuracy=metrics['accuracy'],
                        semantic_macc=float(np.mean([t/(t+f) for t,f in zip(metrics['tp'],metrics['fn']) if t+f>0])),
                        per_class_iou=metrics['per_class_iou'],instance=None),
                        sources=[record(source),record(evaluation/'summary.json')],
                        note='Official native object mapper/eSAM/CLIP, provided RGB-D and GT poses; no stereo frontend required')
                    find_row.pop('reason',None)
                except Exception as e:
                    find_row.update(status='validation_failed',metrics=None);failures.append(dict(scene=scene,method='FindAnything-adapted',error=str(e)))
        report.plot_class_comparison(scene,report.finite(rows),a.output)
        rayrow=next((r for r in rows if r['scene']==scene and r['method']=='RayFronts' and r['metrics']),None)
        if row['metrics'] and rayrow:
            sem=read(run/'evaluation/summary.json')['metrics'];names=list(rayrow['metrics']['class_iou'])
            if len(names)!=len(sem['tp']):raise ValueError('diagnostic class ordering length mismatch')
            mass=np.sum(np.asarray(sem['tp'])+np.asarray(sem['fn']));classes=[]
            for i,name in enumerate(names):
                tp,fp,fn=(sem[k][i] for k in ('tp','fp','fn'));iou=sem['per_class_iou'][i]
                ref=rayrow['metrics']['class_iou'][name]
                classes.append(dict(name=name,gt_points=tp+fn,predicted_points=tp+fp,tp=tp,fp=fp,fn=fn,
                    frequency=(tp+fn)/mass,iou=iou,rayfronts_iou=ref,
                    delta=None if iou is None or ref is None else iou-ref,
                    zero_diagnosis='absent_GT' if tp+fn==0 else 'no_predictions' if tp+fp==0 else 'all_predictions_wrong' if tp==0 else 'nonzero'))
            diagnostics[scene]=classes
    if contracts and any(len({c[k] for c in contracts})!=1 for k in ('candidate','base_resolved_sha','policy_sha')):
        raise ValueError('mixed candidate contracts')
    result=dict(suite=record(CONFIG),rows=rows,failures=failures,per_class_diagnostics=diagnostics,aggregate=scene_aggregate(rows,list(cfg['scenes'])),
        limitation='Three selected DEVELOPMENT trajectories, one seed per method; bootstrap resamples scenes, not seeds. No persistent 3D instance GT; instance N/A.')
    report.write(a.output/'scene_wise.json',report.finite(result))
    lines=['# TartanGround: one U1 candidate, three complete trajectory scopes','',
        '| Scene | Method | Status | mIoU | f-mIoU | mAcc | OA |', '|---|---|---|---:|---:|---:|---:|']
    for row in rows:
        m=row['metrics'] or {};vals=[m.get(k) for k in ('semantic_miou','semantic_fmiou','semantic_macc','semantic_accuracy')]
        lines.append('| '+' | '.join([row['scene'],row['method'],row['status']]+['N/A' if v is None else f'{v:.5f}' for v in vals])+' |')
    lines+=['',result['limitation'],'','All methods use step11, depth100m, k5 and the same GT surface within each scene. Different frontends are full-system comparisons, not backend-only ablations.',
        'Downtown=103, ConstructionSite=57, AbandonedCable=145 selected frames; whole registered P0000 trajectories, not short-prefix tests.',
        'Missing methods/scenes are not silently excluded from aggregates. Full timing, map bytes and bootstrap are in scene_wise.json.']
    (a.output/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(u1=[{k:r[k] for k in ('scene','status','metrics')} for r in rows if r['method']=='GMMap-U1'],failures=failures)))


if __name__=='__main__':main()
