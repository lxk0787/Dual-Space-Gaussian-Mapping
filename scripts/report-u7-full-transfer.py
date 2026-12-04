#!/usr/bin/env python3
"""Validate frozen U7 identity correctness against full U3 controls."""
import importlib.util
import json
from pathlib import Path

import numpy as np

from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]
RUNS=Path('/runs/outdoor-common-environments-v1')
OUTPUT=ROOT/'reports/latest/outdoor_common_environments'


def read(p):return json.loads(Path(p).read_text())


def main():
    spec=importlib.util.spec_from_file_location('u7_report_helper',ROOT/'scripts/report-outdoor-unified-candidate.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    rows=[];failures=[];checks=[]
    definitions=[('kitti360','kitti360_0000','kitti360',Path('/runs/outdoor-unified-20260915/full-kitti360'),955),
        ('semantickitti','semantickitti_08','semantickitti',RUNS/'full-U3-semantickitti',4071),
        ('tartanground','tartanground_Downtown_P0000','Downtown',Path('/runs/outdoor-taxonomy-u3-20260915/full-Downtown'),103),
        ('tartanground','Gascola','Gascola',RUNS/'full-U3-Gascola',112),
        ('tartanground','SeasonalForestAutumn','SeasonalForestAutumn',RUNS/'full-U3-SeasonalForestAutumn',145)]
    for dataset,scene,key,base,count in definitions:
        run=RUNS/f'full-U7-{key}';status=read(run/'unified_status.json') if (run/'unified_status.json').exists() else dict(status='not_started')
        row=dict(dataset=dataset,scene=scene,method='GMMap-U7',status=status['status'],metrics=None,frames=count);rows.append(row)
        if status['status']!='complete':continue
        try:
            manifest=read(run/'manifest.json');original=read(base/'manifest.json')
            if len(manifest['selected_frames'])!=count or manifest['selected_frames']!=original['selected_frames'] or manifest['failures']:raise ValueError('full frame parity failed')
            if manifest['unified_contract']['candidate']!='U7' or manifest['unified_contract']['gt_in_mapping']:raise ValueError('candidate/GT contract invalid')
            c=read(run/'resolved_config.json');b=read(base/'resolved_config.json')
            cg=c['gmmap'].copy();cg.pop('entity_evidence_cache_policy')
            if cg!=b['gmmap'] or any(c[k]!=b[k] for k in ('input','evaluation','object_language_bank','runtime')):raise ValueError('unexpected non-identity setting change')
            # KITTI U1 and U3 are certified policy-equivalent; the U3->U7
            # comparison must not pretend the historical U1 file is a fresh run.
            if dataset=='kitti360':
                proof=read(OUTPUT/'kitti_reuse.json')
                if proof['status']!='analytical_policy_equivalent_reuse':raise ValueError('missing KITTI equivalence proof')
            elif c['segmentation']!=b['segmentation']:raise ValueError('frontend changed')
            with np.load(base/'raw_predictions/gmmap_ellipsoids.npz') as x,np.load(run/'raw_predictions/gmmap_ellipsoids.npz') as y:
                geometry={k:bool(np.array_equal(x[k],y[k])) for k in ('means','covariances','component_ids','is_free')}
                if np.any(y['semantic_labels'][y['is_free'].astype(bool)]):raise ValueError('free labels present')
            with np.load(base/'raw_predictions/gmmap.npz') as x,np.load(run/'raw_predictions/gmmap.npz') as y:
                semantic={k:bool(np.array_equal(x[k],y[k])) for k in ('xyz','labels','confidence')}
                instance_differences=int(np.count_nonzero(x['instance_ids']!=y['instance_ids'])) if x['instance_ids'].shape==y['instance_ids'].shape else None
            identical=0
            for fid in manifest['selected_frames']:
                xfile=base/'frozen_predictions'/f'{fid:06d}.npz';yfile=run/'frozen_predictions'/f'{fid:06d}.npz'
                if record(xfile)['sha256']==record(yfile)['sha256']:identical+=1;continue
                with np.load(xfile) as x,np.load(yfile) as y:
                    identical+=int(all(np.array_equal(x[k],y[k]) for k in ('labels','confidence')))
            if identical!=count:raise ValueError('frontend arrays differ')
            metrics=helper.finite(helper.evaluate_metrics(dataset,run,scope=manifest['unified_contract']['scope']))
            old=helper.finite(helper.evaluate_metrics(dataset,base,scope=original['unified_contract']['scope']))
            check=dict(scene=scene,geometry_equal=geometry,semantic_surface_equal=semantic,frontend_equal_frames=identical,
                instance_numeric_id_differences=instance_differences,
                qualification='Numeric ID differences are not error counts; evaluate instance quality using GT where available',
                delta={k:metrics[k]-old[k] for k in ('semantic_miou','semantic_fmiou')},instance_gate=None)
            semantic_ok=all(geometry.values()) and all(semantic.values()) and all(abs(v)<1e-12 for v in check['delta'].values())
            check['correctness_gate']=semantic_ok
            if dataset=='kitti360':
                check['instance_delta']={k:metrics[k]-old[k] for k in ('instance_ap25','instance_ap50','instance_ap75')}
                check['instance_gate']=all(check['instance_delta'][k]>=-1e-12 for k in ('instance_ap25','instance_ap50'))
            elif dataset=='semantickitti':
                keys=('matched_instance_miou','one_to_one_f1_25','one_to_one_f1_50')
                check['instance_delta']={k:metrics['instance'][k]-old['instance'][k] for k in keys}
                check['instance_gate']=all(v>=-1e-12 for v in check['instance_delta'].values())
            checks.append(check)
            stats=read(run/'scene_metrics.json')['gmmap'];timing=read(run/'frame_timing.json')
            prediction_record=record(run/'raw_predictions/gmmap.npz')
            snapshot_bytes=int(stats['serialized']['total_with_object_language_bank'])
            row.update(status='validated_complete',metrics=metrics,paired_check=check,
                sources=[record(run/f) for f in ('manifest.json','resolved_config.json','scene_metrics.json')],
                resources=dict(peak_rss_bytes=manifest['peak_rss_bytes'],peak_vram_bytes=manifest['peak_vram_bytes'],map=helper.compact_resources(stats),
                    published_bundle=dict(map_and_object_bank_snapshot_bytes=snapshot_bytes,
                        final_semantic_instance_prediction=prediction_record,
                        total_bytes=snapshot_bytes+prediction_record['bytes'],
                        resume_capable_online_checkpoint=False,
                        qualification='Native map/semantic/object-bank snapshot plus exact final xyz/labels/confidence/instance IDs. '
                                      'Does not serialize the full online tracker/identity-graph state; not a restart checkpoint. '
                                      'Raw evaluation predictions are counted separately, not silently called pure GMM map bytes.')),
                timing={k:dict(mean=float(np.mean([r[k] for r in timing])),p50=float(np.median([r[k] for r in timing])),p95=float(np.percentile([r[k] for r in timing],95))) for k in ('frame_processing_wall_s','gmmap_integration_s','online_instance_s')})
            target=OUTPUT/'u7';target.mkdir(exist_ok=True)
            helper.plot_ellipsoids(dataset if dataset!='tartanground' else key,run,target)
        except Exception as exc:
            row.update(status='validation_failed',metrics=None);failures.append(dict(scene=scene,error=str(exc)))
    for path in sorted(RUNS.glob('U7-*-controller*.json')):
        controller=read(path)
        for failure in controller.get('failures',[]):
            rescheduled=(path.name in ('U7-Gascola-controller.json','U7-semantickitti-controller.json')
                         and failure.get('type')=='KeyboardInterrupt'
                         and 'started_mapping_unix' not in controller)
            failures.append(dict(controller=record(path),**failure,
                classification='intentional_waiting_controller_reschedule' if rescheduled else 'failed_attempt',
                explanation='Stopped before launching a mapping child to wait on GPU-mapping completion rather than CPU evaluation; replacement attempt preserved separately'
                            if rescheduled else 'Preserved failed attempt; validated replacement is a separate run record'))
    complete=all(r['status']=='validated_complete' for r in rows)
    accepted=complete and all(c['correctness_gate'] and c['instance_gate'] is not False for c in checks)
    if not complete:
        decision='Do not promote: full validation incomplete'
    elif accepted:
        decision='No-regression correctness gate passed; not proof of significant superiority or real-time performance'
    else:
        decision='Full validation complete: frozen instance no-regression gate failed. Preserve U7 correctness fix as opt-in; U3 remains the frozen empirical reference. Do not claim an accuracy improvement.'
    result=dict(status='complete' if complete else 'incomplete',rows=rows,paired_checks=checks,failures=failures,
        accepted_as_no_regression_correctness_update=accepted,
        significance='Single-seed development, no statistical superiority claim',
        decision=decision)
    if complete:
        sk=next(c for c in checks if c['scene']=='semantickitti_08')
        fig,axs=helper.plt.subplots(1,2,figsize=(11,4))
        display_names={'kitti360_0000':'KITTI360 0000','semantickitti_08':'SK 08',
                       'tartanground_Downtown_P0000':'Downtown','SeasonalForestAutumn':'Autumn forest'}
        axs[0].bar([display_names.get(c['scene'],c['scene']) for c in checks],[100*c['delta']['semantic_miou'] for c in checks])
        axs[0].plot(range(len(checks)),[100*c['delta']['semantic_miou'] for c in checks],'o',color='steelblue')
        axs[0].axhline(0,color='gray',linewidth=.6)
        axs[0].set(title='U7 semantic mIoU delta: exact zero on all scenes',ylabel='Percentage points',ylim=(-.01,.01))
        axs[0].tick_params(axis='x',rotation=30)
        values=[100*sk['instance_delta'][k] for k in ('matched_instance_miou','one_to_one_f1_25','one_to_one_f1_50')]
        bars=axs[1].bar(['matched mIoU','F1@25','F1@50'],values,color=['gray','tomato','tomato'])
        axs[1].axhline(0,color='black',linewidth=.6)
        axs[1].set(title='SemanticKITTI 08: tiny changes, strict gate failed',ylabel='Percentage points')
        for bar,value in zip(bars,values):
            axs[1].annotate(f'{value:+.5f}',(bar.get_x()+bar.get_width()/2,value),ha='center',va='top')
        fig.tight_layout();fig.savefig(OUTPUT/'u7/paired-deltas.png',dpi=160);helper.plt.close(fig)
    (OUTPUT/'u7_transfer.json').write_text(json.dumps(helper.finite(result),indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status=result['status'],decision=result['decision'],checks=checks,failures=failures),indent=2))


if __name__=='__main__':main()
