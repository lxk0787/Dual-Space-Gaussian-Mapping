#!/usr/bin/env python3
"""Validate and report the complete ConceptFusion primary-condition rerun."""
import hashlib
import functools
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

ROOT = Path('/root/gmmappro')
OLD = Path('/runs/outdoor-baselines-full-v4-20260922')
RUN = Path('/runs/ral-cf-supplement-20261118')
REPORT = ROOT/'reports/latest/ral_cf_supplement_20261118'
CONDITION = 'cc26-native-0.5m'
RANGES = ('all', '0-10m', '10-20m', '20-40m', '40-80m')


def module(name):
    path = ROOT/'scripts'/f'{name}.py'
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec); spec.loader.exec_module(obj)
    return obj


sys.path.insert(0, str(ROOT/'src'))
from gmmapro.outdoor.findanything_gt_input import record as raw_record
from gmmapro.evaluation.outdoor_full import taxonomy
@functools.lru_cache(maxsize=None)
def record(path): return raw_record(path)
audit = module('audit-outdoor-field-final-report')
strict = module('audit-field-semantic-ap-availability')
reporter = module('report-converged-full-evaluation')


def read(path): return json.loads(path.read_text())
def verify(rec):
    actual = record(rec['path'])
    if actual['sha256'] != rec['sha256']: raise ValueError('hash mismatch: '+rec['path'])


def main():
    rows=[]; receipts=[]; failures=[]; cohorts={scope:[] for scope in RANGES}
    upstream = subprocess.check_output(['git','-C','/data/external/RayFronts','rev-parse','HEAD'], text=True).strip()
    source_path=ROOT/'scripts/requery-cf-supplement.py'
    source_bytes=source_path.read_bytes()
    earlier_bytes=source_bytes.replace(b'torch.set_num_threads(1)',b'torch.set_num_threads(2)')
    if earlier_bytes==source_bytes: raise ValueError('cannot reconstruct initial readout source')
    allowed_source_hashes={hashlib.sha256(source_bytes).hexdigest(),hashlib.sha256(earlier_bytes).hexdigest()}
    for seq in range(11):
        scene=f'semantickitti-{seq:04d}'; per_scope={scope:[] for scope in RANGES}
        for seed in range(3):
            short=f'{scene}-s{seed}'; name=f'{scene}-ConceptFusion-s{seed}'
            try:
                job_path=OLD/'jobs'/f'{name}.json'; job=read(job_path)
                old=OLD/'mapping'/name/'attempt-1/native'; prior=read(old/'manifest.json')
                req=read(RUN/'requery'/short/'manifest.json'); directory=RUN/'evaluation'/short
                sm=read(directory/'manifest.json'); qm=read(OLD/'queries'/scene/'manifest.json')
                expected_split='official-validation' if seq==8 else 'official-training'
                if job['dataset']!='semantickitti' or job['seed']!=seed or job['method']!='ConceptFusion' or job['split']!=expected_split: raise ValueError('job mismatch')
                if prior['seed']!=seed or prior['selected_frames']!=job['selected_frames'] or prior['full_job']['sha256']!=record(job_path)['sha256']: raise ValueError('mapping protocol mismatch')
                if prior['upstream_commit']!=upstream or prior['voxel_m']!=.5 or prior['vox_accum_period']!=1: raise ValueError('mapping configuration mismatch')
                verify(prior['config'])
                for checkpoint in prior['checkpoints']: verify(checkpoint)
                if prior.get('mapping_reused'):
                    verify(prior['reused_map']); verify(prior['reused_manifest'])
                    if req['map']['sha256']!=prior['reused_map']['sha256']: raise ValueError('reused mapping hash mismatch')
                if prior['surface']['sha256']!=req['old_surface']['sha256']: raise ValueError('old surface hash mismatch')
                if sm['status']!='complete' or req['status']!='complete' or req['nonfinite_scores']!=0: raise ValueError('incomplete or invalid result')
                if req['source']['sha256'] not in allowed_source_hashes: raise ValueError('unknown readout source version')
                if sm['job_sha256']!=record(job_path)['sha256'] or sm['evaluated_frames']!=len(qm['frames']) or qm['frames']!=job['query_frames'] or qm['input_hash']!=job['input_hash']: raise ValueError('query mismatch')
                for key in ('map','old_surface','old_manifest','surface'): verify(req[key])
                for key in ('source','queries','aggregate','ap','surface','ap_availability','confidence_audit'): verify(sm[key])
                if sm['source']['sha256']!=req['surface']['sha256']: raise ValueError('requery source mismatch')
                confidence=read(directory/'confidence_audit.json')
                if confidence['nonfinite_points']!=0: raise ValueError('invalid common surface confidence')
                quality=read(directory/'aggregate.json'); ap=read(directory/'ap_aggregate.json'); availability=read(directory/'ap_availability.json')
                if set(quality)!={CONDITION} or set(ap)!={CONDITION}: raise ValueError('condition mismatch')
                for scope in RANGES:
                    m=audit.metric_payload(quality,ap,'cc26','native',.5,scope)
                    fixed,_=strict.strict_metrics(ap,availability,CONDITION,scope,'semantickitti','native'); m.update(fixed)
                    m['semantic_instance_ap75'],_=strict.strict_semantic_ap(ap[CONDITION][scope],availability[CONDITION][scope],taxonomy('semantickitti')[1],('0.75',))
                    thresholds=[str(round(x,2)) for x in np.arange(.5,.96,.05)]
                    v=[ap[CONDITION][scope]['agnostic'].get(t) for t in thresholds]
                    m['apall']=float(np.mean(v)) if all(x is not None and np.isfinite(x) for x in v) else None
                    gt=availability[CONDITION][scope]['agnostic']['0.5']['gt_count']
                    per_scope[scope].append(gt)
                    rows.append(dict(dataset='semantickitti',scene=scene,seed=seed,method='ConceptFusion',identity='cc26',vocabulary='native',radius_m=.5,range=scope,metrics=m,gt_instance_count=gt,score_manifest=record(directory/'manifest.json'),requery_manifest=record(RUN/'requery'/short/'manifest.json')))
                receipts.append(dict(scene=scene,seed=seed,job=record(job_path),mapping_manifest=record(old/'manifest.json'),query_manifest=record(OLD/'queries'/scene/'manifest.json'),requery_manifest=record(RUN/'requery'/short/'manifest.json'),score_manifest=record(directory/'manifest.json')))
            except Exception as e: failures.append(dict(scene=scene,seed=seed,error=repr(e)))
        for scope,gts in per_scope.items():
            if len(gts)==3:
                if any((x>0)!=(gts[0]>0) for x in gts): failures.append(dict(scene=scene,range=scope,error='inconsistent GT eligibility across seeds'))
                elif gts[0]>0: cohorts[scope].append(scene)
    if failures or len(receipts)!=33 or len(rows)!=165:
        (RUN/'report_blockers.json').write_text(json.dumps(dict(failures=failures,receipts=len(receipts),rows=len(rows)),indent=2)+'\n')
        raise ValueError('incomplete supplement; report not published')
    result={}; all_scenes=[f'semantickitti-{i:04d}' for i in range(11)]
    for scope in RANGES:
        scoped=[r for r in rows if r['range']==scope]
        # No-GT scenes are inapplicable for AP, not silent missing cells.
        summaries={}
        for metric in sorted(scoped[0]['metrics']):
            instance_metric=metric in ('instance_miou','instance_fmiou','ap25','ap50','ap75','apall','semantic_instance_ap25','semantic_instance_ap50','semantic_instance_ap75','semantic_instance_apall')
            cohort=cohorts[scope] if instance_metric else all_scenes
            if not cohort:
                summaries[metric]=dict(full_cohort=None,excluded_no_gt=all_scenes);continue
            one=[dict(scene=r['scene'],seed=r['seed'],metrics={metric:r['metrics'][metric]}) for r in scoped if r['scene'] in cohort]
            summaries[metric]=reporter.strict_summary(one,cohort)[metric]
            summaries[metric]['excluded_no_gt']=[s for s in all_scenes if s not in cohort]
        result[scope]=summaries
    if len(cohorts['all'])!=10 or 'semantickitti-0001' in cohorts['all']: raise ValueError('unexpected all-range AP cohort')
    table_keys=('instance_miou','ap25','ap50','ap75','semantic_miou','semantic_fmiou','semantic_macc','semantic_instance_ap25','semantic_instance_ap50','semantic_instance_apall')
    table_metrics={k:result['all'][k]['full_cohort']['mean'] if result['all'][k]['full_cohort'] is not None else None for k in table_keys}
    if any(v is None for v in table_metrics.values()): raise ValueError('a registered Table IV metric is unavailable')
    weights=next(Path('/checkpoints/RayFronts/HF/hub/models--laion--CLIP-ViT-L-14-laion2B-s32B-b82K/snapshots').glob('*/open_clip_pytorch_model.bin'))
    provenance=RUN/'provenance'; provenance.mkdir(exist_ok=True)
    earlier_source=provenance/'requery-cf-supplement-2threads.py'; earlier_source.write_bytes(earlier_bytes)
    sources=[weights,ROOT/'configs/benchmark/outdoor_static_unified_v2.lock.json',ROOT/'scripts/requery-cf-supplement.py',ROOT/'scripts/evaluate-cf-supplement-primary.py',ROOT/'scripts/run-cf-supplement-batch.py',ROOT/'scripts/evaluate-outdoor-full-baseline.py',ROOT/'src/gmmapro/evaluation/outdoor_full.py',ROOT/'scripts/report-cf-supplement.py',Path('/data/external/RayFronts/rayfronts/image_encoders/prompt_templates.py'),Path('/data/external/RayFronts/rayfronts/image_encoders/conceptfusion.py'),Path('/data/external/RayFronts/scripts/eval_utils.py'),Path('/data/external/RayFronts/rayfronts/utils.py')]
    manifest=dict(status='complete',dataset_split='SemanticKITTI official training sequences 00-07,09-10 plus official validation sequence 08; not a held-out test split',expected_scene_seeds=33,actual_scene_seeds=len(receipts),scope=CONDITION,range_cohorts=cohorts,receipts=receipts,sources=[record(p) for p in sources],initial_readout_source=record(earlier_source),readout_source_note='Initial seq00 readouts used two CPU threads; later runs used one. The preserved source versions differ only in torch.set_num_threads.',upstream_commit=upstream,python=sys.version,numpy=np.__version__,platform=platform.platform(),seed_note='Three mapping seeds are paired replicates of each scene, not independent scenes; bootstrap samples scenes after seed averaging.',reuse='Each seed independently re-queried from its own hash-verified frozen map; no cross-seed metric reuse.', failures=[])
    REPORT.mkdir(parents=True,exist_ok=True)
    for filename,value in (('scene_seed.json',rows),('aggregate.json',dict(table_metrics=table_metrics,ranges=result)),('manifest.json',manifest)):
        (REPORT/filename).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    (REPORT/'README.md').write_text('# ConceptFusion SemanticKITTI supplement\n\nValidated 33 scene-seed runs, 11 scenes, primary cc26-native-0.5m and all five distance ranges. Instance mIoU, f-mIoU and AP use only scenes with eligible GT instances in each range; all-range excludes sequence 0001. Semantic and panoptic metrics retain the full 11-scene cohort. No failed or missing runs were omitted. Each map and its frozen observation manifest were validated by hash; original runs are unchanged. Raw predictions and complete manifests remain under /runs/ral-cf-supplement-20261118.\n\nUndefined cosine for zero or non-finite feature vectors is mapped to unknown, excluded within each original 100,000-point denoising chunk. Valid features use the official RayFronts score and denoising code unchanged. Semantic predictions and every metric are recomputed. Bootstrap is 10,000 scene resamples, seed 0, after averaging the three mapping seeds within each scene. Those seeds are paired replicates, not independent scenes. Individual scene/seed values and per-metric missingness are in the JSON files. No thresholds were tuned.\n')
    print('validated complete',len(receipts), 'scene-seed jobs')

if __name__=='__main__': main()
