#!/usr/bin/env python3
"""Post-audit correction for semantic-instance AP missingness propagation."""
import argparse
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np

from gmmapro.evaluation.outdoor_full import taxonomy
from gmmapro.outdoor.field_replay import atomic_json,digest


ROOT=Path(__file__).resolve().parents[1]
LOCKED_AUDIT=ROOT/'scripts/audit-outdoor-field-final-report.py'
FIELD_AUDIT=ROOT/'src/gmmapro/evaluation/field_report_audit.py'
APALL_THRESHOLDS=tuple(str(round(value,2)) for value in np.arange(.5,.96,.05))
COMMON_THINGS=(9,10,11,12,13)


def load_locked_audit():
    spec=importlib.util.spec_from_file_location('locked_final_audit',LOCKED_AUDIT)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def read(path):return json.loads(Path(path).read_text())


def finite(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and np.isfinite(value)


def record(path):
    path=Path(path);return dict(path=str(path.resolve()),sha256=digest(path))


def strict_semantic_ap(ap_scope,availability_scope,classes,thresholds):
    """Macro over GT-present classes; any unavailable required cell nulls it."""
    details=[];class_values=[]
    for class_id in map(str,classes):
        ap_class=ap_scope.get(class_id) if isinstance(ap_scope,dict) else None
        available_class=availability_scope.get(class_id) if isinstance(availability_scope,dict) else None
        issues=[];gt_counts=[];values=[]
        for threshold in thresholds:
            availability=(available_class or {}).get(threshold) if isinstance(available_class,dict) else None
            if not isinstance(availability,dict) or not finite(availability.get('gt_count')):
                issues.append(dict(threshold=threshold,reason='missing_gt_availability'));continue
            raw_gt=availability['gt_count']
            if raw_gt<0 or int(raw_gt)!=raw_gt:
                issues.append(dict(threshold=threshold,reason='invalid_gt_count'));continue
            gt=int(raw_gt);gt_counts.append(gt)
            if gt==0:continue
            # Historical validated baselines predate the event availability
            # sidecar. Their hash-bound class GT count and aggregate AP still
            # distinguish absent classes from unavailable GT-present classes.
            # Do not invent an unavailable-observation count for those runs.
            if availability.get('legacy_aggregate_presence_only') is not True:
                unavailable=availability.get('unavailable_observations')
                if (not finite(unavailable) or unavailable<0 or int(unavailable)!=unavailable):
                    issues.append(dict(threshold=threshold,reason='invalid_unavailable_count'))
                elif unavailable>0:issues.append(dict(threshold=threshold,reason='unavailable_observations',count=unavailable))
            value=(ap_class or {}).get(threshold) if isinstance(ap_class,dict) else None
            if not finite(value):issues.append(dict(threshold=threshold,reason='missing_or_nonfinite_ap'))
            else:values.append(float(value))
        if issues:
            details.append(dict(class_id=class_id,status='invalid',gt_counts=gt_counts,issues=issues));continue
        if not gt_counts or any(value!=gt_counts[0] for value in gt_counts):
            details.append(dict(class_id=class_id,status='invalid',gt_counts=gt_counts,
                issues=[dict(reason='inconsistent_gt_count')]));continue
        if gt_counts[0]==0:
            details.append(dict(class_id=class_id,status='excluded_no_gt',gt_count=0));continue
        if len(values)!=len(thresholds):
            details.append(dict(class_id=class_id,status='invalid',gt_count=gt_counts[0],
                issues=[dict(reason='incomplete_threshold_values')]));continue
        value=float(np.mean(values));class_values.append(value)
        details.append(dict(class_id=class_id,status='included',gt_count=gt_counts[0],value=value))
    invalid=[row for row in details if row['status']=='invalid']
    value=(float(np.mean(class_values)) if class_values and not invalid else None)
    return value,dict(status='available' if value is not None else
        ('unavailable' if invalid else 'no_gt_classes'),thresholds=list(thresholds),classes=details)


def strict_metrics(ap,availability,condition,scope,dataset,vocabulary):
    ap_scope=ap.get(condition,{}).get(scope,{});available_scope=availability.get(condition,{}).get(scope,{})
    classes=COMMON_THINGS if vocabulary=='common13' else taxonomy(dataset)[1]
    metrics={};details={}
    for name,thresholds in (('semantic_instance_ap25',('0.25',)),
                            ('semantic_instance_ap50',('0.5',)),
                            ('semantic_instance_apall',APALL_THRESHOLDS)):
        metrics[name],details[name]=strict_semantic_ap(ap_scope,available_scope,classes,thresholds)
    return metrics,details


def checked_manifest_record(manifest,key,path):
    path=Path(path);value=manifest.get(key)
    if (not isinstance(value,dict) or Path(value.get('path','')).resolve()!=path.resolve()
            or not path.is_file() or value.get('sha256')!=digest(path)):
        raise ValueError(key+' manifest record mismatch: '+str(path))


def verified_score(receipt):
    manifest_path=Path(receipt.get('manifest',''))
    if not manifest_path.is_file() or receipt.get('sha256')!=digest(manifest_path):
        raise ValueError('validated score manifest changed: '+str(manifest_path))
    manifest=read(manifest_path);directory=manifest_path.parent
    if manifest.get('status')!='complete':raise ValueError('score no longer complete: '+str(manifest_path))
    ap_path=directory/'ap_aggregate.json';availability_path=directory/'ap_availability.json'
    checked_manifest_record(manifest,'ap',ap_path)
    ap=read(ap_path)
    provenance=dict(manifest=record(manifest_path),ap_aggregate=record(ap_path))
    if 'ap_availability' in manifest or availability_path.exists():
        checked_manifest_record(manifest,'ap_availability',availability_path)
        provenance['ap_availability']=record(availability_path)
        available=read(availability_path)
    else:
        aggregate_path=directory/'aggregate.json'
        checked_manifest_record(manifest,'aggregate',aggregate_path)
        aggregate=read(aggregate_path);available={}
        for condition,scopes in ap.items():
            available[condition]={}
            for scope,classes in scopes.items():
                available[condition][scope]={}
                quality=aggregate.get(condition,{}).get(scope,{})
                for class_id,thresholds in classes.items():
                    if class_id=='agnostic':continue
                    count=quality.get('instance_by_class',{}).get(class_id,{}).get('gt_objects')
                    if not finite(count) or count<0 or int(count)!=count:
                        raise ValueError('legacy class GT count unavailable: '+str((condition,scope,class_id)))
                    available[condition][scope][class_id]={threshold:dict(gt_count=int(count),
                        legacy_aggregate_presence_only=True) for threshold in thresholds}
        provenance['legacy_gt_presence']=record(aggregate_path)
        provenance['availability_scope']='hash-bound aggregate GT objects and AP nullness; event-unavailability count not recorded'
    return ap,available,provenance


def validate_inputs(audit,report,root):
    audit,report,root=map(Path,(audit,report,root));completeness_path=audit/'completeness.json'
    required=(completeness_path,audit/'full_cohort.json',report/'scene_wise.json',
              report/'manifest.json',root/'plan.json',LOCKED_AUDIT,FIELD_AUDIT,
              Path(__file__).resolve())
    missing=[str(path) for path in required if not path.is_file()]
    if missing:raise ValueError('missing original audit/report sources: '+repr(missing))
    completeness=read(completeness_path)
    if completeness.get('status')!='complete':raise ValueError('original final audit is not complete')
    scene_path=report/'scene_wise.json'
    if completeness.get('report_scene_wise_sha256')!=digest(scene_path):
        raise ValueError('frozen report scene_wise differs from original audit')
    for path,value in completeness.get('source_hashes',{}).items():
        if not Path(path).is_file() or digest(path)!=value:raise ValueError('original audit source changed: '+path)
    plan_path=root/'plan.json';plan=read(plan_path)
    if len(plan.get('scenes',[]))!=20 or tuple(plan.get('seeds',()))!=(0,1,2):
        raise ValueError('root plan is not the registered 20-scene x 3-seed cohort')
    receipts=completeness.get('validated_score_manifests',[])
    if (completeness.get('expected_selected')!=60 or completeness.get('expected_baseline')!=300
            or completeness.get('selected_validated')!=60 or completeness.get('baseline_validated')!=300
            or len(receipts)!=360):raise ValueError('validated score receipt count mismatch')
    sources={str(path.resolve()):record(path) for path in required}
    return completeness,plan,read(scene_path),receipts,sources


def correct_rows(rows,receipts,scenes):
    valid_scenes={scene['key'] for scene in scenes};valid_methods={'selected','OVI','RayFronts',
        'NACLIP-3D','Trident-3D','ConceptFusion'}
    receipt_index={};score_sources=[]
    for receipt in receipts:
        key=(receipt.get('scene'),receipt.get('seed'),receipt.get('method'))
        if key in receipt_index:raise ValueError('duplicate validated score receipt: '+repr(key))
        ap,availability,provenance=verified_score(receipt);receipt_index[key]=(ap,availability)
        score_sources.append(dict(cohort=receipt.get('cohort'),scene=key[0],seed=key[1],method=key[2],**provenance))
    corrected=[];corrections=[]
    for original in rows:
        if original.get('scene') not in valid_scenes or original.get('method') not in valid_methods:continue
        key=(original['scene'],original['seed'],original['method'])
        if key not in receipt_index:raise ValueError('report row lacks validated score receipt: '+repr(key))
        condition=f"{original['identity']}-{original['vocabulary']}-{float(original['radius_m']):.1f}m"
        strict,details=strict_metrics(*receipt_index[key],condition,original['range'],
                                      original['dataset'],original['vocabulary'])
        row=dict(original);row['metrics']=dict(original['metrics'])
        for metric,value in strict.items():
            before=row['metrics'].get(metric)
            # Equivalent averaging orders can differ at machine epsilon. Keep
            # the already-audited finite value, not a fictitious tiny improvement.
            same=(before is None and value is None) or (finite(before) and finite(value)
                 and abs(before-value)<=1e-15)
            row['metrics'][metric]=before if same else value
            if not same:corrections.append(dict(dataset=row['dataset'],scene=row['scene'],seed=row['seed'],
                method=row['method'],identity=row['identity'],vocabulary=row['vocabulary'],
                radius_m=row['radius_m'],range=row['range'],metric=metric,before=before,after=value,
                availability=details[metric]))
        corrected.append(row)
    return corrected,corrections,score_sources


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resamples',type=int,default=10000);args=parser.parse_args()
    if args.resamples<1:raise ValueError('resamples must be positive')
    original,plan,rows,receipts,sources=validate_inputs(args.audit,args.report,args.root)
    corrected,corrections,score_sources=correct_rows(rows,receipts,plan['scenes'])
    locked=load_locked_audit();groups=locked.summarize(corrected,plan['scenes'],resamples=args.resamples)
    paired=locked.paired_full_cohort(corrected,plan['scenes'],resamples=max(args.resamples,100))
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    atomic_json(output/'scene_wise.json',corrected);atomic_json(output/'full_cohort.json',groups)
    atomic_json(output/'paired_24_family.json',paired)
    atomic_json(output/'corrections.json',dict(schema='semantic_instance_ap_availability_corrections_v1',
        policy=('Only gt_count==0 classes are excluded. Any required GT-present class threshold with missing, '
                'nonfinite or unavailable AP nulls the semantic-instance macro.'),
        apall_policy='mean 10 thresholds (.50:.05:.95) within each class, then mean GT-present classes',
        count=len(corrections),rows=corrections,validated_scores=score_sources))
    runtime=Path(args.audit)/'runtime.json'
    if runtime.is_file():
        sources[str(runtime.resolve())]=record(runtime)
        shutil.copyfile(runtime,output/'runtime.json')
        if digest(output/'runtime.json')!=sources[str(runtime.resolve())]['sha256']:
            raise ValueError('runtime changed while copying')
    corrected_hash=digest(output/'scene_wise.json')
    completeness=dict(schema='field_semantic_ap_post_audit_v1',status='complete',
        original_audit=dict(path=str(Path(args.audit).resolve()),completeness_sha256=digest(Path(args.audit)/'completeness.json'),
            status=original['status']),original_frozen_report=dict(path=str(Path(args.report).resolve()),
            scene_wise_sha256=original['report_scene_wise_sha256']),
        correction_count=len(corrections),report_scene_wise_sha256=corrected_hash,
        corrected_scene_wise_sha256=corrected_hash,source_hashes={key:value['sha256'] for key,value in sources.items()},
        expected_selected=original.get('expected_selected'),expected_baseline=original.get('expected_baseline'),
        selected_validated=original.get('selected_validated'),baseline_validated=original.get('baseline_validated'),
        validated_score_manifests=receipts,note='independent post-audit correction; frozen report and original audit are unchanged')
    atomic_json(output/'completeness.json',completeness)
    (output/'主表.md').write_text(locked.markdown(groups,completeness))
    atomic_json(output/'manifest.json',dict(status='complete',schema='field_semantic_ap_post_audit_v1',
        original_sources=sorted(sources.values(),key=lambda row:row['path']),
        outputs={path.name:digest(path) for path in output.iterdir() if path.is_file()}))
    return 0


if __name__=='__main__':raise SystemExit(main())
