#!/usr/bin/env python3
"""严格审计 frozen field 总报告，并生成不隐去缺失值的全 cohort 汇总。"""
import argparse
import json
from pathlib import Path

import numpy as np

from gmmapro.evaluation.field_report_audit import COMPARATORS, paired_full_cohort
from gmmapro.outdoor.field_replay import atomic_json, digest


SEEDS = (0, 1, 2)
IDENTITIES = {'selected': ('native', 'cc26'), 'OVI': ('native', 'cc26'),
              'RayFronts': ('cc26',), 'NACLIP-3D': ('cc26',),
              'Trident-3D': ('cc26',), 'ConceptFusion': ('cc26',)}
VOCABULARIES = ('native', 'common13')
RADII = (.5, 1., 2.)
RANGES = ('all', '0-10m', '10-20m', '20-40m', '40-80m')
METRICS = ('semantic_miou', 'semantic_fmiou', 'semantic_macc', 'semantic_oa',
           'instance_miou', 'instance_fmiou', 'ap25', 'ap50', 'ap75',
           'semantic_instance_ap25', 'semantic_instance_ap50', 'semantic_instance_apall',
           'fragment', 'merge', 'unlabeled', 'pq', 'sq', 'rq', 'points')
PRIMARY_METRICS = METRICS[:-1]


def read(path):
    return json.loads(Path(path).read_text())


def score_issue(directory, job_path, scene, seed, method, query_manifest, frames):
    """Validate both baseline and native-extension scorer manifest schemas."""
    directory, job_path, query_manifest = map(Path, (directory, job_path, query_manifest))
    issues=[]; manifest_path=directory/'manifest.json'
    if not manifest_path.is_file():return [dict(reason='missing_score_manifest',path=str(manifest_path))]
    manifest=read(manifest_path); job=read(job_path) if job_path.is_file() else None
    if manifest.get('status')!='complete':issues.append(dict(reason='score_not_complete',path=str(manifest_path)))
    if job is None:issues.append(dict(reason='missing_job',path=str(job_path)))
    elif (job.get('key')!=scene or job.get('seed')!=seed or job.get('method')!=method
          or job.get('query_frames')!=frames):issues.append(dict(reason='job_protocol_mismatch',path=str(job_path)))
    signature=manifest.get('signature',manifest)
    if job is not None and signature.get('job_sha256')!=digest(job_path):
        issues.append(dict(reason='job_hash_mismatch',path=str(job_path)))
    query=signature.get('queries',{})
    if (Path(query.get('path','')).resolve()!=query_manifest.resolve()
            or not query_manifest.is_file() or query.get('sha256')!=digest(query_manifest)):
        issues.append(dict(reason='query_hash_or_path_mismatch',path=str(query_manifest)))
    if manifest.get('evaluated_frames')!=len(frames):
        issues.append(dict(reason='evaluated_frame_count_mismatch',expected=len(frames),actual=manifest.get('evaluated_frames')))
    for key,name in (('aggregate','aggregate.json'),('ap','ap_aggregate.json')):
        record=manifest.get(key,{}); path=directory/name
        if (Path(record.get('path','')).resolve()!=path.resolve() or not path.is_file()
                or record.get('sha256')!=digest(path)):
            issues.append(dict(reason=key+'_hash_or_path_mismatch',path=str(path)))
    return issues


def group_specs(scenes):
    datasets=sorted({scene['dataset'] for scene in scenes})
    return [dict(dataset=dataset,method=method,identity=identity,vocabulary=vocabulary,
                 radius_m=radius,range=scope)
            for dataset in datasets for method,identities in IDENTITIES.items() for identity in identities
            for vocabulary in VOCABULARIES for radius in RADII for scope in RANGES]


def metric_payload(aggregate, ap_aggregate, identity, vocabulary, radius, scope):
    """Exact frozen reporter extraction, from already hash-validated JSON."""
    key=f'{identity}-{vocabulary}-{radius}m';q=aggregate.get(key,{}).get(scope)
    if q is None:return None
    ap=ap_aggregate[key][scope];agnostic=ap['agnostic'];classes=[v for k,v in ap.items() if k!='agnostic']
    def finite_mean(values):
        values=[value for value in values if value is not None and np.isfinite(value)]
        return float(np.mean(values)) if values else None
    semantic=q['semantic'];instance=q['instance'];diagnostic=q['diagnostics'];panoptic=q['panoptic']
    return dict(semantic_miou=semantic['miou'],semantic_fmiou=semantic['frequency_weighted_iou'],
        semantic_macc=semantic['mean_accuracy'],semantic_oa=semantic['accuracy'],instance_miou=instance['miou'],
        instance_fmiou=instance['f_miou'],ap25=agnostic['0.25'],ap50=agnostic['0.5'],ap75=agnostic['0.75'],
        semantic_instance_ap25=finite_mean([v['0.25'] for v in classes]),
        semantic_instance_ap50=finite_mean([v['0.5'] for v in classes]),
        semantic_instance_apall=finite_mean([v.get(str(round(x,2))) for v in classes for x in np.arange(.5,.96,.05)]),
        fragment=diagnostic['fragment_error_frame_mean'],merge=diagnostic['merge_error_frame_mean'],
        unlabeled=diagnostic['unlabeled_thing_frame_mean'],pq=panoptic['pq'],sq=panoptic['sq'],rq=panoptic['rq'],points=q['points'])


def numeric_summary(values, rng, resamples):
    values=np.asarray(values,float); draws=values[rng.randint(0,len(values),(resamples,len(values)))].mean(1)
    return dict(mean=float(values.mean()),std=float(values.std(ddof=1)) if len(values)>1 else 0.,
                ci95=np.quantile(draws,[.025,.975]).tolist(),scenes=len(values))


def recursively_equivalent(left, right):
    """JSON-shape equality where NaN represents the same nonfinite state."""
    if isinstance(left,dict) or isinstance(right,dict):
        return (isinstance(left,dict) and isinstance(right,dict) and left.keys()==right.keys()
                and all(recursively_equivalent(left[key],right[key]) for key in left))
    if isinstance(left,list) or isinstance(right,list):
        return (isinstance(left,list) and isinstance(right,list) and len(left)==len(right)
                and all(recursively_equivalent(a,b) for a,b in zip(left,right)))
    if left is None or right is None:return left is right
    try:
        if np.isscalar(left) and np.isscalar(right) and np.isnan(left) and np.isnan(right):return True
    except TypeError:
        pass
    return left==right


def report_source_issue(directory, record):
    directory=Path(directory)
    if record is None:return dict(reason='score_absent_from_frozen_report',path=str(directory))
    aggregate=directory/'aggregate.json';ap=directory/'ap_aggregate.json'
    missing=[str(path) for path in (aggregate,ap) if not path.is_file()]
    if missing:return dict(reason='frozen_report_source_artifact_missing',path=str(directory),missing=missing)
    if record.get('aggregate_sha256')!=digest(aggregate) or record.get('ap_sha256')!=digest(ap):
        return dict(reason='frozen_report_source_hash_mismatch',path=str(directory))
    return None


def summarize(rows, scenes, *, specs=None, metrics=METRICS, resamples=10000):
    """Seed mean first; any absent/nonfinite expected cell nulls the headline."""
    specs=group_specs(scenes) if specs is None else specs
    expected={(spec['dataset'],spec['method'],spec['identity'],spec['vocabulary'],spec['radius_m'],spec['range'])
              for spec in specs}
    index={};duplicates=[]
    for row in rows:
        group=(row['dataset'],row['method'],row['identity'],row['vocabulary'],row['radius_m'],row['range'])
        if group not in expected:continue
        key=group+(row['scene'],row['seed'])
        if key in index:duplicates.append(dict(group=group,scene=row['scene'],seed=row['seed']))
        else:index[key]=row.get('metrics',{})
    if duplicates:raise ValueError('duplicate report rows: '+repr(duplicates[:3]))
    rng=np.random.RandomState(0);result=[]
    for spec in specs:
        group=tuple(spec[key] for key in ('dataset','method','identity','vocabulary','radius_m','range'))
        expected_scenes=sorted(scene['key'] for scene in scenes if scene['dataset']==spec['dataset'])
        summaries=[]
        for metric in metrics:
            missing=[];full_scene=[];available_scene=[]
            for scene in expected_scenes:
                available=[]
                for seed in SEEDS:
                    record=index.get(group+(scene,seed))
                    value=None if record is None else record.get(metric)
                    if value is None or not np.isfinite(value):
                        missing.append(dict(scene=scene,seed=seed,reason='missing_row' if record is None else 'nonfinite_metric'))
                    else:available.append(float(value))
                if available:available_scene.append(float(np.mean(available)))
                if len(available)==len(SEEDS):full_scene.append(float(np.mean(available)))
            full=(numeric_summary(full_scene,rng,resamples)
                  if not missing and len(full_scene)==len(expected_scenes) and expected_scenes else None)
            available=(numeric_summary(available_scene,rng,resamples) if available_scene else None)
            summaries.append(dict(metric=metric,expected_scenes=len(expected_scenes),expected_seeds=list(SEEDS),
                missing_cells=missing,full_cohort=full,available_case=available,
                headline_eligible=full is not None,
                note='available_case仅诊断，不得作为主结果'))
        result.append(dict(**spec,metrics=summaries))
    return result


def structural_inventory(root, report, baseline):
    root,report,baseline=map(Path,(root,report,baseline));missing=[]
    for path,label in ((root/'plan.json','root_plan'),(baseline/'plan.json','baseline_plan'),
                       (report/'manifest.json','frozen_report_manifest'),(report/'scene_wise.json','frozen_scene_rows')):
        if not path.is_file():missing.append(dict(reason='missing_'+label,path=str(path)))
    if missing:return None,missing,[],[]
    plan=read(root/'plan.json');scenes=plan.get('scenes',[])
    if len(scenes)!=20 or tuple(plan.get('seeds',()))!=SEEDS:
        missing.append(dict(reason='root_plan_not_20_scenes_3_seeds',scenes=len(scenes),seeds=plan.get('seeds')))
    baseline_scenes={scene['key']:scene for scene in read(baseline/'plan.json').get('scenes',[])}
    for scene in scenes:
        other=baseline_scenes.get(scene['key'])
        if other is None or any(other.get(key)!=scene.get(key) for key in ('dataset','query_frames','input_hash')):
            missing.append(dict(reason='baseline_scene_plan_mismatch',scene=scene['key']))
    final=root/'tasks/final-report.json'
    if not final.is_file():missing.append(dict(reason='missing_final_report_task',path=str(final)))
    else:
        task=read(final)
        if task.get('status')!='complete' or Path(task.get('output','')).resolve()!=report.resolve():
            missing.append(dict(reason='final_report_task_not_complete_or_mismatched',status=task.get('status'),output=task.get('output')))
    selected=[]
    for scene in scenes:
        for seed in SEEDS:
            map_name=f"map-{scene['key']}-s{seed}";map_path=root/'tasks'/(map_name+'.json')
            if map_name not in plan.get('tasks',[]) or not map_path.is_file():
                missing.append(dict(reason='missing_selected_mapping_task',id=map_name))
            else:
                mapping=read(map_path)
                if (mapping.get('operation')!='transfer' or mapping.get('scene')!=scene['key']
                        or mapping.get('params')!=dict(seed=seed)):
                    missing.append(dict(reason='selected_mapping_protocol_mismatch',id=map_name))
                elif mapping.get('status')!='complete' or not mapping.get('output'):
                    missing.append(dict(reason='selected_mapping_not_complete',id=map_name,status=mapping.get('status')))
            name=f"score-map-{scene['key']}-s{seed}";path=root/'tasks'/(name+'.json')
            if name not in plan.get('tasks',[]) or not path.is_file():
                missing.append(dict(reason='missing_selected_task',id=name));continue
            task=read(path)
            expected_params=dict(map_task=f"map-{scene['key']}-s{seed}",seed=seed,variant='selected')
            if (task.get('operation')!='score' or task.get('scene')!=scene['key']
                    or task.get('params')!=expected_params):
                missing.append(dict(reason='selected_task_protocol_mismatch',id=name));continue
            if task.get('status')!='complete' or not task.get('output'):
                missing.append(dict(reason='selected_task_not_complete',id=name,status=task.get('status')));continue
            selected.append((scene,seed,task,Path(task['output'])))
    baseline_rows=[]
    for scene in scenes:
        for method in COMPARATORS:
            for seed in SEEDS:
                stem=f"{scene['key']}-{method}-s{seed}";job=baseline/'jobs'/(stem+'.json');evaluation=baseline/'evaluation'/stem
                if not job.is_file():missing.append(dict(reason='missing_baseline_job',id=stem))
                elif not (evaluation/'manifest.json').is_file():missing.append(dict(reason='missing_baseline_score',id=stem))
                else:baseline_rows.append((scene,seed,method,job,evaluation))
    jobs=list((baseline/'jobs').glob('*.json'))
    if len(jobs)!=300:missing.append(dict(reason='baseline_job_count',expected=300,actual=len(jobs)))
    return scenes,missing,selected,baseline_rows


def validate_all(root, report, baseline, scenes, selected, baseline_rows):
    issues=[];receipts=[];expected_dirs=[];score_rows=[];scene_map={scene['key']:scene for scene in scenes}
    for scene,seed,task,directory in selected:
        evaluation=directory/'evaluation';job=directory/'job.json';query=Path(baseline)/'queries'/scene['key']/'manifest.json'
        problems=score_issue(evaluation,job,scene['key'],seed,'selected',query,scene['query_frames'])
        issues.extend(dict(cohort='selected',scene=scene['key'],seed=seed,**issue) for issue in problems)
        if not problems:receipts.append(dict(cohort='selected',scene=scene['key'],seed=seed,method='selected',
            manifest=str(evaluation/'manifest.json'),sha256=digest(evaluation/'manifest.json')))
        expected_dirs.append(evaluation.resolve());score_rows.append((evaluation,'selected',scene,seed))
    for scene,seed,method,job,evaluation in baseline_rows:
        query=Path(baseline)/'queries'/scene['key']/'manifest.json'
        problems=score_issue(evaluation,job,scene['key'],seed,method,query,scene['query_frames'])
        issues.extend(dict(cohort='baseline',scene=scene['key'],seed=seed,method=method,**issue) for issue in problems)
        if not problems:receipts.append(dict(cohort='baseline',scene=scene['key'],seed=seed,method=method,
            manifest=str(evaluation/'manifest.json'),sha256=digest(evaluation/'manifest.json')))
        expected_dirs.append(evaluation.resolve());score_rows.append((evaluation,method,scene,seed))
    manifest=read(Path(report)/'manifest.json');sources={Path(row['path']).resolve():row for row in manifest.get('sources',[])}
    for directory in expected_dirs:
        issue=report_source_issue(directory,sources.get(directory))
        if issue is not None:issues.append(issue)
    if manifest.get('status')!='complete':issues.append(dict(reason='frozen_report_not_complete',status=manifest.get('status')))
    report_rows=read(Path(report)/'scene_wise.json') if not issues else None
    if report_rows is not None:
        valid_scenes=set(scene_map);valid_methods={'selected',*COMPARATORS}
        report_rows=[row for row in report_rows if row.get('scene') in valid_scenes and row.get('method') in valid_methods]
        actual={};duplicate=[]
        for row in report_rows:
            key=tuple(row[name] for name in ('dataset','scene','method','seed','identity','vocabulary','radius_m','range'))
            if key in actual:duplicate.append(key)
            else:actual[key]=row.get('metrics')
        if duplicate:issues.append(dict(reason='duplicate_frozen_report_rows',examples=duplicate[:3]))
        expected={}
        for directory,method,scene,seed in score_rows:
            try:
                aggregate=read(directory/'aggregate.json');ap=read(directory/'ap_aggregate.json')
                for identity in IDENTITIES[method]:
                    for vocabulary in VOCABULARIES:
                        for radius in RADII:
                            for scope in RANGES:
                                value=metric_payload(aggregate,ap,identity,vocabulary,str(radius),scope)
                                if value is not None:
                                    key=(scene['dataset'],scene['key'],method,seed,identity,vocabulary,radius,scope)
                                    expected[key]=value
            except (KeyError,TypeError,ValueError) as error:
                issues.append(dict(reason='metric_reconstruction_failed',path=str(directory),error=repr(error)))
        missing=sorted(set(expected)-set(actual));extra=sorted(set(actual)-set(expected))
        changed=[key for key in expected.keys()&actual.keys()
                 if not recursively_equivalent(expected[key],actual[key])]
        if missing:issues.append(dict(reason='missing_frozen_report_rows',count=len(missing),examples=missing[:3]))
        if extra:issues.append(dict(reason='unexpected_frozen_report_rows',count=len(extra),examples=extra[:3]))
        if changed:issues.append(dict(reason='changed_frozen_report_metrics',count=len(changed),examples=changed[:3]))
    return issues,report_rows,receipts


def markdown(groups, completeness, identities=IDENTITIES):
    lookup={(g['dataset'],g['method'],g['identity'],g['vocabulary'],g['radius_m'],g['range']):g for g in groups}
    lines=['# 室外责任场最终全 cohort 主表','',
        '主表只使用完整的 20 序列 × 3 seeds cohort；先对同一场景的三个 seed 求均值，再跨场景统计。缺任一 seed、场景或非有限值时显示 `null`。', '',
        f"完整性：**{completeness['status']}**；selected {completeness['selected_validated']}/60，基线 {completeness['baseline_validated']}/300。",'',
        '下表限定 native vocabulary、0.5 m、all-range；common13、其他半径与距离带均完整保存在 `full_cohort.json`。','',
        '| 数据集 | 方法 | 身份 | 指标 | full-cohort 均值 ± scene std [bootstrap 95% CI] |','|---|---|---|---|---:|']
    def cell(group,metric):
        row=next(r for r in group['metrics'] if r['metric']==metric);value=row['full_cohort']
        return 'null（不完整）' if value is None else f"{value['mean']:.6f} ± {value['std']:.6f} [{value['ci95'][0]:.6f}, {value['ci95'][1]:.6f}]"
    for dataset in sorted({key[0] for key in lookup}):
        for method,method_identities in identities.items():
            for identity in method_identities:
                group=lookup[(dataset,method,identity,'native',.5,'all')]
                for metric in PRIMARY_METRICS:
                    lines.append(f"| {dataset} | {method} | {identity} | {metric} | {cell(group,metric)} |")
    lines += ['', 'available-case 结果仅保存在 JSON 的诊断字段中，不进入上述主表，也不得替代 full-cohort headline。',
              '范围为公开暴露序列，不代表盲测泛化；AP 为冻结 v4 回顾式静态协议。','']
    return '\n'.join(lines)


def frame_timing_summary(records):
    """Summarize each recorded duration independently; stages may be nested."""
    if not isinstance(records,list):return None
    names=sorted({key for record in records if isinstance(record,dict) for key,value in record.items()
                  if key.endswith('_s') and isinstance(value,(int,float)) and not isinstance(value,bool)})
    fields={}
    for name in names:
        values=[float(record[name]) for record in records if isinstance(record,dict)
                and isinstance(record.get(name),(int,float)) and not isinstance(record.get(name),bool)
                and np.isfinite(record[name])]
        if values:
            fields[name]=dict(samples=len(values),missing_or_nonfinite=len(records)-len(values),
                mean=float(np.mean(values)),p50=float(np.percentile(values,50)),
                p95=float(np.percentile(values,95)))
    return dict(records=len(records),fields=fields,
        scope='每个 *_s 字段独立统计；stage可能嵌套，字段之间不得相加。')


def file_receipt(path, summary=None):
    path=Path(path)
    if not path.is_file():return None
    value=dict(path=str(path),sha256=digest(path))
    if summary is not None:value['summary']=summary
    return value


def runtime_classification(directory, task, field_config, sidecar):
    settings=field_config.get('settings',{}) if isinstance(field_config,dict) else {}
    if not settings and isinstance(field_config,dict):settings=field_config.get('field',{})
    flags=sidecar.get('execution_flags',{}) if isinstance(sidecar,dict) else {}
    capture=field_config.get('capture_regions') if isinstance(field_config,dict) else None
    replay=flags.get('replay_capture')
    replay_source='runtime_attempt.execution_flags'
    if replay is None:
        replay_manifest=Path(directory)/'replay/manifest.json'
        replay=True if replay_manifest.is_file() else None
        replay_source='replay manifest presence' if replay is True else None
    runtime_family=sidecar.get('runtime_family') if isinstance(sidecar,dict) else None
    classification=dict(support_engine=settings.get('support_engine'),capture_regions=capture,
        replay_capture=replay,replay_capture_source=replay_source,runtime_family=runtime_family,
        runtime_family_sha256=sidecar.get('runtime_family_sha256') if isinstance(sidecar,dict) else None,
        runtime_attempt_schema=sidecar.get('schema') if isinstance(sidecar,dict) else None)
    required=(classification['support_engine'],classification['capture_regions'],
              classification['replay_capture'],classification['runtime_family'])
    classification['pooling_key']=(dict(support_engine=classification['support_engine'],
        capture_regions=classification['capture_regions'],replay_capture=classification['replay_capture'],
        runtime_family=classification['runtime_family'],
        runtime_family_sha256=classification['runtime_family_sha256'])
        if all(value is not None for value in required) else None)
    classification['pooling_note']=(
        '仅完全相同pooling_key可比较；不得池化v1/v2、dev capture或transfer。'
        if classification['pooling_key'] is not None else
        '缺少完整runtime sidecar/config分类，不得与其他runtime行池化。')
    return classification


def runtime_rows(root,scenes):
    rows=[]
    for scene in scenes:
        for seed in SEEDS:
            task_path=Path(root)/'tasks'/f"map-{scene['key']}-s{seed}.json"
            row=dict(scene=scene['key'],seed=seed,end_to_end_fps=None,
                full_process_gpu_peak_vram_bytes=None,
                measured_process_peak_rss_bytes=None,measured_torch_peak_allocated_bytes=None,
                measurement_scope=dict(
                    measured_process_peak_rss_bytes=(
                        'manifest peak_rss_bytes: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024; '
                        'Linux当前Python mapping进程的RSS高水位。'),
                    measured_torch_peak_allocated_bytes=(
                        'manifest peak_vram_bytes: torch.cuda.max_memory_allocated(); 仅Torch allocator，'
                        '不含native CUDA及全进程/全设备GPU峰值；未请求CUDA时runner写0。'),
                    full_process_gpu_peak_vram_bytes='未测量，保持null。',
                    end_to_end_fps=(
                        '缓存FastSAM且额外capture/仪器化；instrumented wall不得解释为常规端到端FPS，保持null。')),
                wall_timing=None)
            if not task_path.is_file():
                row.update(status='missing',missing_task=str(task_path),runtime_classification=None,
                    **{'manifest.json':None,'frame_timing.json':None,'field_resolved_config.json':None,
                       'runtime_attempt.json':None,'scene_metrics.json':None,'field_export.json':None})
                rows.append(row);continue
            task=read(task_path);row['status']=task.get('status');output=task.get('output')
            if not output:
                row.update(missing_output=True,runtime_classification=None,
                    **{'manifest.json':None,'frame_timing.json':None,'field_resolved_config.json':None,
                       'runtime_attempt.json':None,'scene_metrics.json':None,'field_export.json':None})
                rows.append(row);continue
            directory=Path(output)
            manifest_path=directory/'manifest.json';manifest=read(manifest_path) if manifest_path.is_file() else {}
            row['manifest.json']=file_receipt(manifest_path)
            row['measured_process_peak_rss_bytes']=manifest.get('peak_rss_bytes')
            row['measured_torch_peak_allocated_bytes']=manifest.get('peak_vram_bytes')
            row['wall_timing']=manifest.get('wall_timing')
            timing_path=directory/'frame_timing.json'
            timing=read(timing_path) if timing_path.is_file() else None
            row['frame_timing.json']=file_receipt(timing_path,frame_timing_summary(timing))
            field_path=directory/'field_resolved_config.json'
            if not field_path.is_file() and (directory/'resolved_config.json').is_file():
                field_path=directory/'resolved_config.json'
            field_config=read(field_path) if field_path.is_file() else {}
            row['field_resolved_config.json']=file_receipt(field_path)
            sidecar_value=task.get('runtime_attempt_receipt');sidecar_path=Path(sidecar_value) if sidecar_value else None
            sidecar=read(sidecar_path) if sidecar_path is not None and sidecar_path.is_file() else {}
            row['runtime_attempt.json']=(file_receipt(sidecar_path,
                {key:sidecar.get(key) for key in ('schema','runtime_family','runtime_family_sha256',
                                                   'timing_scope','execution_flags')})
                if sidecar_path is not None else None)
            row['runtime_classification']=runtime_classification(directory,task,field_config,sidecar)
            metrics=directory/'scene_metrics.json';export=directory/'field_export.json'
            if metrics.is_file():
                gmmap=read(metrics).get('gmmap',{})
                summary={key:gmmap.get(key) for key in ('surface_points','integration_s','postprocess_s',
                         'memory','serialized','validation')}
                row['scene_metrics.json']=file_receipt(metrics,summary)
            else:row['scene_metrics.json']=None
            if export.is_file():
                payload=read(export)
                row['field_export.json']=file_receipt(export,dict(files=payload.get('files')))
            else:row['field_export.json']=None
            rows.append(row)
    return dict(rows=rows,note=(
        '仅原始runtime/accounting摘要。保留已测进程RSS和Torch allocator峰值；'
        '未推断全进程GPU峰值或端到端FPS，且不同runtime_classification不得池化。'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True);p.add_argument('--baseline-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--resamples',type=int,default=10000)
    p.add_argument('--include-runtime',action='store_true');a=p.parse_args()
    if a.resamples<1:raise ValueError('resamples must be positive')
    a.output.mkdir(parents=True,exist_ok=False)
    scenes,missing,selected,baseline=structural_inventory(a.root,a.report,a.baseline_root)
    provenance=(Path(__file__).resolve(),Path(__file__).parents[1]/'src/gmmapro/evaluation/field_report_audit.py',
        a.root/'plan.json',a.root/'tasks/final-report.json',a.report/'manifest.json',
        a.report/'scene_wise.json',a.baseline_root/'plan.json')
    completeness=dict(status='incomplete' if missing else 'validating',missing=missing,
        expected_selected=60,expected_baseline=300,selected_validated=0,baseline_validated=0,
        validated_score_manifests=[],source_hashes={str(path):digest(path) for path in provenance if path.is_file()})
    if missing:
        atomic_json(a.output/'completeness.json',completeness)
        (a.output/'主表.md').write_text('# 室外责任场最终报告审计\n\n输入尚不完整；仅发布 `completeness.json` 缺失清单，未读取或汇总大结果。\n')
        return 2
    issues,rows,receipts=validate_all(a.root,a.report,a.baseline_root,scenes,selected,baseline)
    completeness.update(status='invalid' if issues else 'complete',missing=issues,
                        selected_validated=sum(row['cohort']=='selected' for row in receipts),
                        baseline_validated=sum(row['cohort']=='baseline' for row in receipts),
                        validated_score_manifests=receipts,
                        report_scene_wise_sha256=digest(a.report/'scene_wise.json'))
    atomic_json(a.output/'completeness.json',completeness)
    if issues:
        (a.output/'主表.md').write_text('# 室外责任场最终报告审计\n\n哈希或协议核验失败；仅发布 `completeness.json`，不生成统计。\n')
        return 3
    groups=summarize(rows,scenes,resamples=a.resamples)
    atomic_json(a.output/'full_cohort.json',groups)
    atomic_json(a.output/'paired_24_family.json',paired_full_cohort(rows,scenes,resamples=max(a.resamples,100)))
    (a.output/'主表.md').write_text(markdown(groups,completeness))
    if a.include_runtime:atomic_json(a.output/'runtime.json',runtime_rows(a.root,scenes))
    return 0


if __name__=='__main__':raise SystemExit(main())
