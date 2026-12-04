#!/usr/bin/env python3
"""Publish validated compact reports, with a separately labelled GT-positive supplement."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil

from gmmapro.outdoor.field_replay import atomic_json, digest
from gmmapro.evaluation.outdoor_full import taxonomy

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def checked_file(path, expected):
    path = Path(path)
    if not path.is_file() or digest(path) != expected:
        raise ValueError('source hash mismatch: ' + str(path))


def checked_outputs(directory):
    manifest = read(directory / 'manifest.json')
    if manifest.get('status') != 'complete':
        raise ValueError('incomplete source: ' + str(directory))
    outputs = manifest['outputs']
    if isinstance(outputs, list):
        outputs = {row['path']: row['sha256'] for row in outputs}
    for name, expected in outputs.items():
        path = directory / name
        if path.resolve().parent != directory.resolve() and directory.resolve() not in path.resolve().parents:
            raise ValueError('output outside source directory')
        checked_file(path, expected)
    return manifest


def gt_eligible(counts):
    """Eligibility depends only on common GT counts, never predictions or AP availability."""
    result = {}
    for scene, values in counts.items():
        values = list(values)
        if not values or len(set(values)) != 1:
            raise ValueError('inconsistent GT counts: ' + scene)
        count = values[0]
        if isinstance(count, bool) or not isinstance(count, (int, float)) or count < 0 or int(count) != count:
            raise ValueError('invalid GT count: ' + scene)
        result[scene] = dict(gt_object_observations=int(count), eligible=count > 0)
    return result


def comparison_tables(groups, supplement):
    lines = ['# 完整序列指标对比', '',
        '所有数值为先对三个seed求均值、再按序列等权平均；std与95%场景bootstrap区间见对应JSON及主表。', '',
        'native为方法原生身份，cc26为统一连通组件适配，必须分别解释。语义fIoU为频率加权IoU；实例fIoU为项目定义的GT大小加权IoU。', '']
    def table(rows, names):
        lines.extend(['| 方法 | 身份 | '+' | '.join(names)+' |', '|---|---|'+'---:|'*len(names)])
        for row in rows:
            stats = {m['metric']: m['full_cohort'] for m in row['metrics']}
            values = ['N/A' if stats[name] is None else '{:.4f}'.format(stats[name]['mean']) for name in names]
            lines.append('| '+row['method']+' | '+row['identity']+' | '+' | '.join(values)+' |')
        lines.append('')
    for dataset in ('kitti360', 'semantickitti'):
        current = [g for g in groups if g['dataset'] == dataset and g['range'] == 'all']
        lines.extend(['## '+dataset+' 完整序列语义指标', ''])
        semantic = [g for g in current if g['identity'] == ('native' if g['method'] in ('selected','OVI') else 'cc26')]
        table(semantic, ['semantic_miou','semantic_fmiou','semantic_macc','semantic_oa'])
        lines.extend(['## '+dataset+' 完整序列实例指标', ''])
        table(current, ['instance_miou','instance_fmiou','ap25','ap50','ap75'])
        lines.extend(['## '+dataset+' 完整序列语义实例与诊断', ''])
        table(current, ['semantic_instance_ap25','semantic_instance_ap50','semantic_instance_apall','pq','fragment','merge','unlabeled'])
    lines.extend(['## SemanticKITTI 有实例真值序列补充统计', '',
        '这是事后描述性补充，不替换上面的11序列冻结主表。01在静态协议下GT object observations为0，',
        '所以实例IoU/AP不定义。以下仅按GT是否存在选出其余10序列，所有方法使用同一集合；',
        '01仍完整保留在语义、PQ和逐场景结果中。此补充不能衡量01上的实例误检，不能冒称11序列AP。',
        'ConceptFusion在有GT序列仍存在置信度不可用，AP继续为N/A，没有跳过该序列。', ''])
    sub = [g for g in supplement if g['dataset'] == 'semantickitti']
    table(sub, ['instance_miou','instance_fmiou','ap25','ap50','ap75'])
    table(sub, ['semantic_instance_ap25','semantic_instance_ap50','semantic_instance_apall','fragment','merge','unlabeled'])
    return '\n'.join(lines).rstrip()+'\n'


def build(args):
    reviewed, resources, root, output = args.reviewed, args.resources, args.root, args.output
    if read(reviewed/'status.json')['status'] != 'complete_review_required':
        raise ValueError('finalizer not complete')
    strict, visual = reviewed/'strict_ap', reviewed/'visual'
    for directory in (strict, visual, resources):
        checked_outputs(directory)
    completeness = read(strict/'completeness.json')
    if (completeness['status'] != 'complete' or completeness['selected_validated'] != 60
            or completeness['baseline_validated'] != 300):
        raise ValueError('full registered cohort required')
    tasks = [read(path) for path in (root/'tasks').glob('*.json')]
    if len(tasks) != 181 or any(t['status'] != 'complete' for t in tasks):
        raise ValueError('not all registered tasks complete')
    rows = read(strict/'scene_wise.json')
    primary = [r for r in rows if r['vocabulary'] == 'native' and r['radius_m'] == .5]
    groups = [r for r in read(strict/'full_cohort.json')
              if r['vocabulary'] == 'native' and r['radius_m'] == .5]
    counts, sources, receipts = {}, {}, completeness['validated_score_manifests']
    class_rows, no_gt_predictions = [], []
    if len(receipts) != 360:
        raise ValueError('expected 360 score receipts')
    for receipt in receipts:
        manifest_path = Path(receipt['manifest'])
        checked_file(manifest_path, receipt['sha256'])
        manifest = read(manifest_path)
        aggregate = manifest_path.parent/'aggregate.json'
        if Path(manifest['aggregate']['path']).resolve() != aggregate.resolve():
            raise ValueError('aggregate path mismatch')
        checked_file(aggregate, manifest['aggregate']['sha256'])
        sources[str(aggregate)] = digest(aggregate)
        for key, scope in read(aggregate).items():
            if key in ('native-native-0.5m', 'cc26-native-0.5m'):
                quality = scope['all']; instance = quality['instance']; semantic = quality['semantic']
                counts.setdefault(receipt['scene'], []).append(instance['gt_object_observations'])
                dataset = receipt['scene'].rsplit('-', 1)[0]
                labels = sorted(taxonomy(dataset)[0].items())
                if any(len(semantic[name]) != len(labels) for name in ('class_iou','class_recall','target_points')):
                    raise ValueError('class metric array differs from taxonomy')
                metadata = dict(scene=receipt['scene'],dataset=dataset,seed=receipt['seed'],
                    method=receipt['method'],identity=key.split('-')[0])
                for i, (cid, name) in enumerate(labels):
                    class_rows.append(dict(**metadata,class_id=cid,class_name=name,
                        iou=semantic['class_iou'][i],recall=semantic['class_recall'][i],
                        target_points=semantic['target_points'][i],
                        instance=quality.get('instance_by_class',{}).get(str(cid))))
                if instance['gt_object_observations'] == 0:
                    no_gt_predictions.append(dict(**metadata,
                        predicted_object_observations=instance['predicted_object_observations'],
                        gt_object_observations=0,frames_with_no_gt=instance['frames_with_no_gt']))
    eligibility = gt_eligible(counts)
    plan = read(root/'plan.json')
    if set(eligibility) != {s['key'] for s in plan['scenes']}:
        raise ValueError('GT eligibility coverage incomplete')
    eligible_scenes = [s for s in plan['scenes'] if eligibility[s['key']]['eligible']]
    spec = importlib.util.spec_from_file_location('frozen_field_audit', ROOT/'scripts/audit-outdoor-field-final-report.py')
    audit = importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)
    specs = [{k: r[k] for k in ('dataset', 'method', 'identity', 'vocabulary', 'radius_m', 'range')}
             for r in groups if r['range'] == 'all']
    metrics = [k for k in audit.METRICS if k not in ('semantic_miou', 'semantic_fmiou', 'semantic_macc', 'semantic_oa')]
    supplement = audit.summarize(primary, eligible_scenes, specs=specs, metrics=metrics)
    for row in supplement:
        row['scope'] = 'posthoc descriptive GT-positive sequence supplement; not the frozen all-sequence headline'
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output/'scene_wise_primary.json', primary)
    atomic_json(output/'aggregate_primary.json', groups)
    atomic_json(output/'gt_positive_instance_supplement.json', supplement)
    atomic_json(output/'class_scene_primary.json', class_rows)
    atomic_json(output/'no_gt_sequence_predictions.json', no_gt_predictions)
    (output/'comparison_tables.md').write_text(comparison_tables(groups, supplement))
    atomic_json(output/'gt_eligibility.json', dict(rule='GT object observations > 0 in native vocabulary, all range, static protocol',
        counts=eligibility, validated_aggregate_hashes=sources,
        excluded_sequences_remain_in_semantic_and_full_cohort_reports=True,
        missing_AP_on_GT_positive_sequences_remains_NA=True))
    atomic_json(output/'execution_history.json', dict(final_counts={'complete': 181},
        tasks_with_multiple_attempts=[t for t in tasks if len(t.get('attempts', [])) > 1],
        environment_repair=read(root/'environment-repair-20260929.json')))
    for name in ('paired_24_family.json', 'completeness.json', '主表.md'):
        shutil.copyfile(strict/name, output/name)
    for name in ('runtime_summary.json', 'scene_summary.json', 'distance_summary.json'):
        shutil.copyfile(visual/name, output/name)
    shutil.copytree(visual/'figures', output/'figures')
    shutil.copytree(resources, output/'resource_audit')
    sources.update({str(p): digest(p) for p in [strict/'manifest.json', visual/'manifest.json',
        resources/'manifest.json', root/'plan.json', root/'source_lock.json', Path(__file__),
        ROOT/'scripts/audit-outdoor-field-final-report.py']})
    atomic_json(output/'manifest.json', dict(status='complete', schema='field_reviewed_publication_v1',
        source_hashes=sources, full_scope_raw_report=str(strict),
        outputs={str(p.relative_to(output)): digest(p) for p in output.rglob('*') if p.is_file()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('reviewed', 'resources', 'root', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    build(parser.parse_args())
