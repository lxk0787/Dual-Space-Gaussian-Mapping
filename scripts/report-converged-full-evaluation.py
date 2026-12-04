#!/usr/bin/env python3
"""Strict, reproducible full-cohort tables for converged final-map readout."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from gmmapro.outdoor.field_replay import atomic_json, digest


def module(name):
    spec = importlib.util.spec_from_file_location(name.replace('-', '_'), ROOT / 'scripts' / (name + '.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def read(path): return json.loads(Path(path).read_text())


def finite(value): return isinstance(value, (int, float)) and np.isfinite(value)


def strict_summary(rows, scenes, seeds=(0, 1, 2)):
    """No available-case substitution: seed mean, scene std and scene bootstrap."""
    index = {}
    for row in rows:
        key = row['scene'], row['seed']
        if key in index: raise ValueError('duplicate scene/seed')
        index[key] = row['metrics']
    metrics = sorted({k for r in rows for k in r['metrics']})
    out = {}; rng = np.random.RandomState(0)
    for metric in metrics:
        missing = []; values = []; scene_values = {}; seed_std = {}
        for scene in scenes:
            sample = []
            for seed in seeds:
                value = index.get((scene, seed), {}).get(metric)
                if finite(value): sample.append(float(value))
                else: missing.append(dict(scene=scene, seed=seed))
            if len(sample) == len(seeds):
                values.append(float(np.mean(sample))); scene_values[scene] = values[-1]
                seed_std[scene] = float(np.std(sample, ddof=1)) if len(sample) > 1 else 0.
        summary = None
        if len(values) == len(scenes) and values and not missing:
            a = np.asarray(values); draws = a[rng.randint(0, len(a), (10000, len(a)))].mean(1)
            summary = dict(mean=float(a.mean()), scene_std=float(a.std(ddof=1)) if len(a) > 1 else 0.,
                           ci95=np.quantile(draws, [.025, .975]).tolist(), n_scenes=len(a))
        out[metric] = dict(full_cohort=summary, missing=missing, per_scene=scene_values,
                           std_across_seeds=seed_std, expected_seeds=list(seeds))
    return out


def outdoor_rows(task, score):
    audit = module('audit-outdoor-field-final-report')
    strict = module('audit-field-semantic-ap-availability')
    ap, availability, _ = strict.verified_score(dict(manifest=score['path'], sha256=score['sha256']))
    directory = Path(score['path']).parent; quality = read(directory / 'aggregate.json')
    rows = []
    for identity in ('native', 'cc26'):
        for vocab in ('native', 'common13'):
            for radius in (.5, 1., 2.):
                condition = f'{identity}-{vocab}-{radius:.1f}m'
                for scope in audit.RANGES:
                    metrics = audit.metric_payload(quality, ap, identity, vocab, radius, scope)
                    if metrics is None: raise ValueError('missing scoring condition ' + condition)
                    corrected, _ = strict.strict_metrics(ap, availability, condition, scope, task['dataset'], vocab)
                    metrics.update(corrected)
                    classes=strict.COMMON_THINGS if vocab=='common13' else strict.taxonomy(task['dataset'])[1]
                    metrics['semantic_instance_ap75'],_=strict.strict_semantic_ap(
                        ap[condition][scope],availability[condition][scope],classes,('0.75',))
                    q = quality[condition][scope]
                    metrics.update(q['instance']['frame_macro_precision_recall_f1'])
                    thresholds = [str(round(x, 2)) for x in np.arange(.5, .96, .05)]
                    aps = [ap[condition][scope]['agnostic'].get(t) for t in thresholds]
                    metrics['apall'] = float(np.mean(aps)) if all(finite(x) for x in aps) else None
                    rows.append(dict(dataset=task['dataset'], scene=task['scene'], seed=task['seed'],
                        method='converged', identity=identity, vocabulary=vocab, radius_m=radius,
                        range=scope, metrics=metrics, source=score, class_results=q if vocab=='native' and radius==.5 else None))
    return rows


def own_rows(root):
    runner = module('run-converged-full-evaluation'); plan = read(root / 'plan.json')
    rows = []; receipts = []; failures = []; timing = []
    for task in plan['tasks']:
        directory = root / 'tasks' / task['id']
        decoded = read(directory / 'decode.json') if (directory / 'decode.json').exists() else {}
        score = read(directory / 'score.json') if (directory / 'score.json').exists() else {}
        if decoded.get('status') != 'complete' or score.get('status') != 'complete':
            failures.append(dict(task=task['id'], decode=decoded, score=score)); continue
        runner.verify(decoded['result']['prediction'])
        for path in ('decode.json', 'score.json', 'resolved_config.json'):
            receipts.append(runner.record(directory / path))
        timing.append(dict(task=task['id'], dataset=task['dataset'], scene=task['scene'], seed=task['seed'],
            points=decoded['result']['points'], decode_s=decoded['result']['decode_s'],
            changed=decoded['result']['changed'], scoring=score['result']['scoring'],
            saved_mapping_execution=decoded['result'].get('saved_mapping_execution'),
            note='full final-map readout CPU time; not online per-frame latency'))
        if task['domain'] == 'indoor':
            runner.verify(score['result']['source'])
            rows.append(dict(dataset=task['dataset'], scene=task['scene'], seed=task['seed'],
                method='converged', identity='ovi_lineage_gmm', vocabulary='Replica51' if task['dataset']=='replica' else 'NYU40',
                radius_m=.05, range='all', metrics=score['result']['metrics'], source=score['result']['source']))
        else:
            runner.verify(score['result']['score'])
            compatibility=runner.scoring_compatibility(read(score['result']['score']['path'])['signature'])
            receipts.append(dict(task=task['id'], scoring_compatibility=compatibility))
            rows.extend(outdoor_rows(task, score['result']['score']))
    if failures:
        atomic_json(root / 'report-blockers.json', failures)
        raise ValueError(f'{len(failures)} unfinished tasks; no complete report is published')
    histories = []
    for path in sorted((root / 'tasks').glob('*/*-failure-*.json')):
        histories.append(dict(path=str(path), **read(path)))
    return plan, rows, receipts, timing, histories


def baselines():
    runner = module('run-converged-full-evaluation')
    indoor_path = ROOT / 'reports/latest/indoor_ovi_protocol_v25/scene_wise.json'
    outdoor = Path('/runs/outdoor-field-final-reviewed-v2-20260929/strict_ap')
    completeness = read(outdoor / 'completeness.json')
    if completeness['status'] != 'complete' or digest(outdoor / 'scene_wise.json') != completeness['corrected_scene_wise_sha256']:
        raise ValueError('invalid audited outdoor reference')
    rows = []; sources = [runner.record(indoor_path), runner.record(outdoor / 'scene_wise.json'), runner.record(outdoor / 'completeness.json')]
    for dataset, methods in read(indoor_path).items():
        for method, values in methods.items():
            for r in values:
                runner.verify(dict(path=r['source'], sha256=r['source_sha256']))
                rows.append(dict(dataset=dataset, method=method, scene=r['scene'], seed=r['seed'],
                    identity='native', vocabulary='Replica51' if dataset=='replica' else 'NYU40',
                    radius_m=.05, range='all', metrics=r['metrics'], source=dict(path=r['source'], sha256=r['source_sha256'])))
    for receipt in completeness['validated_score_manifests']:
        runner.verify(dict(path=receipt['manifest'], sha256=receipt['sha256']))
    for row in read(outdoor / 'scene_wise.json'):
        if row['vocabulary']=='native' and row['radius_m']==.5:
            row = dict(row)
            if row['method']=='selected': row['method']='outdoor_R_reference'
            rows.append(row)
    return rows, sources


def resource_rows(plan):
    """Count real historical files without claiming cache decode is online FPS."""
    runner = module('run-converged-full-evaluation'); rows=[]
    for task in plan['tasks']:
        row=dict(task=task['id'],dataset=task['dataset'],scene=task['scene'],seed=task['seed'],
                 scope='saved causal map resource measurements; not current online timing')
        if task['domain']=='indoor':
            row['historical_execution']=task['reference'].get('execution')
            row['resource_source']=runner.record(Path(task['reference']['source']).parent/'performance.json')
        else:
            source=Path(task['reference']); files={}
            for directory in ('maps','field_map'):
                for path in sorted((source/directory).rglob('*')):
                    if path.is_file():files[str(path.relative_to(source))]=path.stat().st_size
            row['serialized_files_bytes']=files
            row['all_saved_map_files_bytes']=sum(files.values())
            row['size_scope']='full saved maps and field resume/query states; includes redundant state, not compact deployment only'
            metrics=read(source/'scene_metrics.json')['gmmap']
            row['historical_metrics']={k:metrics.get(k) for k in ('memory','serialized','statistics','integration_s','postprocess_s','object_language_bank','surface_points')}
            samples=read(source/'frame_timing.json'); times={}
            for k in sorted({k for r in samples for k,v in r.items() if k.endswith('_s') and finite(v)}):
                v=np.array([r[k] for r in samples if finite(r.get(k))])
                times[k]=dict(mean=float(v.mean()),p50=float(np.quantile(v,.5)),p95=float(np.quantile(v,.95)),frames=len(v))
            row['historical_frame_timing']=times
            row['resource_sources']=[runner.record(source/name) for name in ('scene_metrics.json','frame_timing.json','execution.json')]
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/runs/converged-full-evaluation-20261009'))
    p.add_argument('--output', type=Path, default=ROOT/'reports/latest/converged_full_evaluation_20261009')
    a = p.parse_args(); runner = module('run-converged-full-evaluation'); runner.validate_release()
    plan, own, sources, timing, histories = own_rows(a.root)
    validation={}
    for name in ('tests','ctest'):
        path=a.root/(name+'.xml'); tree=ET.parse(path)
        suites=list(tree.getroot().iter('testsuite'))
        counts={k:sum(int(s.get(k,0)) for s in suites) for k in ('tests','failures','errors','skipped')}
        if not counts['tests'] or counts['failures'] or counts['errors']:
            raise ValueError('test validation incomplete: '+name)
        validation[name]=dict(counts=counts,source=runner.record(path))
    environment=read(a.root/'execution_context.json')
    references, ref_sources = baselines(); sources += ref_sources
    primary = [r for r in own if r['dataset'] in ('replica','scannet_ovi18_nyu40') or
               r['vocabulary']=='native' and r['radius_m']==.5]
    class_rows = [{k:v for k,v in r.items() if k != 'metrics'} for r in primary if r.get('class_results')]
    primary = [{k:v for k,v in r.items() if k!='class_results'} for r in primary]
    atomic_json(a.root/'all_conditions.json', own)
    a.output.mkdir(parents=True, exist_ok=True)
    atomic_json(a.output/'scene_wise.json', primary)
    atomic_json(a.output/'class_scene_wise.json', class_rows)
    atomic_json(a.output/'baseline_scene_wise.json', references)
    atomic_json(a.output/'readout_timing.json', timing)
    atomic_json(a.output/'failure_history.json', histories)
    atomic_json(a.output/'validation.json',validation)
    atomic_json(a.output/'execution_context.json',environment)
    atomic_json(a.output/'resources.json', resource_rows(plan))
    fields = ('dataset','method','identity','vocabulary','radius_m','range')
    all_rows = primary + references
    keys = sorted({tuple(r[k] for k in fields) for r in all_rows})
    summary = []
    for key in keys:
        group = dict(zip(fields,key)); rows = [r for r in all_rows if all(r[k]==v for k,v in group.items())]
        scenes = sorted({t['scene'] for t in plan['tasks'] if t['dataset']==group['dataset']})
        seeds = (0,) if group['method']=='ovo_slam' else (0,1,2)
        summary.append(dict(**group, metrics=strict_summary(rows,scenes,seeds)))
    atomic_json(a.output/'aggregate.json', summary)
    atomic_json(a.output/'paired_scene_differences.json', paired_differences(primary, references, plan))
    # Explicit descriptive supplement only; the registered 11-sequence macro
    # above remains null wherever sequence 01 has no static instance GT.
    positive_scenes=sorted({t['scene'] for t in plan['tasks']
                           if t['dataset']=='semantickitti' and t['scene']!='semantickitti-0001'})
    positive=[]
    for group in summary:
        if group['dataset']!='semantickitti' or group['range']!='all':continue
        selected=[r for r in all_rows if all(r[k]==group[k] for k in fields) and r['scene'] in positive_scenes]
        positive.append(dict(**{k:group[k] for k in fields},metrics=strict_summary(selected,positive_scenes)))
    atomic_json(a.output/'gt_positive_instance_supplement.json',dict(
        headline=False,reason='SemanticKITTI 01 has no static thing GT; all 11 sequences still evaluated',
        scenes=positive_scenes,groups=positive))
    # Scene means for presentation; strict summaries retain every missing cell.
    with (a.output/'scene_metrics.csv').open('w', newline='') as stream:
        names = sorted({k for r in all_rows for k,v in r['metrics'].items() if v is None or finite(v)})
        writer=csv.DictWriter(stream,fieldnames=list(fields)+['scene']+names); writer.writeheader()
        for group in summary:
            scenes=sorted({t['scene'] for t in plan['tasks'] if t['dataset']==group['dataset']})
            for scene in scenes:
                writer.writerow(dict(**{k:group[k] for k in fields},scene=scene,
                    **{name:group['metrics'].get(name,{}).get('per_scene',{}).get(scene) for name in names}))
    primary_summary = [g for g in summary if g['range']=='all']
    render(a.output, primary_summary, timing, plan, histories)
    figures(a.output, summary)
    atomic_json(a.output/'manifest.json',dict(status='complete',schema='converged_full_evaluation_report_v1',
        task_count=len(plan['tasks']),scene_count=46,seeds=[0,1,2],online_mapping_rerun=False,
        release=plan['release'],plan=runner.record(a.root/'plan.json'),sources=sources,
        full_conditions=runner.record(a.root/'all_conditions.json'),
        outputs={p.name:digest(p) for p in a.output.iterdir() if p.is_file() and p.name!='manifest.json'}))
    atomic_json(a.root/'final_status.json',dict(status='complete',expected_tasks=len(plan['tasks']),
        completed_tasks=len(plan['tasks']),final_failures=[],historical_failed_attempts=len(histories),
        report=runner.record(a.output/'manifest.json'),online_mapping_rerun=False))
    print(json.dumps(dict(status='complete',output=str(a.output),tasks=len(plan['tasks']))))


def paired_differences(own, baselines, plan):
    """Paired differences only within identical dataset/identity/query scopes."""
    result=[]; groups=sorted({(r['dataset'],r['method'],r['identity']) for r in baselines if r['range']=='all'})
    for dataset,method,identity in groups:
        outdoor=dataset in ('kitti360','semantickitti')
        reference=[r for r in baselines if (r['dataset'],r['method'],r['identity'],r['range'])==(dataset,method,identity,'all')]
        candidate=[r for r in own if r['dataset']==dataset and r['range']=='all'
                   and (r['identity']==identity if outdoor else True)]
        index={(r['scene'],r['seed']):r for r in reference}; deltas=[]
        for row in candidate:
            key=row['scene'],row['seed']; other=index.get(key)
            if other is None:continue
            if (row['vocabulary'],row['radius_m'])!=(other['vocabulary'],other['radius_m']):
                raise ValueError('paired protocol mismatch')
            metrics={}
            for k,v in row['metrics'].items():
                b=other['metrics'].get(k)
                metrics[k]=float(v-b) if finite(v) and finite(b) else None
            deltas.append(dict(scene=row['scene'],seed=row['seed'],metrics=metrics))
        scenes=sorted({t['scene'] for t in plan['tasks'] if t['dataset']==dataset})
        result.append(dict(dataset=dataset,reference=method,identity=identity,
            interpretation='candidate minus reference; lower is better for merge/fragment/unlabeled',
            metrics=strict_summary(deltas,scenes,(0,) if method=='ovo_slam' else (0,1,2))))
    return result


def render(output, groups, timing, plan, histories):
    def cell(group,key):
        v=group['metrics'].get(key,{}).get('full_cohort')
        return f"{v['mean']:.4f}" if v else 'N/A'
    lines=['# 收敛室内外方案完整登记序列评测','',
        '覆盖 Replica 8、ScanNet OVI-18、KITTI-360 public 9 和 SemanticKITTI 00–10，共 46 个序列、138 个 scene/seed 单元。',
        '本轮对各 seed 已保存的因果地图执行当前收敛版完整读出；预测完全一致时经哈希和逐点核验复用评分，否则重新评测全部登记帧。不是重新运行所有前端的端到端在线速度实验。','',
        '室内固定 OVI 后处理与评测，ScanNet 为 NYU40 本地适配而非官方 ScanNet200。室外固定静态最终地图协议、0.5 m 发布表面、5-NN、0.5 m 主距离门；1/2 m 和 common13 敏感性结果保存在原始完整 JSON。室内 AP 为 OVI mP 别名，室外为 PR-AP，不跨域混算。','',
        '各方法沿用各自已冻结的前端和语义配置；这是同一评测协议下的完整系统比较，不是只改变地图后端的受控消融。当前室内方案包含既有 v25 文本门控，室外包含既有混合语义路由。','',
        '每个域使用同一冻结配置，不按场景择优；未启用仅两场景验证的有限支持开发扩展。所有表先场景内三 seed 平均，再跨场景 macro。OVO-SLAM 室内历史参考只有 seed 0，独立标注。','',
        '## 实例与语义主表','',
        '| 数据集 | 方案 | 身份 | i-mIoU | AP25 | AP50 | AP75 | s-mIoU | s-fIoU | mAcc | SI-AP50 |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for g in groups:
        indoor=g['dataset'] in ('replica','scannet_ovi18_nyu40')
        keys=['instance_miou']+[('instance_ap'+v if indoor else 'ap'+v) for v in ('25','50','75')]+['semantic_miou','semantic_fmiou','semantic_macc','semantic_instance_ap50']
        lines.append('| '+' | '.join([g['dataset'],g['method'],g['identity']]+[cell(g,k) for k in keys])+' |')
    lines += ['', 'SemanticKITTI 01 在静态筛选后没有 thing 实例 GT，因此完整 11 序列实例宏指标为 N/A，不删除该序列、不用 10 序列替代主表。逐序列指标仍完整提供。RayFronts 等没有原生实例 ID 的方法只列固定 cc26 适配指标，不称其官方实例成绩。','',
        '## 统计与完整指标','',
        '`aggregate.json` 提供各指标 mean、scene std、10,000 次场景 bootstrap 95% CI、每场景 seed std 和缺失单元；`scene_metrics.csv` 可直接用于汇报。`scene_wise.json` 保存三个 seeds 的实例、语义、语义实例、PQ/SQ/RQ、merge/fragment/unlabeled 和距离分段；`class_scene_wise.json` 保存室外逐类和混淆矩阵。',
        '室外完整的 native/cc26 × native/common13 × 0.5/1/2 m × 五个距离范围及原始预测、resolved config、评分 manifest 均在 `/runs/converged-full-evaluation-20261009/`。室内原始预测和语义向量路径由各任务来源清单绑定，不重复拷贝大文件。','',
        '四数据集逐场景指标热图和 `outdoor_distance_semantics.png` 可直接用于汇报。`paired_scene_differences.json` 给出同协议与既有基线的配对差值；`validation.json` 和 `execution_context.json` 保留测试及软件环境。','',
        '## 耗时与适用范围','',
        f"完整地图读出覆盖 {sum(r['points'] for r in timing):,} 个点（含三个 seed）。`readout_timing.json` 是当前 CPU 最终地图读出耗时，不是每帧 FPS。原有在线帧耗时、RSS/VRAM、地图和 TSDF shadow 字节以历史来源字段保留，不能作为新版本实时声明。",
        '室内仍保留 OVI TSDF 身份与公共表面，存储比较必须同时计入 shadow，不能只展示小 GMM 文件。室外保持旧地图几何和语言证据，新读出不改变语义前端。`resources.json` 给出逐场景实际保存文件字节、历史分项内存和时延；含恢复状态的全量文件与部署查询快照不能混算。','',
        f'最终 138/138 项完成，失败场景为 0。历史恢复兼容和依赖未就绪等失败尝试共 {len(histories)} 次，均已重试恢复；完整历史保留在 `failure_history.json`，不计作新的科学实验，也不静默删除。','',
        '## 复现','', '```bash',
        'CUDA_VISIBLE_DEVICES= PYTHONPATH=src python scripts/run-converged-full-evaluation.py all --workers 4',
        'CUDA_VISIBLE_DEVICES= PYTHONPATH=src python scripts/report-converged-full-evaluation.py',
        '```','',
        '运行目录支持按任务恢复，锁定源码、上游提交与 native 二进制；不改变算法或阈值，不下载数据、不占用 GPU。']
    (output/'README.md').write_text('\n'.join(lines)+'\n')


def figures(output, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    datasets=('replica','scannet_ovi18_nyu40','kitti360','semantickitti')
    for ds in datasets:
        group=next(g for g in summary if g['dataset']==ds and g['method']=='converged' and g['range']=='all'
                   and g['identity']!='cc26')
        keys=['instance_miou','instance_ap50' if ds in datasets[:2] else 'ap50','semantic_miou','semantic_fmiou','semantic_macc']
        scenes=sorted({s for k in keys for s in group['metrics'][k]['per_scene']})
        matrix=np.array([[group['metrics'][k]['per_scene'].get(s,np.nan) for k in keys] for s in scenes])
        fig,ax=plt.subplots(figsize=(9,max(4,len(scenes)*.38+1.5)),layout='constrained')
        im=ax.imshow(matrix,vmin=0,vmax=1,cmap='viridis',aspect='auto')
        for i in range(len(scenes)):
            for j in range(len(keys)):
                v=matrix[i,j];ax.text(j,i,f'{v:.3f}' if np.isfinite(v) else 'N/A',ha='center',va='center',color='white' if not np.isfinite(v) or v<.6 else 'black',fontsize=9)
        ax.set_yticks(range(len(scenes)),scenes);ax.set_xticks(range(len(keys)),keys,rotation=25,ha='right')
        ax.set_title(ds+' converged full registered cohort');fig.colorbar(im,ax=ax)
        fig.savefig(output/(ds+'_scene_metrics.png'),dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),layout='constrained')
    bands=['0-10m','10-20m','20-40m','40-80m']
    for ax,ds in zip(axes,datasets[2:]):
        for method,identity in [('converged','native'),('OVI','native'),('RayFronts','cc26')]:
            values=[]
            for band in bands:
                g=next(g for g in summary if g['dataset']==ds and g['method']==method and g['identity']==identity and g['range']==band)
                v=g['metrics']['semantic_miou']['full_cohort'];values.append(v['mean'] if v else np.nan)
            ax.plot(bands,values,marker='o',label=method)
        ax.set_title(ds+' semantic mIoU');ax.grid(alpha=.2);ax.legend()
    fig.savefig(output/'outdoor_distance_semantics.png',dpi=180);plt.close(fig)


if __name__=='__main__': main()
