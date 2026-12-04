#!/usr/bin/env python3
"""Audit reusable full-scene results; missing runs remain explicit, never zero."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from gmmapro.outdoor.findanything_gt_input import record

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT/'configs/benchmark/outdoor_three_fullscene_v1.json'
NEW = Path('/runs/outdoor-fullscene-baselines-20260914')


def read(p):
    return json.loads(Path(p).read_text())


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'scripts'/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def kitti_semantic(path):
    sys.path.insert(0, '/data/external/kitti360Scripts')
    from kitti360scripts.helpers.labels import name2label
    s = read(path)
    names = [k for k, v in s['classScores'].items() if np.isfinite(v)]
    ids = [name2label[k].trainId for k in names]
    cm = np.asarray(s['confMatrix'], float)
    mass = cm[ids].sum(1)
    tp = cm[ids, ids]
    iou = np.asarray([s['classScores'][k] for k in names])
    return dict(semantic_miou=s['averageScoreClasses'], semantic_fmiou=float(mass@iou/mass.sum()),
                semantic_macc=float(np.mean(tp[mass>0]/mass[mass>0])),
                semantic_accuracy=float(tp.sum()/mass.sum()), class_iou=s['classScores'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=ROOT/'reports/latest/outdoor_three_fullscene')
    a = p.parse_args()
    config = read(SUITE)
    rows = []
    failures = []
    for label, path, resolution in [
        ('FindAnything SK08 strict export', Path('/runs/outdoor-fullscene-findanything-semantickitti-export.log'), 'Nonfinite native feature rejected; explicit unknown-policy re-export retains all identities and geometry'),
        ('FindAnything Downtown CPU evaluator', Path('/runs/outdoor-fullscene-findanything-tartanground-evaluation.log'), 'Official RayFronts kNN path calls cuda(); rerun only evaluator on explicitly selected GPU, no mapping rerun'),
        ('FindAnything Downtown redundant fast export', Path('/runs/outdoor-fullscene-findanything-tartanground-export-fast.log'), 'Old exporter completed before cancellation; new attempt refused overwrite, completed original surface retained')]:
        if path.is_file() and 'Traceback' in path.read_text():
            failures.append(dict(stage=label, log=record(path), resolution=resolution, scope='retained execution failure, not an omitted scene'))
    for path in NEW.glob('worker-*.json'):
        worker = read(path)
        failures.extend(dict(worker=str(path), **failure) for failure in worker.get('failures', []))
    kref = read(config['scenes']['kitti360_0000']['frame_reference'])['selected_frames']

    def add(scene, method, metrics, sources, **extra):
        rows.append(dict(scene=scene, method=method, status='complete_reused',
            frames=config['scenes'][scene]['expected_frames'], metrics=metrics,
            sources=[record(x) for x in sources], **extra))

    helper = load('report-kitti360-full-recheck')
    run = Path('/runs/kitti360-v22-full0000-recheck-20260914/seq0000/seed-0')
    assert read(run/'manifest.json')['selected_frames'] == kref
    gm = helper.metrics(run, 'static')
    add('kitti360_0000', 'GMMap-v22', gm, [run/'manifest.json', run/'scene_metrics.json', run/'resolved_config.json'],
        note='Legacy frozen full-scene reference; not promoted v73', seed=0)
    v73 = read(ROOT/'reports/latest/kitti360_v73_full0000_20260914/metrics.json')
    for method, key in [('GMMap-v73-control', 'control'), ('GMMap-v73-consensus', 'consensus')]:
        add('kitti360_0000', method, v73['metrics'][key]['static'],
            [ROOT/'reports/latest/kitti360_v73_full0000_20260914/metrics.json'], seed=0,
            note='Official evaluation recovered from final map; last five timing records missing; not promoted')
    for method, folder in [('RayFronts', 'rayfronts'), ('NACLIP-3D', 'naclip_3d')]:
        run = Path('/runs/postdeadline-20260912-baselines/kitti360-public9-v22-matched/seq0000')/folder
        m = read(run/'scene_metrics.json')
        assert m['selected_frames'] == kref and m['semantic_eval']['windows'] == 44
        assert all('/static/' in r['window'] for r in m['semantic_projection']['records'])
        metrics = kitti_semantic(m['semantic_eval']['result'])
        metrics['instance'] = None
        add('kitti360_0000', method, metrics, [run/'manifest.json', run/'scene_metrics.json', m['semantic_eval']['result']],
            native_instance_ids=False, seed=0, note='Official encoder+mapper, dataset adapter; native instance N/A')

    roots = [('RayFronts', 'rayfronts-public-full80m'), ('NACLIP-3D', 'naclip3d-public-full80m'), ('Trident-3D', 'trident-public-full80m')]
    for method, folder in roots:
        run = Path('/runs/deadline-20260912-outdoor-baselines')/folder/'seq08'
        m = read(run/'manifest.json')
        count = len(m['selected_frames']) if isinstance(m['selected_frames'], list) else m['selected_frames']
        assert count == 4071 and m['max_depth_m'] == 80 and m['voxel_m'] == .5
        if isinstance(m['selected_frames'], list):
            assert m['selected_frames'] == list(range(4071))
        else:
            assert [m['resolved_args'][k] for k in ('sequence', 'start', 'end', 'step')] == [8, 0, 4071, 1]
        result = read(run/'evaluation/metrics.json')
        assert result['frames'] == 4071
        sem = result['semantic_official']
        score = run/'official_api/semantic/scores.txt'
        scores = yaml.safe_load(score.read_text())
        assert np.isclose(scores['iou_mean'], sem['miou'])
        metrics = dict(semantic_miou=scores['iou_mean'], semantic_fmiou=sem['frequency_weighted_iou'],
            semantic_macc=sem['mean_accuracy'], semantic_accuracy=sem['accuracy'],
            official_api_accuracy=scores['accuracy_mean'], instance=None,
            class_iou={k[4:]: v for k, v in scores.items() if k.startswith('iou_') and k != 'iou_mean'})
        add('semantickitti_08', method, metrics, [run/'manifest.json', run/'evaluation/metrics.json', score],
            native_instance_ids=False, seed=0,
            note='Official API mIoU; strict local coverage-inclusive OA and API accuracy reported separately')
    run = Path('/runs/deadline-20260912-outdoor-dev/v56-fastsam-language-full/seq08/seed-0')
    completion = ROOT/'reports/latest/deadline_20260912/outdoor_development/full_v56/complete_20260912T0723Z.json'
    old = read(completion)
    m = read(run/'manifest.json')
    assert m['selected_frames'] == list(range(4071))
    metrics = dict(semantic_miou=old['official_api']['semantic']['miou_19_class'],
        official_api_accuracy=old['official_api']['semantic']['accuracy_avg'],
        instance=old['native_instance_scan_macro'], panoptic=old['official_api']['panoptic'],
        four_d_panoptic=old['official_api']['four_d_panoptic'])
    sem = read(run/'scene_metrics.json')['gmmap']['semantic_official']
    metrics.update(semantic_fmiou=sem['frequency_weighted_iou'], semantic_macc=sem['mean_accuracy'],
                   semantic_accuracy=sem['accuracy'], per_class_iou=sem['class_iou'])
    add('semantickitti_08', 'GMMap-v56', metrics, [completion, run/'manifest.json', run/'scene_metrics.json'], seed=0,
        note='Legacy completed full reference, not recent 100-frame v72')

    scene = 'tartanground_Downtown_P0000'
    expected_gt = config['scenes'][scene]['ground_truth_sha256']
    for method, run in [('RayFronts', Path('/runs/rayfronts-official-naradio-depth100/TartanAirDataset/Downtown'))] + [
        (name, Path('/runs/rayfronts-official-baselines')/folder/'TartanAirDataset/Downtown')
        for name, folder in [('NACLIP-3D', 'naclip'), ('Trident-3D', 'trident'), ('ConceptFusion-3D', 'conceptfusion')]]:
        assert record(run/'semseg_gt.pt')['sha256'] == expected_gt
        cfg = yaml.safe_load((run/'cfg.yaml').read_text())
        assert cfg['dataset']['frame_skip'] == 10 and cfg['dataset']['depth_cutoff'] == 100
        assert cfg['dataset']['sequence'] == 'P0000' and cfg['k'] == 5
        assert cfg['classes_to_ignore'] == [] and cfg['classes_to_eval'] == []
        with (run/'semseg_final_summary_results.csv').open() as f:
            summary = next(csv.DictReader(f))
        metrics = dict(semantic_miou=float(summary['miou']), semantic_fmiou=float(summary['fmiou']),
            semantic_accuracy=float(summary['acc']), instance=None)
        with (run/'semseg_final_class_results.csv').open() as f:
            classes = list(csv.DictReader(f))
        metrics['class_iou'] = {r['label']: float(r['iou']) for r in classes}
        recall = [float(r['tp'])/(float(r['tp'])+float(r['fn'])) for r in classes if float(r['tp'])+float(r['fn']) > 0]
        metrics['semantic_macc'] = float(np.mean(recall))
        add(scene, method, metrics, [run/'cfg.yaml', run/'semseg_final_summary_results.csv', run/'semseg_final_class_results.csv', run/'semseg_gt.pt'], seed=cfg['seed'],
            note='Official RayFronts complete trajectory, published seed/config retained; no persistent instance GT')
    for method, path in [('GMMap-v17', Path('/runs/tartanground-outdoor-view-consistency-v17-dev/Downtown/seed-0/official_exact_gmmap/summary.json')),
                         ('OVI-adapted', Path('/runs/ovi-adapted-tartanground-v1/semantic-surface/Downtown/official_exact/summary.json'))]:
        result = read(path)
        assert result['artifacts']['ground_truth']['sha256'] == expected_gt
        assert result['protocol'] == dict(knn_k=5, voxel_m=1.0)
        sem = result['metrics']
        metrics = dict(semantic_miou=sem['miou'], semantic_fmiou=sem['fmiou'], semantic_accuracy=sem['accuracy'],
            semantic_macc=float(np.mean([t/(t+f) for t,f in zip(sem['tp'],sem['fn']) if t+f>0])),
            per_class_iou=sem['per_class_iou'], instance=None)
        add(scene, method, metrics, [path], note='Same hashed GT and RayFronts exact surface evaluator')

    # Newly completed runs enter only after validating their whole-scene ledger.
    for method, folder in [('OVI-adapted', 'ovi-kitti360-evaluation'), ('FindAnything-adapted', 'findanything-kitti360-evaluation'), ('Trident-3D', 'trident-kitti360')]:
        run = NEW/folder
        metric_path = run/'scene_metrics.json'
        if not metric_path.is_file():
            continue
        result = read(metric_path)
        if result.get('status') == 'failed':
            failures.append(dict(method=method, scene='kitti360_0000', source=record(metric_path), failures=result['failures']))
            continue
        assert result.get('selected_frames', result.get('source_frame_ids')) == kref
        assert result['semantic_eval']['windows'] == 44
        metrics = kitti_semantic(result['semantic_eval']['result'])
        metrics['instance'] = None
        sources = [metric_path, result['semantic_eval']['result']]
        if result.get('instance_eval'):
            inst = read(result['instance_eval']['result'])
            overlaps = np.asarray(inst['overlaps'])
            ap = np.asarray(inst['resultApMatrix'])
            idx = np.flatnonzero(np.isclose(overlaps,.75))
            metrics.update(instance_ap=inst['averages']['allAp'], instance_ap25=inst['averages']['allAp25%'],
                instance_ap50=inst['averages']['allAp50%'], instance_ap75=float(np.nanmean(ap[0,:,idx])))
            sources.append(result['instance_eval']['result'])
        add('kitti360_0000', method, metrics, sources, seed=0, note='New complete frozen full-scene adapter run')
        if method == 'FindAnything-adapted':
            rows[-1].update(sensor_condition='Sparse projected LiDAR, not official stereo-depth frontend',
                interpretation='Sensor-input adaptation diagnostic; not evidence of superiority over the complete official stereo pipeline')

    for method, folder in [('OVI-adapted', 'ovi-semantickitti-evaluation/fullscan'), ('FindAnything-adapted', 'findanything-semantickitti-evaluation-parallel')]:
        run = NEW/folder
        if not (run/'metrics.json').is_file():
            continue
        result = read(run/'metrics.json')
        assert result['frames'] == 4071
        api = result['official_api']
        if not api['ran'] or any(r['returncode'] for r in api['commands']):
            failures.append(dict(method=method, scene='semantickitti_08', reason='official API incomplete/failed', source=record(run/'metrics.json')))
            continue
        sem = result['semantic_official']
        scores = api['scores']['official_semantic']
        assert np.isclose(scores['iou_mean'], sem['miou'])
        metrics = dict(semantic_miou=scores['iou_mean'], semantic_fmiou=sem['frequency_weighted_iou'],
            semantic_macc=sem['mean_accuracy'], semantic_accuracy=sem['accuracy'],
            official_api_accuracy=scores['accuracy_mean'], instance=result['instance_official_scan_macro'],
            panoptic=api['scores']['official_panoptic'], four_d_panoptic=api['scores']['four_d_panoptic'], per_class_iou=sem['class_iou'])
        add('semantickitti_08', method, metrics, [run/'metrics.json'], seed=0, note='Complete 4071 scans, original native instance IDs; no CC surrogate')

    path = NEW/'findanything-tartanground-evaluation/summary.json'
    if path.is_file():
        result = read(path)
        assert result['artifacts']['ground_truth']['sha256'] == expected_gt
        sem = result['metrics']
        add('tartanground_Downtown_P0000', 'FindAnything-adapted', dict(semantic_miou=sem['miou'],
            semantic_fmiou=sem['fmiou'], semantic_accuracy=sem['accuracy'], per_class_iou=sem['per_class_iou'],
            semantic_macc=float(np.mean([t/(t+f) for t,f in zip(sem['tp'],sem['fn']) if t+f>0])), instance=None),
            [path, NEW/'findanything-tartanground-surface/manifest.json'], seed=0, note='Native full 103-frame run; same RayFronts GT and evaluator')

    # Missing cells remain visible. Never fill a full cell using a short-prefix score.
    for scene, definition in config['scenes'].items():
        for method in definition['required_baselines']:
            if not any(r['scene'] == scene and r['method'] == method for r in rows):
                rows.append(dict(scene=scene, method=method, status='pending_full_run', metrics=None,
                    frames=definition['expected_frames'], reason='No validated complete result imported yet'))
    a.output.mkdir(parents=True, exist_ok=True)
    helper.write(a.output/'scene_wise.json', dict(suite=record(SUITE), rows=rows, failures=failures,
        cross_dataset_macro=None, scene_bootstrap95=None, seed_std=None,
        limitation='Three different development datasets; different label/instance protocols; no pooled macro or single-seed significance claim'))
    helper.write(a.output/'execution_status.json', dict(workers={p.name: read(p) for p in NEW.glob('worker-*.json')},
        failures=failures, status='complete' if all(r['metrics'] is not None for r in rows) else 'in_progress'))
    lines = ['# Three full outdoor development scenes', '',
        '冻结完整登记范围，旧短测不进入此表。该目录是持续更新的基线台账；pending 不是零分或完成。', '',
        'KITTI0000: 955 selected valid posed frames / static 44 windows; SemanticKITTI08: all 4071 frames; Downtown P0000: all 103 selected frames.', '',
        '后续候选必须完成三个范围才晋级；不按短片段排名。跨数据集不混算宏均值，三者分别保留自己的统一评测代码。', '',
        '| Scene | Method | status | mIoU | f-mIoU | mAcc | strict OA |',
        '|---|---|---|---:|---:|---:|---:|']
    fmt = lambda v: 'N/A' if v is None else f'{v:.5f}'
    for row in rows:
        m = row['metrics'] or {}
        lines.append('| '+' | '.join([row['scene'], row['method'], row['status']]+[fmt(m.get(k)) for k in ('semantic_miou','semantic_fmiou','semantic_macc','semantic_accuracy')])+' |')
    lines += ['', '## KITTI-360 原生实例评测', '',
        '官方静态窗口 AP 只评 building/car；不可解读为全部19个语义类别的实例性能。', '',
        '| Method | AP25 | AP50 | AP75 | APall |', '|---|---:|---:|---:|---:|']
    for row in rows:
        if row['scene'] == 'kitti360_0000':
            m = row['metrics'] or {}
            lines.append('| '+' | '.join([row['method']]+[fmt(m.get(k)) for k in
                ('instance_ap25','instance_ap50','instance_ap75','instance_ap')])+' |')
    lines += ['', '## SemanticKITTI 原生实例与全景评测', '',
        '逐扫描 one-to-one F1 不是 AP；PQ/LSTQ 使用官方 API。语义方法没有原生实例输出时记 N/A，不用连通分量伪造实例。', '',
        '| Method | matched instance mIoU | F1@25 | F1@50 | F1@75 | PQ | LSTQ |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        if row['scene'] == 'semantickitti_08':
            m = row['metrics'] or {}
            inst, pq, four = m.get('instance') or {}, m.get('panoptic') or {}, m.get('four_d_panoptic') or {}
            values = [inst.get('matched_instance_miou',inst.get('matched_miou'))]
            values += [inst.get('one_to_one_f1_'+k,inst.get('f1_'+k)) for k in ('25','50','75')]
            values += [pq.get('pq_mean',pq.get('pq')),four.get('lstq')]
            lines.append('| '+' | '.join([row['method']]+[fmt(v) for v in values])+' |')
    lines += ['', 'TartanGround 当前协议没有持久3D实例 GT，实例指标均为 N/A。', '',
        '完整原始指标、逐类 IoU、来源 SHA 见 scene_wise.json。', '',
        'SemanticKITTI official API accuracy 与 coverage-inclusive strict OA 的忽略项不同，两者单列，不能混用。FindAnything 采用官方网络/建图的 sensor-input 适配，不称未公开论文协议精确复现。', '',
        '特别限制：KITTI FindAnything 行采用投影 LiDAR 稀疏深度，不是其官方立体深度前端；这行只能作传感器适配诊断，不能据此宣称超过完整官方 FindAnything。Downtown 的低分伴随约60.8%有效GT查询点未标注，见 tartanground_label_coverage.json/png；不要简单归因于分类网络差。', '',
        '这些是开发场景、历史冻结种子；尚非独立测试集或三种子主表。全范围仍采用固定采样步长，不代表所有原始 RGB 帧。', '',
        '复现：`PYTHONPATH=src OPENBLAS_NUM_THREADS=1 /opt/conda/envs/gmmappro/bin/python scripts/report-outdoor-three-fullscene.py`', '']
    (a.output/'README.md').write_text('\n'.join(lines))
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, scene in zip(axes, config['scenes']):
        ready = [r for r in rows if r['scene'] == scene and r['metrics']]
        labels = [('FindAnything (sparse*)' if scene == 'kitti360_0000' and r['method'] == 'FindAnything-adapted'
                   else r['method']) for r in ready]
        ax.barh(labels, [r['metrics']['semantic_miou'] for r in ready])
        ax.set_title(scene)
        ax.set_xlabel('Full registered scene semantic mIoU')
    fig.text(.01, .01, '* KITTI FindAnything: sparse LiDAR adaptation, not official stereo frontend.', fontsize=9)
    fig.tight_layout(rect=(0,.045,1,1))
    fig.savefig(a.output/'fullscene_semantic_comparison.png', dpi=160)
    plt.close(fig)
    from gmmapro.evaluation.semantic_kitti import OFFICIAL_CLASS_NAMES
    comparisons = {}
    for scene, ours in [('kitti360_0000','GMMap-v22'), ('semantickitti_08','GMMap-v56'), ('tartanground_Downtown_P0000','GMMap-v17')]:
        own = next(r['metrics'] for r in rows if r['scene']==scene and r['method']==ours)
        ref = next(r['metrics'] for r in rows if r['scene']==scene and r['method']=='RayFronts')
        ref_classes = ref['class_iou']
        own_classes = own.get('class_iou')
        if own_classes is None:
            names = list(OFFICIAL_CLASS_NAMES[1:]) if scene=='semantickitti_08' else list(ref_classes)
            own_classes = dict(zip(names,own['per_class_iou']))
        values = {name: dict(ours=own_classes[name], rayfronts=ref_classes[name],
                            delta=own_classes[name]-ref_classes[name])
                  for name in ref_classes if name in own_classes and own_classes[name] is not None and np.isfinite(ref_classes[name])}
        comparisons[scene] = dict(ours=ours, reference='RayFronts', per_class=values,
                                 note='Full-scene development diagnostic, not GT used by inference')
        names = sorted(values,key=lambda k:values[k]['delta'])
        fig,ax=plt.subplots(figsize=(8,max(4,len(names)*.23)))
        delta=[100*values[n]['delta'] for n in names]
        ax.barh(names,delta,color=['tab:orange' if d<0 else 'tab:blue' for d in delta])
        ax.axvline(0,color='black',lw=.6)
        ax.set_xlabel('Class IoU difference vs RayFronts (percentage points)')
        ax.set_title(scene+' / '+ours+' / full registered trajectory')
        fig.tight_layout();fig.savefig(a.output/f'{scene}_class_gap.png',dpi=160);plt.close(fig)
    helper.write(a.output/'class_gaps_vs_rayfronts.json',comparisons)
    coverage = {}
    for method, directory in [('GMMap-v17', Path('/runs/tartanground-outdoor-view-consistency-v17-dev/Downtown/seed-0/official_exact_gmmap')),
                             ('OVI-adapted', Path('/runs/ovi-adapted-tartanground-v1/semantic-surface/Downtown/official_exact')),
                             ('FindAnything-adapted', NEW/'findanything-tartanground-evaluation')]:
        source = directory/'official_aligned_prediction.npz'
        if not source.exists():
            continue
        with np.load(source) as z:
            gt = z['ground_truth']; pred = z['prediction']; valid = gt != 0
            coverage[method] = dict(gt_valid_points=int(valid.sum()), correct=float((pred[valid]==gt[valid]).mean()),
                unlabeled=float((pred[valid]==0).mean()), wrong_nonzero=float(((pred[valid]!=gt[valid])&(pred[valid]!=0)).mean()), source=record(source))
    helper.write(a.output/'tartanground_label_coverage.json',coverage)
    prior = NEW/'findanything-semantickitti-evaluation/predictions/sequences/08/predictions'
    parallel = NEW/'findanything-semantickitti-evaluation-parallel/predictions/sequences/08/predictions'
    compared = []
    for path in sorted(prior.glob('*.label')):
        other = parallel/path.name
        if not other.is_file():
            continue
        before,after=record(path),record(other)
        if before['sha256'] != after['sha256']:
            raise ValueError('parallel query changed existing scan prediction: '+path.name)
        compared.append(dict(frame=path.stem,sha256=before['sha256']))
    helper.write(a.output/'query_worker_equivalence.json', dict(one_worker_source=str(prior), eight_worker_source=str(parallel),
        compared_scans=len(compared), changed=0, records=compared,
        scope='Only overlapping completed scans audited byte-for-byte; no duplicate full-trajectory frontend or mapping'))
    fig,ax = plt.subplots(figsize=(8,3))
    bottom=np.zeros(len(coverage))
    for key,color in [('correct','tab:blue'),('wrong_nonzero','tab:orange'),('unlabeled','gray')]:
        values=[v[key] for v in coverage.values()]
        ax.barh(list(coverage),values,left=bottom,label=key,color=color);bottom+=values
    ax.set_xlabel('Fraction of all valid GT query points');ax.set_title('Downtown full trajectory: error source');ax.legend(loc='lower right')
    fig.tight_layout();fig.savefig(a.output/'tartanground_label_coverage.png',dpi=160);plt.close(fig)
    print(json.dumps(dict(complete=sum(r['metrics'] is not None for r in rows), pending=sum(r['metrics'] is None for r in rows), output=str(a.output))))


if __name__ == '__main__':
    main()
