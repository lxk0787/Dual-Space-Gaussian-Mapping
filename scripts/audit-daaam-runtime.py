#!/usr/bin/env python3
"""Record native baseline dependencies, actual checkpoints and compatibility failures."""
import json
import importlib.util
from pathlib import Path
import subprocess
import re
import numpy as np
from gmmapro.outdoor.findanything_gt_input import record

ROOT = Path('/runs/outdoor-daaam-sam3-20260922')
spec = importlib.util.spec_from_file_location('daaam_metrics', Path(__file__).with_name('report-outdoor-unified-candidate.py'))
helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
repos = [Path('/data/external') / n for n in ('DAAAM', 'DAAAM-ROS', 'Khronos-DAAAM', 'Hydra-ROS-DAAAM', 'sam3')]
repos += sorted(Path('/data/external/daaam-deps').iterdir())
sources = []
for p in repos:
    if not (p / '.git').exists():
        continue
    sources.append(dict(path=str(p), commit=subprocess.check_output(['git', '-C', str(p), 'rev-parse', 'HEAD'], text=True).strip(),
                        dirty=subprocess.check_output(['git', '-C', str(p), 'status', '--short'], text=True).strip()))
weights = sorted(Path('/checkpoints/DAAAM').glob('**/*.safetensors'))
weights += [Path('/checkpoints/DAAAM/PE-Core-L14-336/PE-Core-L14-336.pt'),
            Path('/checkpoints/DAAAM/fastsam/FastSAM-x.pt'), Path('/checkpoints/DAAAM/reid/clip_general.pt'),
            Path('/checkpoints/SAM3/sam3.pt')]
result = dict(schema='daaam_runtime_provenance_v1', sources=sources,
              hydra_archive=dict(commit='f9fc834b07f1c9d3207fee674747f17c41a75262',
                                 archive=record(Path('/data/external/downloads/hydra-daaam-f9fc834.tar.gz'))),
              checkpoints=[record(p) for p in weights if p.is_file()],
              environments=[record(ROOT / n) for n in ('daaam-python-freeze.txt', 'sam3-python-freeze.txt', 'daaam-cpp-conda-explicit.txt')],
              tests=[record(ROOT / 'logs' / n) for n in ('pytest-final.log', 'ctest-final.log', 'transport-tests-r3.log', 'daaam-compat-tests-v2.log')],
              compatibility=['Isolated Python3.12/Torch2.8cu128; no modification of existing gmmappro/ovo environments',
                             'Conda C++ compiler/runtime; glog0.7 pkgconfig shim; cstdint forced include for upstream pose_graph_tools',
                             'PCL1.14/OpenCV4.10, TBB headers, ZeroMQ enabled; upstream native algorithms unchanged',
                             'Official ROS-free entry requires an explicit metadata/graph transport adapter; no silently deleted semantic feedback',
                             'Spawn worker orchestrator-first import order avoids official circular import',
                             'PT checkpoints replace machine-specific TensorRT engines; same model architectures',
                             'Native Z-up world adapter and native depth-cap-before-uint16; inverse world rotation before external evaluation'],
              failures=[dict(attempt='native-smoke-r1', error='Missing ROS visualizer/metadata sink and initial ZMQ support; zero valid frames'),
                        dict(attempt='transport-smoke-r1', error='Official spawned assignment worker circular import; interrupted and preserved'),
                        dict(attempt='full-Downtown', error='Diagnostic pre-Z-up world adaptation; not a final comparable result'),
                        dict(attempt='full-Downtown-r2', error='Interrupted before evaluation: cached input pose mutation identified and fixed by copying'),
                        dict(attempt='full-kitti360', error='Official tracker empty (0,) array indexing; compatibility patch a0e3607, failed attempt retained')],
              dense_evaluation_limitation='DAAAM is natively a scene-graph description/retrieval method. Its unannotated TSDF background is not a dense semantic prediction. Native object-mesh/PE-to-fixed-vocabulary metrics are a diagnostic adapter, not paper NaVQA/SG3D scores. Fixed selected-frame cadence interacts with native minobs8/query120; do not interpret low diagnostic scores as paper reproduction.')
result['native_runs'] = []
for p in sorted(ROOT.glob('daaam-*/status.json')):
    s = json.loads(p.read_text())
    row = dict(path=str(p.parent), source=record(p), status=s['status'],
               frames=s.get('frames_processed'), expected=s.get('expected_frames'), failures=s.get('failures', []),
               elapsed_s=s.get('elapsed_s'), native_stats=s.get('native_stats'),
               annotations_at_last_frame=s.get('annotations_at_last_frame'),
               visual_features_at_last_frame=s.get('visual_features_at_last_frame'))
    row['native_time_epoch_validated'] = s.get('timestamp_epoch_offset_s', 0.) >= 100.
    for name in ('postsave_cleanup.json', 'supervisor.json', 'interruption_reason.json'):
        if (p.parent / name).is_file():
            row[name] = dict(source=record(p.parent / name), record=json.loads((p.parent / name).read_text()))
    timings = p.parent / 'callback_timing.json'
    if timings.is_file():
        values = np.asarray([r['transport_s'] for r in json.loads(timings.read_text())])
        if len(values):
            row['adapter_transport_s'] = dict(mean=float(values.mean()), p95=float(np.percentile(values, 95)),
                                             total=float(values.sum()), source=record(timings))
    row['native_serialized_files'] = [record(p.parent / name) for name in
                                      ('final_drained/dsg.json', 'hydra_output/backend/dsg_with_mesh.json')
                                      if (p.parent / name).is_file()]
    main_log = p.parent / 'logs/MainProcess.log'
    if main_log.exists():
        depths = re.findall(r'Number of tracks with valid depth: (\d+) / (\d+)', main_log.read_text(errors='replace'))
        if depths:
            values = np.asarray(depths, dtype=int)
            row['depth_eligibility'] = dict(logged_frames=len(values), valid_tracks=int(values[:, 0].sum()),
                                            total_tracks=int(values[:, 1].sum()),
                                            ratio=float(values[:, 0].sum() / max(1, values[:, 1].sum())), source=record(main_log))
    row['worker_errors'] = []
    row['worker_gpu_logs'] = []
    for log in sorted((p.parent / 'logs').glob('*Worker*.log')):
        content = log.read_text(errors='replace').splitlines()
        errors = [line for line in content if '| ERROR' in line]
        if errors:
            row['worker_errors'].append(dict(source=record(log), error_lines=len(errors), first=errors[:3]))
        row['worker_gpu_logs'].extend(line for line in content if '[GPU] CUDA_VISIBLE_DEVICES=' in line)
    result['native_runs'].append(row)
result['dense_exports'] = []
for p in sorted(ROOT.glob('daaam-surface-*/manifest.json')):
    s = json.loads(p.read_text())
    row = {k: s[k] for k in ('dataset', 'points', 'unlabeled_fraction', 'described_labels', 'objects', 'condition')}
    row['source'] = record(p)
    row['native_layers'] = s.get('native_layers')
    row['body_frame_condition'] = s.get('body_frame_condition', 'Earlier Python camera-as-body adapter; no calibrated robot ground frame')
    state = json.loads(Path(s['run_status']['path']).read_text())
    input_manifest = json.loads(Path(state['input']['path']).read_text())
    row['depth_input'] = 'cached dense stereo' if input_manifest.get('stereo_input') else 'original registered sensor'
    row['native_run'] = str(Path(s['run_status']['path']).parent)
    run_audit = next(r for r in result['native_runs'] if r['path'] == row['native_run'])
    row['native_worker_tasks_valid'] = not run_audit['worker_errors']
    row['native_time_epoch_validated'] = run_audit['native_time_epoch_validated']
    metrics = p.parent / 'evaluation' / {'kitti360': 'scene_metrics.json', 'semantickitti': 'metrics.json', 'tartanground': 'summary.json'}[s['dataset']]
    row['evaluation_status'] = 'pending'
    if metrics.is_file():
        try:
            row['dense_diagnostic_metrics'] = helper.finite(helper.evaluate_metrics(s['dataset'], p.parent))
            row['evaluation_source'] = record(metrics)
            row['evaluation_status'] = 'complete_diagnostic_not_paper_reproduction'
        except Exception as error:
            row['evaluation_status'] = 'validation_failed'
            row['error'] = str(error)
    result['dense_exports'].append(row)
target = ROOT / 'runtime_provenance.json'
target.write_text(json.dumps(result, indent=2) + '\n')
report = Path('/root/gmmappro/reports/latest/outdoor_u7_sam3_daaam_20260922')
report.mkdir(parents=True, exist_ok=True)
(report / 'daaam_status.json').write_text(json.dumps(result, indent=2) + '\n')
lines = ['# DAAAM native core: dense-output diagnostic', '', result['dense_evaluation_limitation'], '',
         'This table is separate from the controlled SAM3/U7 comparison. Unannotated background is not filled from neighboring objects; missing evaluation is N/A, never zero.', '',
         '## Final runs with healthy workers and validated time epoch', '',
         '| Dataset / depth | Evaluation status | Native objects | Described IDs | Surface unlabeled | mIoU | f-mIoU | AP25 / AP50 / AP75 |',
         '|---|---|---:|---:|---:|---:|---:|---|']
fmt = lambda x: 'N/A' if x is None else f'{x:.5f}'
final_exports = [r for r in result['dense_exports'] if r['native_worker_tasks_valid'] and r['native_time_epoch_validated']]
for row in final_exports:
    m = row.get('dense_diagnostic_metrics', {})
    lines.append('| ' + ' | '.join([row['dataset'] + ' / ' + row['depth_input'], row['evaluation_status'], str(len(row['objects'])), str(row['described_labels']),
                 fmt(row['unlabeled_fraction']), fmt(m.get('semantic_miou')), fmt(m.get('semantic_fmiou')),
                 ' / '.join(fmt(m.get('instance_' + x)) for x in ('ap25', 'ap50', 'ap75'))]) + ' |')
for row in final_exports:
    m = row.get('dense_diagnostic_metrics', {})
    if row['dataset'] == 'semantickitti' and m:
        inst = m.get('instance') or {}
        lines += ['', 'SemanticKITTI scan-macro instance metrics (not AP): `' + json.dumps(inst) + '`', '']
lines += ['', '## Preserved earlier diagnostic / invalid attempts', '',
          '| Run | Worker tasks valid | Time epoch valid | Evaluation state |',
          '|---|---|---|---|']
for row in result['dense_exports']:
    if row['native_worker_tasks_valid'] and row['native_time_epoch_validated']:
        continue
    lines.append('| ' + ' | '.join([Path(row['native_run']).name, str(row['native_worker_tasks_valid']),
                 str(row['native_time_epoch_validated']), row['evaluation_status']]) + ' |')
lines += ['', 'These earlier scores are retained in `daaam_status.json`, not promoted to valid baseline accuracy.', '',
          '## Native runtime (no stereo preprocessing or export/evaluation time)', '',
          '| Run | Frames | Elapsed s | CV mean s/frame | Hydra/Khronos mean s/frame | Adapter mean s/frame |',
          '|---|---:|---:|---:|---:|---:|']
for row in result['native_runs']:
    if not row['native_time_epoch_validated'] or row['worker_errors']:
        continue
    stats = row.get('native_stats') or {}
    lines.append('| ' + ' | '.join([Path(row['path']).name, str(row.get('frames') or 'pending'),
                 fmt(row.get('elapsed_s')), fmt(stats.get('cv_avg_time')), fmt(stats.get('hydra_avg_time')),
                 fmt((row.get('adapter_transport_s') or {}).get('mean'))]) + ' |')
lines += ['', 'Native CODa retains 20m depth, minobs8, query120 and object-volume filtering. Sparse selected input changes temporal persistence compared with the paper capture stream. Mesh-only dense support also excludes graph-only background descriptions.',
          'Code-level cause of unknown background: the pinned CODa `active_window.projective_integrator` does not configure `semantic_integrator`. Hydra declares it optional (`projective_integrator.cpp:101`) and updates voxel label likelihoods only when it exists (`:300`). `with_semantics: true` allocates storage but does not enable that update. This was not silently changed to create a new dense baseline.',
          'Native object extraction also rejects confidence <=0.5. With `confidence=min(observations/(2*8),1)`, at least 9 observations are needed, in addition to actual reconstruction and volume bounds. Two-dimensional proposals or graph-only descriptions therefore do not imply dense 3D instance support.',
          'Late DAM corrections are drained for final-map export. This is not a strict causal online semantic score. A saved result and a clean process exit are separate: shutdown hangs and all failed attempts are recorded in `daaam_status.json`.',
          'The Python native `dsg_nodes` statistic is a placeholder: use exported native object counts, not that zero counter.',
          'Native upstream compatibility patches: `a0e3607` (empty track shape + reset warmup image state) and `ac3c6b7` (no eligible tracks returns no work, not a None-unpack exception), with 4 CPU regression tests. KITTI r2 started with the first patch before its commit was created; the base commit in its startup record must not be mistaken for an unpatched checkout.',
          'Sparse KITTI input fails the native per-mask >=25% positive-depth eligibility gate. Its runs produced zero eligible grounding tracks and caught None-unpack errors, so these are invalid baseline results, even when a diagnostic evaluator produced zeros. The partial sparse SemanticKITTI attempt was stopped and is NOT reported as a full-scene score. Dense-stereo retries reuse hashed existing FoundationStereo-Small caches, not new inference or GT depth.',
          'Early runs inherited an Ultralytics CUDA-visible-device rewrite: the spawned grounding worker actually used physical GPU0. This device-routing error is preserved in worker logs, not hidden behind the requested GPU index. Subsequent stereo runs explicitly pin grounding.cuda_device to the selected physical GPU and restore parent visibility before spawning.', '',
          'Zero-based clocks also exposed native uint64 timestamp-minus-window underflow in ExternalTracker during the first10s. Final `*-epoch` runs add a fixed 1,000,000s offset (no change to frame gaps, poses or evaluation coordinates). Earlier warmup-affected runs are diagnostic only; incomplete stereo attempts were preserved and restarted using the same cached inputs.', '',
          'Additional scope limitation: the official Python RGB-D integration uses camera-as-body, without dataset-specific robot-base/ground extrinsics. CODa traversability scans [body_z, body_z+0.5m] (`traversability_estimator.cpp:116`). Downtown final graph has zero place nodes; object meshes and graph descriptions cannot be called a reproduction of the complete robot scene graph/ground-region pipeline. No invented ground-plane or background labels are added to improve dense scores.', '',
          'Raw native outputs and hashes: `/runs/outdoor-daaam-sam3-20260922/`; no published DAAAM scores are claimed reproduced.']
(report / 'DAAAM.md').write_text('\n'.join(lines) + '\n')
print(target)
