#!/usr/bin/env python3
"""Resumable, CPU-only full-cohort evaluation of the frozen converged readout.

Uses independently saved causal maps, never fits to GT or reruns frontends.
Reuses a score only after exact prediction equality and provenance checks.
This is final-map readout evaluation, NOT an end-to-end online speed benchmark.
"""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIELD = Path('/runs/outdoor-field-v1-full-20260929')
BASE = Path('/runs/outdoor-baselines-full-v4-20260922')
NATIVE = Path('/runs/gmmap-build-shape-coherent-v1-cuda/python')
sys.path[:0] = [str(ROOT / 'src'), str(NATIVE)]
from gmmapro.outdoor.field_replay import atomic_json, digest


def read(path):
    return json.loads(Path(path).read_text())


def module(name):
    spec = importlib.util.spec_from_file_location(name.replace('-', '_'), ROOT / 'scripts' / (name + '.py'))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def record(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=digest(path), bytes=path.stat().st_size)


def verify(receipt):
    if digest(receipt['path']) != receipt['sha256']:
        raise ValueError('changed artifact: ' + receipt['path'])


def array_fingerprint(values):
    h = hashlib.sha256()
    for key in sorted(values):
        value = np.ascontiguousarray(values[key])
        h.update(key.encode()); h.update(str(value.dtype).encode())
        h.update(repr(value.shape).encode()); h.update(value.tobytes())
    return h.hexdigest()


def validate_release():
    receipt = module('run-three-branch').resolve('outdoor', [], 'converged')
    pins = receipt['architecture']['upstream']
    for name, key in [('GMMap', 'gmmap_commit'), ('OVI-MAP', 'ovi_commit')]:
        path = ROOT / 'third_party' / name
        head = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
        dirty = subprocess.check_output(['git', '-C', str(path), 'status', '--porcelain', '--untracked-files=no'], text=True)
        if head != pins[key] or dirty.strip():
            raise ValueError('pinned upstream mismatch: ' + name)
    import gmmap_cpp
    return dict(lock=receipt['release_lock'], native=record(gmmap_cpp.__file__),
                integration_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())


def prepare(root):
    source = ROOT / 'reports/latest/indoor_ovi_protocol_v25/scene_wise.json'
    tasks = []
    for dataset, methods in read(source).items():
        for row in methods['indoor_online_v25']:
            tasks.append(dict(id=f"{dataset}-{row['scene']}-s{row['seed']}", domain='indoor',
                              dataset=dataset, scene=row['scene'], seed=row['seed'], reference=row))
    old_plan = read(FIELD / 'plan.json')
    for scene in old_plan['scenes']:
        for seed in old_plan['seeds']:
            task = read(FIELD / 'tasks' / f"map-{scene['key']}-s{seed}.json")
            score = read(FIELD / 'tasks' / f"score-map-{scene['key']}-s{seed}.json")
            if task['status'] != 'complete' or score['status'] != 'complete':
                raise ValueError('incomplete reference: ' + task['id'])
            tasks.append(dict(id=f"{scene['key']}-s{seed}", domain='outdoor', dataset=scene['dataset'],
                              scene=scene['key'], seed=seed, reference=task['output'],
                              reference_score=str(Path(score['output']) / 'evaluation')))
    if len(tasks) != 138 or len({t['id'] for t in tasks}) != 138:
        raise ValueError('expected exactly 26 indoor + 20 outdoor scenes x 3 seeds')
    release = validate_release()
    plan = dict(schema='converged_full_readout_v1', release=release, tasks=tasks,
                reference_sources=[record(source), record(FIELD / 'plan.json')],
                online_mapping_rerun=False, threshold_changes=False, gpu_devices=[],
                protocols=dict(indoor='OVI Replica / ScanNet NYU40 local adaptation, not ScanNet200',
                               outdoor='static final map v4; .5m publication; 5NN; all 12 conditions'),
                note='Saved causal mapping seeds; current complete readout; never a new online throughput claim')
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'plan.json'
    if path.exists():
        old = read(path)
        for key in ('tasks', 'reference_sources', 'protocols'):
            if old[key] != plan[key]:
                raise ValueError('resume plan mismatch: ' + key)
        if old['release']['lock'] != release['lock'] or old['release']['native'] != release['native']:
            raise ValueError('resume release mismatch')
    else:
        atomic_json(path, plan)
    print(json.dumps(dict(plan=str(path), tasks=len(tasks))), flush=True)


def indoor_decode(task, dest):
    from plyfile import PlyData
    from gmmapro.evaluation.gmm_compression import load_model
    from gmmapro.representation import LineageGaussianBank, LineageGMMConfig
    row = task['reference']; source = Path(row['source']).parent
    verify(dict(path=row['source'], sha256=row['source_sha256']))
    receipts = []
    for name, rec in row['artifact_audit']['required_files'].items():
        item = dict(path=str(source / name), sha256=rec['sha256'])
        verify(item); receipts.append(item)
    post = read(source / 'postprocessed/postprocess.json')
    surface = Path(post['surface'])
    receipts += [record(surface), record(post['instance_semantics']), record(source / 'postprocessed/postprocess.json')]
    receipts += [record(p) for p in row['inputs'].values()]
    cfg = LineageGMMConfig(enabled=True, incremental=True, component_weight_mode='responsibility_confidence',
                           decode_score_mode='unified_responsibility')
    bank = LineageGaussianBank(cfg)
    bank._model = load_model(source / 'serialized_map/lineage_instance_gmm.bin')
    bank._model_revision = bank._revision
    ply = PlyData.read(surface)
    xyz = np.column_stack([ply['vertex'][k] for k in ('x', 'y', 'z')])
    tick = time.perf_counter(); labels = bank.decode(xyz); seconds = time.perf_counter() - tick
    changed = int(np.count_nonzero(labels != ply['vertex']['label']))
    np.savez_compressed(dest / 'decoded_labels.npz', labels=labels)
    candidate = None
    if changed:
        if labels.max(initial=0) > np.iinfo(ply['vertex']['label'].dtype).max:
            raise ValueError('surface label dtype overflow')
        ply['vertex'].data['label'] = labels
        candidate = dest / 'candidate.ply'; ply.write(candidate)
    atomic_json(dest / 'resolved_config.json', dict(decoder=asdict(cfg), original_postprocess=post,
                original_mapping_config=record(source / 'config.resolved.yaml')))
    return dict(changed=changed, points=len(labels), decode_s=seconds, sources=receipts,
                prediction=record(dest / 'decoded_labels.npz'), candidate=str(candidate) if candidate else None,
                metrics_reuse_allowed=changed == 0, source_surface=str(surface),
                saved_mapping_execution=row.get('execution'), performance_scope='historical mapping, not current runtime')


def outdoor_decode(task, dest):
    from gmmapro.outdoor.field_backend import FieldBackend
    from gmmapro.outdoor.field_evidence import FieldConfig
    from gmmapro.outdoor.field_support import EllipsoidSupportIndex
    from gmmapro.outdoor.field_observer import decode_surface
    source = Path(task['reference'])
    paths = sorted((source / 'field_map').glob('*'))
    paths += [source / 'raw_predictions/gmmap_instance_decode_inputs.npz',
              source / 'raw_predictions/gmmap.npz', source / 'startup_resolved_config.json', source / 'manifest.json']
    receipts = [record(p) for p in paths if p.is_file()]
    checkpoint, compatibility = adapt_field_checkpoint(source / 'field_map', dest / 'checkpoint_adapter')
    backend = FieldBackend.load(checkpoint)
    config = FieldConfig.from_mapping(read(ROOT / 'configs/benchmark/outdoor_three_branch_coherent_v1.json')['field'])
    # Incremental/full native index implementations have proved exact parity;
    # no other model parameter may be changed under the reused-map contract.
    expected = replace(config, object_query_policy=backend.config.object_query_policy,
                       support_engine=backend.config.support_engine)
    if asdict(expected) != asdict(backend.config) or backend.config.object_query_policy != 'legacy':
        raise ValueError('frozen map parameters differ beyond approved readout/index changes')
    backend.config = config
    backend.index = EllipsoidSupportIndex(backend.snapshot, config.support_sigma, config.covariance_regularizer,
        config.minimum_likelihood, engine=config.support_engine, threads=config.support_threads,
        maximum_pairs=config.maximum_support_pairs)
    with np.load(source / 'raw_predictions/gmmap_instance_decode_inputs.npz', allow_pickle=False) as z:
        values = {k: z[k] for k in ('xyz', 'labels', 'confidence', 'core_ids')}
    evaluation = read(source / 'startup_resolved_config.json')['evaluation']
    radii = {int(k): v for k, v in evaluation['hierarchical_ellipsoid']['core_radius_by_label'].items()}
    tick = time.perf_counter()
    decoded = decode_surface(backend, values['xyz'], values['labels'], values['confidence'], values['core_ids'],
                             evaluation.get('online_instance_graph', {}), radii)
    seconds = time.perf_counter() - tick
    values = dict(zip(('xyz', 'labels', 'confidence', 'instance_ids'), decoded))
    with np.load(source / 'raw_predictions/gmmap.npz', allow_pickle=False) as z:
        changes = {k: int(np.count_nonzero(v != z[k])) for k, v in values.items()}
    np.savez_compressed(dest / 'candidate.npz', **values)
    atomic_json(dest / 'resolved_config.json', dict(field=asdict(config), evaluation=evaluation,
                checkpoint_compatibility=compatibility,
                frozen_mapping_manifest=record(source / 'manifest.json')))
    return dict(changed=changes, points=len(decoded[0]), decode_s=seconds, sources=receipts,
                prediction=record(dest / 'candidate.npz'), arrays_sha256=array_fingerprint(values),
                metrics_reuse_allowed=not any(changes.values()),
                frozen_evaluation_parameters=evaluation)


def adapt_field_checkpoint(source, dest):
    """Import an old runtime enum, leaving geometry/evidence and source intact.

    native_incremental described the historical geometry-index implementation,
    not a mapping threshold. The converged exact index is named native. Store
    the explicit conversion outside the original run; never monkeypatch model
    code or silently edit a frozen checkpoint in place.
    """
    source, dest = Path(source), Path(dest)
    state = read(source / 'field_resume.json')
    engine = state['config']['support_engine']
    if engine != 'native_incremental':
        return source, dict(converted=False, source_engine=engine)
    state['config']['support_engine'] = 'native'
    changed_fields = ['config.support_engine']
    if state.get('ledger', {}).get('config', {}).get('support_engine') == 'native_incremental':
        state['ledger']['config']['support_engine'] = 'native'
        changed_fields.append('ledger.config.support_engine')
    dest.mkdir(parents=True, exist_ok=True)
    atomic_json(dest / 'field_resume.json', state)
    for path in source.iterdir():
        if path.name == 'field_resume.json' or not path.is_file(): continue
        link = dest / path.name
        if link.exists():
            if link.resolve() != path.resolve(): raise ValueError('adapter target mismatch')
        else: link.symlink_to(path.resolve())
    return dest, dict(converted=True, source_engine=engine, target_engine='native',
        changed_fields=changed_fields, original=record(source / 'field_resume.json'),
        adapted=record(dest / 'field_resume.json'))


def verified_score(directory):
    manifest = Path(directory) / 'manifest.json'
    data = read(manifest)
    if data['status'] != 'complete':
        raise ValueError('score incomplete: ' + str(directory))
    for key in ('aggregate', 'ap', 'surface', 'ap_availability'):
        if key in data:
            verify(data[key])
    return record(manifest)


def scoring_compatibility(signature):
    """Explicitly reviewed pre-release scorer revisions, not a hash bypass.

    The scorer added native OVO-SLAM eligibility only. The extension added an
    optional primary_only=False switch; this suite uses unchanged all-12 mode.
    Refuse unrecognized versions and verify original bytes from Git plus the
    unchanged numerical entrypoints before permitting historical score reuse.
    """
    revisions = {
        'scorer': ('3d0cfa8', 'scripts/evaluate-outdoor-full-baseline.py',
                   'c47342ec048d3baf1f9a685d1f722ebbeddcb1235175986038502bdbdd7a084e',
                   '7b44e31b1b3553a56df3d0da06f78ac47ccf4f13b681517b37df1215d7619ee2',
                   ('export_surface','add_ap','summarize')),
        'extension': ('8067e71', 'src/gmmapro/evaluation/outdoor_candidate.py',
                      '67ccad68b328f58dffa8d21e6b9bbed897c48063d3b8a44a18251469bf5208be',
                      '57a5c80c2d7bfbe5ce611c219987ffaafda0b4e9b0dbc99c8d28e4696329b3fb',
                      ('score_observation','cached_neighbors'))}
    result={}
    for key,(rev,name,previous,current,functions) in revisions.items():
        now=digest(ROOT/name); recorded=signature[key]['sha256']
        if recorded==now:
            result[key]=dict(exact=True,sha256=now); continue
        if (recorded,now)!=(previous,current):
            raise ValueError('unreviewed scorer revision: '+key)
        old=subprocess.check_output(['git','show',rev+':'+name],cwd=ROOT)
        if hashlib.sha256(old).hexdigest()!=recorded:
            raise ValueError('historical scorer Git bytes mismatch')
        new=(ROOT/name).read_bytes()
        def trees(content):
            return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(content).body if isinstance(n,ast.FunctionDef)}
        before,after=trees(old),trees(new)
        if any(before[k]!=after[k] for k in functions):
            raise ValueError('numerical scorer functions changed')
        if key=='scorer' and old.replace(b"job['method']=='OVI'",b"job['method'] in ('OVI','OVO-SLAM')")!=new:
            raise ValueError('unexpected baseline scorer edit')
        result[key]=dict(exact=False,original_sha256=recorded,current_sha256=now,
            original_git=rev,numerical_functions_unchanged=list(functions),
            review='OVO native eligibility only' if key=='scorer' else 'primary_only=False preserves all 12 conditions; explicit scope metadata added')
    return result


def indoor_score(task, dest, decoded):
    row = task['reference']
    if decoded['metrics_reuse_allowed']:
        for receipt in decoded['sources']:
            verify(receipt)
        return dict(metrics=row['metrics'], scoring='exact complete raw-label parity; frozen object semantics',
                    source=record(row['source']), inputs=row['inputs'])
    post = read(dest / 'resolved_config.json')['original_postprocess']
    domain = 'Replica' if task['dataset'] == 'replica' else 'NYU40'
    command = [sys.executable, str(ROOT / 'scripts/postprocess-ovi-run.py'), '--surface', decoded['candidate'],
               '--instance-semantics', post['instance_semantics'], '--gt-instance', post['gt_instance'],
               '--output-dir', str(dest / 'postprocessed'), '--device', 'cpu', '--task', domain,
               '--distance-threshold-m', str(post['distance_threshold_m']),
               '--semantic-aggregation-policy', post['semantic_aggregation_policy'],
               '--semantic-text-prompt-policy', post['semantic_text_prompt_policy']]
    with (dest / 'postprocess.log').open('w') as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    command = [sys.executable, str(ROOT / 'scripts/evaluate-ovi-scene.py'), '--scene', task['scene'],
               '--seed', str(task['seed']), '--task', domain, '--gt-instance', row['inputs']['gt_instance'],
               '--gt-semantic', row['inputs']['gt_semantic'], '--pred-instance', str(dest / 'postprocessed/instance_map_gt.ply'),
               '--pred-semantic', str(dest / 'postprocessed/semantic_map_gt.ply'),
               '--work-dir', str(dest / 'evaluation'), '--output', str(dest / 'scene_metrics.json')]
    with (dest / 'evaluation.log').open('w') as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    report = module('generate-indoor-ovi-protocol-v25-report')
    fresh = report.supplemented_record(dest / 'scene_metrics.json', 'converged',
                                     'replica' if domain == 'Replica' else 'scannet')
    return dict(metrics=fresh['metrics'], scoring='new postprocessing and scoring',
                source=record(dest / 'scene_metrics.json'), inputs=fresh['inputs'])


def outdoor_score(root, task, dest, decoded):
    from gmmapro.evaluation.outdoor_candidate import evaluate
    reference = Path(task['reference_score'])
    job = read(reference.parent / 'job.json')
    queries = BASE / 'queries' / task['scene']
    if decoded['metrics_reuse_allowed']:
        verified_score(reference)
        signature = read(reference / 'manifest.json')['signature']
        compatibility = scoring_compatibility(signature)
        verify(signature['source']); verify(signature['queries'])
        if Path(signature['source']['path']).resolve() != (Path(task['reference']) / 'raw_predictions/gmmap.npz').resolve():
            raise ValueError('old score is not bound to compared map')
        return dict(scoring='exact raw surface parity', score=verified_score(reference),
                    scoring_compatibility=compatibility)
    # Repeated seeds are NOT invented runs. Each saved seed is decoded first;
    # only byte-identical arrays on the same query protocol may share scoring.
    scoring_job = {k: v for k, v in job.items() if k not in ('method', 'seed')}
    key = hashlib.sha256((decoded['arrays_sha256'] + digest(queries / 'manifest.json') +
                          json.dumps(scoring_job, sort_keys=True) +
                          digest(ROOT / 'scripts/evaluate-outdoor-full-baseline.py') +
                          digest(ROOT / 'src/gmmapro/evaluation/outdoor_candidate.py')).encode()).hexdigest()
    cache = root / 'score-cache'; cache.mkdir(exist_ok=True)
    with (cache / (key + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = cache / (key + '.json')
        if receipt.exists():
            previous = read(receipt); verify(previous['prediction']); verify(previous['score'])
            verified_score(Path(previous['score']['path']).parent)
            return dict(scoring='identical independently decoded seed arrays and query manifest',
                        score=previous['score'], equivalent_to=previous['task'], proof_key=key)
        job['method'] = 'converged-U1c'; job['seed'] = task['seed']
        atomic_json(dest / 'job.json', job)
        prime_identical_cc26(reference, dest / 'candidate.npz', job['dataset'], dest / 'evaluation', queries)
        evaluate(dest / 'job.json', queries, dest / 'candidate.npz', dest / 'evaluation',
                 native_instances=True, neighbor_cache=FIELD / 'shared-neighbors')
        receipt_path = dest / 'evaluation/cc26_reuse.json'
        if receipt_path.exists() and read(receipt_path).get('reused'):
            audit = module('audit-outdoor-field-final-report')
            for name in ('aggregate.json', 'ap_aggregate.json'):
                old, new = read(reference / name), read(dest / 'evaluation' / name)
                for condition in old:
                    if condition.startswith('cc26-') and not audit.recursively_equivalent(old[condition], new[condition]):
                        raise ValueError('reused cc26 reaggregation differs: ' + condition)
        score = verified_score(dest / 'evaluation')
        atomic_json(receipt, dict(task=task['id'], prediction=decoded['prediction'], score=score))
        return dict(scoring='new full trajectory all 12 conditions', score=score)


def same_cc26_surface(first, second):
    return all(np.array_equal(first[k], second[k], equal_nan=True)
               for k in ('xyz', 'labels', 'confidence', 'cc26_ids'))


def prime_identical_cc26(reference, candidate, dataset, output, queries):
    """Reuse only an exactly unchanged complete CC26 prediction condition.

    Source paths/hashes remain in each immutable frame record. Frozen scorer
    reaggregates every frame; native-ID conditions are always scored anew.
    """
    from gmmapro.evaluation.outdoor_candidate import frozen_scorer
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'frame_metrics').exists(): return
    verified_score(reference)
    manifest = read(reference / 'manifest.json')
    signature = manifest['signature']
    if signature['queries']['sha256'] != digest(queries / 'manifest.json'):
        raise ValueError('cc26 reuse query mismatch')
    compatibility = scoring_compatibility(signature)
    common = output / 'surface_common_grid.npz'
    frozen_scorer().export_surface(candidate, dataset, common)
    with np.load(reference / 'surface_common_grid.npz', allow_pickle=False) as old, np.load(common, allow_pickle=False) as new:
        same = same_cc26_surface(old, new)
    receipt = dict(reused=same, reference=verified_score(reference), exported=record(common),
                   compared_fields=['xyz','labels','confidence','cc26_ids'],
                   scoring_compatibility=compatibility,
                   query=record(queries / 'manifest.json'))
    if same:
        target = output / 'frame_metrics'; target.mkdir()
        for name in sorted((reference / 'frame_metrics').glob('cc26-*')):
            (target / name.name).symlink_to(name.resolve(), target_is_directory=True)
    atomic_json(output / 'cc26_reuse.json', receipt)


def worker(root, task, phase):
    dest = root / 'tasks' / task['id']; dest.mkdir(parents=True, exist_ok=True)
    status = dest / (phase + '.json')
    if status.exists() and read(status).get('status') == 'complete':
        old = read(status)
        if phase == 'decode':
            verify(old['result']['prediction'])
            for receipt in old['result']['sources']:
                verify(receipt)
        elif task['domain'] == 'outdoor':
            verify(old['result']['score'])
        else:
            verify(old['result']['source'])
        return
    tick = time.time()
    atomic_json(status, dict(status='running', pid=os.getpid(), started=tick))
    try:
        if phase == 'decode':
            result = indoor_decode(task, dest) if task['domain'] == 'indoor' else outdoor_decode(task, dest)
        else:
            decoded = read(dest / 'decode.json')
            if decoded['status'] != 'complete':
                raise ValueError('decode prerequisite incomplete')
            verify(decoded['result']['prediction'])
            result = indoor_score(task, dest, decoded['result']) if task['domain'] == 'indoor' else outdoor_score(root, task, dest, decoded['result'])
        atomic_json(status, dict(status='complete', started=tick, elapsed_s=time.time()-tick, result=result))
    except BaseException as error:
        failure = dict(status='failed', started=tick, elapsed_s=time.time()-tick,
                       error=str(error), traceback=traceback.format_exc())
        atomic_json(status, failure)
        atomic_json(dest / (phase + '-failure-' + str(time.time_ns()) + '.json'), failure)
        raise


def batch(root, phase, workers, selected):
    plan = read(root / 'plan.json'); current = validate_release()
    for key in ('lock', 'native'):
        if current[key] != plan['release'][key]:
            raise ValueError('release drift: ' + key)
    tasks = [t for t in plan['tasks'] if not selected or t['id'] in selected]
    if phase == 'score':
        tasks.sort(key=lambda t: (t['seed'], t['id']))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', PYTHONPATH=str(ROOT / 'src') + ':' + str(NATIVE))
    def run(t):
        directory = root / 'tasks' / t['id']; directory.mkdir(parents=True, exist_ok=True)
        with (directory / (phase + '.log')).open('a') as log:
            code = subprocess.call([sys.executable, str(Path(__file__).resolve()), 'worker',
                '--root', str(root), '--phase', phase, '--task', t['id']], cwd=ROOT, env=env,
                stdout=log, stderr=subprocess.STDOUT)
        return t['id'], code
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, t) for t in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            name, code = future.result()
            if code: failures.append(name)
            atomic_json(root / (phase + '-progress.json'), dict(completed=index, expected=len(tasks),
                        failures=failures, last_task=name, updated=time.time()))
            print(phase, index, '/', len(tasks), name, 'FAILED' if code else 'complete', flush=True)
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'decode', 'score', 'all', 'worker'))
    parser.add_argument('--root', type=Path, default=Path('/runs/converged-full-evaluation-20261009'))
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--task', action='append')
    parser.add_argument('--phase', choices=('decode', 'score'))
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 6:
        parser.error('CPU workers must be between 1 and 6')
    if args.action == 'prepare': prepare(args.root); return 0
    if args.action == 'worker':
        task = next(t for t in read(args.root / 'plan.json')['tasks'] if t['id'] == args.task[0])
        worker(args.root, task, args.phase); return 0
    if args.action == 'all':
        prepare(args.root)
        # Preserve failures, but still complete independent tasks in both phases.
        first = batch(args.root, 'decode', args.workers, args.task)
        second = batch(args.root, 'score', args.workers, args.task)
        return int(bool(first or second))
    return batch(args.root, args.action, args.workers, args.task)


if __name__ == '__main__':
    raise SystemExit(main())
