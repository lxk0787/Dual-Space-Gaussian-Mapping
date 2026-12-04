#!/usr/bin/env python3
"""Package validated release evidence without inventing a new accuracy run."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET
from gmmapro.outdoor.field_replay import atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]


def read(path): return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--runs', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path); args = parser.parse_args()
    parity = read(args.runs/'parity/validation.json')
    scenes = {'office0', 'room0', 'kitti360-0000', 'semantickitti-0008'}
    if parity['status'] != 'complete' or set(parity['scenes']) != scenes or parity['failures']:
        raise ValueError('incomplete four-scene validation')
    for row in parity['scenes'].values():
        if row['changed'] != 0: raise ValueError('prediction regression')
    for path, sha in parity['sources'].items():
        if digest(ROOT/path) != sha: raise ValueError('unvalidated implementation '+path)
    spec = importlib.util.spec_from_file_location('release_launcher', ROOT/'scripts/run-three-branch.py')
    launcher = importlib.util.module_from_spec(spec); spec.loader.exec_module(launcher)
    commands = {p:launcher.resolve(p, [], 'converged') for p in ('indoor', 'outdoor')}
    for name, key in (('GMMap', 'gmmap_commit'), ('OVI-MAP', 'ovi_commit')):
        actual = subprocess.check_output(['git', '-C', str(ROOT/'third_party'/name), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != commands['indoor']['architecture']['upstream'][key]: raise ValueError('upstream commit drift')
    tests = {}
    for name in ('tests', 'ctest'):
        path = args.runs/(name+'.xml'); tree = ET.parse(path).getroot()
        suites = [tree] if tree.tag == 'testsuite' else list(tree.iter('testsuite'))
        counts = {key:sum(int(s.get(key, 0)) for s in suites) for key in ('tests', 'errors', 'failures', 'skipped')}
        if counts['errors'] or counts['failures']: raise ValueError('failed tests')
        tests[name] = dict(counts=counts, path=str(path), sha256=digest(path))
    args.output.mkdir(parents=True, exist_ok=True)
    historical = ROOT/'reports/latest/unified_indoor_outdoor_u1_20261008'
    previous = read(historical/'scene_wise.json')
    selected = previous['indoor'] + [r for r in previous['outdoor'] if r['method'] == 'U1c']
    selected = [dict(scene=r['scene'], dataset=r['dataset'], seed=r['seed'], metrics=r['metrics'],
                     protocol=r['protocol'], source=str(historical/'scene_wise.json'), score_reused=True,
                     exact_output_parity=True) for r in selected]
    local = ROOT/'reports/latest/hierarchical_observed_support_v4_20261009'
    atomic_json(args.output/'online_scene_metrics.json', selected)
    atomic_json(args.output/'optional_development_metrics.json', read(local/'scene_wise.json'))
    atomic_json(args.output/'parity.json', parity)
    atomic_json(args.output/'resolved_entrypoints.json', commands)
    atomic_json(args.output/'manifest.json', dict(status='complete', integration_parent_commit='1969265',
        branch='release/unified-indoor-outdoor-20261009', tests=tests, no_new_accuracy_run=True,
        no_algorithm_or_threshold_change=True, no_gpu_jobs=True,
        release_lock_sha256=digest(ROOT/'configs/system/three_branch_converged_v1.lock.json'),
        reused_metric_sources={str(p):digest(p) for p in (historical/'scene_wise.json', local/'scene_wise.json')},
        scope='four development scenes full frozen readout parity; not full dataset or three seeds'))
    copies = {}
    for folder, filename in [(historical, 'instance_and_ellipsoid_views.png'),
                             (local, 'office0_ellipsoid_rows.png'), (local, 'kitti360-0000_ellipsoid_rows.png'),
                             (local, 'operation_times.png'), (local, 'phase_peak_memory.png')]:
        shutil.copy2(folder/filename, args.output/filename)
        copies[filename] = dict(source=str(folder/filename), sha256=digest(folder/filename), reused=True)
    atomic_json(args.output/'visualization_sources.json', copies)
    print(json.dumps(dict(status='complete', points=sum(r['points'] for r in parity['scenes'].values()), tests=tests)))


if __name__ == '__main__': main()
