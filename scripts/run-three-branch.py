#!/usr/bin/env python3
"""One explicit architecture entrypoint; frozen domain adapters, no scene routing.

Prints the resolved architecture and command by default. Use --execute to run.
Arguments after -- are forwarded to the existing, audited domain runner.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def resolve(profile, arguments, runtime='original'):
    paths = {'original': 'three_branch_v1.json', 'query_reuse': 'three_branch_query_reuse_v1.json',
             'coherent': 'three_branch_coherent_v1.json', 'converged': 'three_branch_converged_v1.json'}
    if runtime not in paths:
        raise ValueError('unknown three-branch runtime')
    path = ROOT / 'configs/system' / paths[runtime]
    architecture = json.loads(path.read_text())
    release_lock = None
    if runtime == 'converged':
        lock_path = ROOT / architecture['lock']
        lock = json.loads(lock_path.read_text())
        for name, expected in lock['files'].items():
            source = (ROOT / name).resolve()
            if ROOT not in source.parents or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
                raise ValueError('converged release source/config lock mismatch: ' + name)
        release_lock = dict(path=str(lock_path), sha256=hashlib.sha256(lock_path.read_bytes()).hexdigest(),
                            validated_files=len(lock['files']))
    adapter = architecture['profiles'][profile]
    flags = [a.split('=', 1)[0] for a in arguments if a.startswith('--')]
    allowed = ({'--runs-root', '--scenes', '--seeds', '--start', '--end', '--step', '--gpu',
                '--gmmap-cuda', '--dataset', '--postprocess-device', '--num-threads',
                '--stop-after', '--dry-run', '--allow-shared-gpu', '--minimum-free-gpu-mib'}
               if profile == 'indoor' else
               {'--mode', '--dataset', '--output', '--replay', '--reference', '--proposals',
                '--gpu', '--sensor-job', '--smoke-frames', '--capture-regions'})
    if any(f not in allowed for f in flags):
        raise ValueError('frozen three-branch profile cannot override algorithm/config parameters')
    command = [sys.executable, str(ROOT / adapter['runner'])]
    if profile == 'indoor':
        command += ['--methods', adapter['method'], '--gmmap-config-preset', adapter['preset']]
        if '--gmmap-cuda' in flags:
            command += ['--gmmap-native-build-dir', adapter['cuda_native_build']]
    else:
        command += ['--config', str(ROOT / adapter['config']), '--stage', adapter['required_stage_argument']]
    command += list(arguments)
    return dict(profile=profile, architecture=architecture, release_lock=release_lock,
                architecture_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                command=command, shell_command=shlex.join(command))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', required=True, choices=('indoor', 'outdoor'))
    parser.add_argument('--runtime', choices=('original', 'query_reuse', 'coherent', 'converged'), default='original',
                        help='native binary/config provenance; algorithm thresholds unchanged')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('runner_arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    forwarded = args.runner_arguments
    if forwarded[:1] == ['--']:
        forwarded = forwarded[1:]
    try:
        receipt = resolve(args.profile, forwarded, args.runtime)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(receipt, indent=2), flush=True)
    if args.execute:
        if args.runtime == 'converged':
            pins = receipt['architecture']['upstream']
            for name, key in (('GMMap', 'gmmap_commit'), ('OVI-MAP', 'ovi_commit')):
                upstream = ROOT / 'third_party' / name
                head = subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip()
                dirty = subprocess.check_output(['git', '-C', str(upstream), 'status', '--porcelain', '--untracked-files=no'], text=True)
                if head != pins[key] or dirty.strip():
                    parser.error('converged release requires pinned clean tracked upstream: ' + name)
        # CPU replay needs no GPU. Online jobs must explicitly select a device.
        replay = args.profile == 'outdoor' and ('--mode=replay' in forwarded or
            any(a == '--mode' and forwarded[i+1:i+2] == ['replay'] for i, a in enumerate(forwarded)))
        if not replay:
            if not any(a == '--gpu' or a.startswith('--gpu=') for a in forwarded):
                parser.error('online execution requires explicit --gpu; inspect load before launching')
            subprocess.run(['nvidia-smi'], check=True)
        raise SystemExit(subprocess.call(receipt['command'], cwd=ROOT))


if __name__ == '__main__':
    main()
