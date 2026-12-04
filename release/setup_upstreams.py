#!/usr/bin/env python3
"""Reconstruct the tree-equivalent mapping/planning upstream source revisions.

Only source repositories are cloned. No datasets, models, or executables are
downloaded by this script. Release commit metadata uses a public noreply
identity instead of historical private author email. The resulting commit IDs
are different, but every source tree and patch diff payload is unchanged. Each
patch is applied to its pinned parent and the resulting tree is verified before
the corresponding content-addressed release commit object is restored.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REPLAY = json.loads((ROOT / 'release/upstream_replay.json').read_text())


def git(path, *args, input=None):
    return subprocess.check_output(['git', '-C', str(path), *args],
                                   input=input, stderr=None).decode().strip()


def clean_checkout(entry, target, destination, local_source=None):
    if destination.exists():
        raise FileExistsError(f'Refusing to modify existing checkout: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    origin = str(local_source) if local_source else entry['upstream']
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE='1')
    # Fetch precisely the public base. A shallow base is sufficient for script
    # purposes and avoids unrelated upstream history or LFS artifacts.
    destination.mkdir()
    subprocess.run(['git', 'init', '-q', str(destination)], check=True, env=env)
    git(destination, 'remote', 'add', 'origin', origin)
    subprocess.run(['git', '-C', str(destination), 'fetch', '--depth', '1',
                    'origin', entry['base']], check=True, env=env)
    git(destination, 'switch', '--detach', entry['base'])
    previous = entry['base']
    for record in entry['commits']:
        raw = record['raw_commit'].encode('utf-8')
        headers = record['raw_commit'].split('\n\n', 1)[0].splitlines()
        tree = next(h.split(' ', 1)[1] for h in headers if h.startswith('tree '))
        parents = [h.split(' ', 1)[1] for h in headers if h.startswith('parent ')]
        if parents != [previous]:
            raise RuntimeError('Unexpected patch ancestry')
        git(destination, 'apply', '--index', str(ROOT / record['patch']))
        if git(destination, 'write-tree') != tree:
            raise RuntimeError('Patch tree mismatch: ' + record['patch'])
        sha = git(destination, 'hash-object', '-t', 'commit', '-w', '--stdin', input=raw)
        if sha != record['sha']:
            raise RuntimeError('Commit identity mismatch: ' + record['patch'])
        git(destination, 'switch', '--detach', sha)
        previous = sha
        if sha == target:
            break
    if previous != target or git(destination, 'status', '--porcelain', '--untracked-files=no'):
        raise RuntimeError('Reconstructed checkout is not the pinned clean release target')
    print(f'{destination}: {target}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('mapping', 'planning', 'perception', 'all'), default='all')
    parser.add_argument('--destination', type=Path, default=ROOT / 'third_party')
    parser.add_argument('--local-source-root', type=Path, help='Optional verified local upstream clones for offline replay')
    args = parser.parse_args()
    for entry in REPLAY['repositories']:
        for profile, target in entry['targets'].items():
            if args.profile != profile and not (args.profile == 'all' and profile in ('mapping', 'planning')):
                continue
            name = entry['name'] + ('-navigation' if profile == 'planning' else '')
            local = args.local_source_root / entry['name'] if args.local_source_root else None
            clean_checkout(entry, target, args.destination / name, local)


if __name__ == '__main__':
    main()
