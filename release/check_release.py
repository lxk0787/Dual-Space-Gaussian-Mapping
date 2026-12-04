#!/usr/bin/env python3
"""Verify source snapshot and frozen mapping hashes without any model execution."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify(files):
    for name, expected in files.items():
        path = (ROOT / name).resolve()
        if ROOT not in path.parents or not path.is_file() or digest(path) != expected:
            raise ValueError('Source/config hash mismatch: ' + name)
    return len(files)


def main():
    lock = json.loads((ROOT / 'configs/system/three_branch_converged_v1.lock.json').read_text())
    snapshot = json.loads((ROOT / 'release/source_manifest.json').read_text())
    print(json.dumps(dict(frozen_mapping_files=verify(lock['files']),
                          release_source_files=verify(snapshot['files']),
                          status='verified'), indent=2))


if __name__ == '__main__':
    main()
