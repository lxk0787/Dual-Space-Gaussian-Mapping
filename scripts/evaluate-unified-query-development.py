#!/usr/bin/env python3
"""Full-trajectory primary-condition gate, unchanged locked metric functions."""
import argparse
import json
from pathlib import Path
from gmmapro.evaluation.outdoor_candidate import evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--candidate', type=Path, required=True)
    args = p.parse_args()
    root = args.candidate
    manifest = json.loads((root/'manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError('candidate export incomplete')
    scene = manifest['scene']
    queries = Path('/runs/outdoor-baselines-full-v4-20260922/queries')/scene
    result = evaluate(root/'job.json', queries, root/'candidate.npz', root/'evaluation',
        native_instances=True, primary_only=True,
        neighbor_cache='/runs/outdoor-field-v1-full-20260929/shared-neighbors')
    print(json.dumps(dict(scene=scene, status=result['status'])), flush=True)


if __name__ == '__main__':
    main()
