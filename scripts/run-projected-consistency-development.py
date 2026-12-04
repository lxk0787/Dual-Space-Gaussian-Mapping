#!/usr/bin/env python3
"""Full causal replay and unchanged frozen scoring, one development scene.

No frontend, geometry integration, checkpoint download, or threshold search.
Each subprocess uses a bounded CPU budget; failed steps remain in the manifest.
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from gmmapro.outdoor.field_evidence import FieldConfig
from gmmapro.outdoor.field_replay import atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]
CAPTURE = Path('/runs/outdoor-field-v1-full-20260929')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene', choices=['kitti360-0000', 'semantickitti-0008'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--config', type=Path, default=ROOT/'configs/benchmark/outdoor_projected_consistency_dev_v1.json')
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    field = FieldConfig.from_mapping(cfg['field'])
    if field.stage != 'R' or not field.observation_consistency:
        raise ValueError('explicit R projected-consistency candidate required')
    reference = Path(json.loads((CAPTURE/'tasks'/f'capture-{args.scene}.json').read_text())['output'])
    reference_score = Path(json.loads((CAPTURE/'tasks'/f'score-R-{args.scene}.json').read_text())['output'])
    queries = Path('/runs/outdoor-baselines-full-v4-20260922/queries')/args.scene
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [ROOT/'src/gmmapro/outdoor/observation_consistency.py',
        ROOT/'src/gmmapro/core/gaussian_projection.py', ROOT/'src/gmmapro/outdoor/field_backend.py',
        ROOT/'src/gmmapro/outdoor/field_evidence.py', ROOT/'scripts/run-outdoor-field-candidate.py',
        Path(__file__).resolve()]
    manifest = dict(schema='projected_consistency_full_v1', status='running', scene=args.scene,
        seed=0, phase='replay', start=time.time(), failures=[], field=asdict(field),
        config_sha256=digest(args.config), sources={str(f.relative_to(ROOT)):digest(f) for f in sources},
        reference=str(reference), replay_sha256=digest(reference/'replay/manifest.json'),
        query_sha256=digest(queries/'manifest.json'), cpu_threads=4, gpu_devices=[],
        protocol='native-native-0.5m', timings_scope='cached causal update and decode, not end-to-end',
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    atomic_json(args.output/'manifest.json', manifest)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4',
               CUDA_VISIBLE_DEVICES='', PYTHONPATH=str(ROOT/'src'))
    try:
        command = [sys.executable, str(ROOT/'scripts/run-outdoor-field-candidate.py'), '--mode','replay',
            '--dataset',args.scene.rsplit('-',1)[0],
            '--stage','R','--config',str(args.config),'--replay',str(reference/'replay'),
            '--reference',str(reference),'--output',str(args.output/'candidate')]
        manifest['command'] = command
        atomic_json(args.output/'manifest.json', manifest)
        with (args.output/'replay.log').open('w') as log:
            subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        # Refuse reporting a run whose source changed while it was executing.
        for name, expected in manifest['sources'].items():
            if digest(ROOT/name) != expected: raise ValueError('source changed during replay: '+name)
        manifest.update(phase='evaluate', replay_finished=time.time())
        atomic_json(args.output/'manifest.json', manifest)
        shutil.copy2(reference_score/'job.json', args.output/'job.json')
        from gmmapro.evaluation.outdoor_candidate import evaluate
        evaluate(args.output/'job.json', queries, args.output/'candidate/raw_predictions/gmmap.npz',
            args.output/'evaluation', native_instances=True, primary_only=True,
            neighbor_cache=CAPTURE/'shared-neighbors')
        manifest.update(status='complete', phase='complete', finished=time.time())
    except BaseException as error:
        manifest.update(status='failed', failures=[dict(type=type(error).__name__, message=str(error),
                        traceback=traceback.format_exc())], finished=time.time())
        raise
    finally:
        atomic_json(args.output/'manifest.json', manifest)


if __name__ == '__main__':
    main()
