#!/usr/bin/env python3
"""Project an existing full native-ID surface to the frozen 44 official windows."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from gmmapro.evaluation.kitti360 import discover_windows, read_window_points, write_ground_truth_list, write_instance_predictions, write_semantic_predictions
from gmmapro.outdoor.findanything_gt_input import record

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, '/data/external/kitti360Scripts')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--surface', type=Path, required=True)
    p.add_argument('--source-manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    source = json.loads(a.source_manifest.read_text())
    ref = json.loads(Path('/runs/kitti360-v22-public9/seq0000/seed-0/manifest.json').read_text())
    if source['selected_frames'] != ref['selected_frames'] or source['status'] != 'complete':
        raise ValueError('full source required')
    with np.load(a.surface) as z:
        xyz = z['xyz']; labels = z['labels']; ids = z['instance_ids']
    root = Path('/data/datasets/kitti360')
    windows = [w for w in discover_windows(root, 0, 'train') if w.kind == 'static' and len(read_window_points(w.path)['xyz']) > 0]
    if len(windows) != 44:
        raise ValueError('44 static windows required')
    a.output.mkdir(parents=True)
    result = dict(status='running', failures=[], frames=955, selected_frames=source['selected_frames'],
        input_surface=record(a.surface), source=record(a.source_manifest),
        script=record(__file__), eval_k=5, eval_max_distance_m=2., windows=44)
    try:
        for task in ('semantic', 'instance'):
            out = a.output/'official_predictions'/task
            if task == 'semantic':
                projection = write_semantic_predictions(windows, xyz, labels, out, k=5, max_distance_m=2.)
            else:
                projection = write_instance_predictions(windows, xyz, ids, labels, out, k=5, max_distance_m=2.)
            gt = write_ground_truth_list(windows, out/'ground_truth_windows.txt')
            command = [sys.executable, str(ROOT/'scripts'/f'run-kitti360-official-{task}-eval.py'),
                '--dataset-root',str(root),'--predictions-root',str(out),'--ground-truth-list',str(gt),
                '--export-dir',str(out/'eval'),'--quiet']
            done = subprocess.run(command, text=True, capture_output=True)
            (a.output/f'{task}_command.json').write_text(json.dumps(dict(command=command, returncode=done.returncode, stdout=done.stdout, stderr=done.stderr), indent=2))
            if done.returncode:
                raise RuntimeError(f'{task} official evaluation failed')
            result[task+'_projection'] = projection
            result[task+'_eval'] = json.loads(done.stdout)
        result['status'] = 'complete'
    except Exception as exc:
        result.update(status='failed', failures=[dict(type=type(exc).__name__, message=str(exc))])
        raise
    finally:
        (a.output/'scene_metrics.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(status=result['status'], windows=44)))


if __name__ == '__main__':
    main()
