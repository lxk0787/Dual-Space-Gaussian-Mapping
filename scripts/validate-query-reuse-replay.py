#!/usr/bin/env python3
"""Compare causal cached updates against the exact accepted Python backend.

This replays current-frame snapshots, not the final map; no frontend or GT is
loaded. A short replay is an engineering test, not a new accuracy experiment.
"""
import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import subprocess
import sys
import types

import numpy as np

from gmmapro.outdoor.field_backend import FieldBackend, graph_state
from gmmapro.outdoor.field_evidence import FieldConfig
from gmmapro.outdoor.field_replay import ReplayReader, atomic_json, digest
from gmmapro.outdoor.ellipsoid_instances import OnlineEllipsoidInstanceGraphConfig

ROOT = Path(__file__).resolve().parents[1]


def frozen_backend():
    spec = importlib.util.spec_from_file_location('query_benchmark', ROOT/'scripts/benchmark-gaussian-query-reuse.py')
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    helper.reference_module()
    name = 'gmmapro.outdoor._frozen_field_backend'
    module = types.ModuleType(name); module.__package__ = 'gmmapro.outdoor'
    sys.modules[name] = module
    code = subprocess.check_output(['git', 'show', 'aea1d01:src/gmmapro/outdoor/field_backend.py'], cwd=ROOT, text=True)
    code = code.replace('from gmmapro.core.gaussian_object_query import from_occupied_graph',
                        'from gmmapro.core._frozen_gaussian_query import from_occupied_graph')
    exec(compile(code, 'aea1d01:field_backend.py', 'exec'), module.__dict__)
    return module.FieldBackend


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--frames', type=int, default=20)
    p.add_argument('--reference-root', type=Path, default=Path('/runs/outdoor-field-v1-full-20260929'))
    args = p.parse_args()
    if args.frames < 1:
        raise ValueError('positive replay length required')
    args.output.mkdir(parents=True, exist_ok=False)
    old_class = frozen_backend()
    config = FieldConfig.from_mapping(json.loads((ROOT/'configs/benchmark/outdoor_three_branch_v1.json').read_text())['field'])
    status = dict(schema='query_reuse_causal_parity_v1', status='running', reference_commit='aea1d01',
                  resolved_field=asdict(config), gt_used=False, frontend_rerun=False,
                  scenes={}, failures=[])
    import gmmap_cpp
    status['native_sha256'] = digest(Path(gmmap_cpp.__file__))
    status['sources'] = {path: digest(ROOT/path) for path in (
        'scripts/validate-query-reuse-replay.py', 'src/gmmapro/core/support_algebra.py',
        'src/gmmapro/outdoor/ellipsoid_instances.py', 'src/gmmapro/outdoor/field_backend.py')}
    for scene in ('kitti360-0000', 'semantickitti-0008'):
        try:
            capture = Path(json.loads((args.reference_root/'tasks'/('capture-'+scene+'.json')).read_text())['output'])
            reader = ReplayReader(capture/'replay')
            graph = OnlineEllipsoidInstanceGraphConfig(**reader.manifest['provenance']['graph_config'])
            feature = reader.manifest['provenance']['feature_provenance']
            old, new = [cls(config, graph, feature) for cls in (old_class, FieldBackend)]
            signatures = []
            for obs, snapshot, lineage in itertools.islice(reader, args.frames):
                left, _ = old.update(obs, snapshot, lineage)
                right, _ = new.update(obs, snapshot, lineage)
                np.testing.assert_array_equal(left, right)
                assert graph_state(old.graph) == graph_state(new.graph)
                # Both online readout and post-update confidences/overrides.
                for a, b in zip(old.decode(obs.points), new.decode(obs.points)):
                    np.testing.assert_array_equal(a, b)
                signatures.append(dict(frame_id=obs.frame_id, points=len(obs.points),
                    labels_sha256=hashlib.sha256(right.tobytes()).hexdigest(),
                    geometry_sha256=snapshot.digest(), lineage_events=len(lineage)))
            if len(signatures) != args.frames:
                raise ValueError('incomplete requested replay')
            status['scenes'][scene] = dict(frames=len(signatures), exact=True, signatures=signatures,
                manifest_sha256=digest(capture/'replay/manifest.json'))
            print(scene, len(signatures), 'exact', flush=True)
        except Exception as error:
            status['failures'].append(dict(scene=scene, error=repr(error)))
        atomic_json(args.output/'replay.json', status)
    status['status'] = 'failed' if status['failures'] else 'complete'
    atomic_json(args.output/'replay.json', status)
    if status['failures']:
        raise SystemExit(str(status['failures']))


if __name__ == '__main__':
    main()
