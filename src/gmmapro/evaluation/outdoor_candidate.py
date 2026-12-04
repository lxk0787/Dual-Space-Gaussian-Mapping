"""Explicit native-ID extension of the frozen v4 scorer (no baseline mutation)."""
import importlib.util
from functools import lru_cache
import json
import hashlib
import fcntl
from pathlib import Path

import numpy as np

from .outdoor_full import (digest, write_json, taxonomy, confidence_table,
                          panoptic_counts)
from .outdoor_static import FiveNeighborProjector, score_packet
from .outdoor_common import COMMON_TAXONOMY, common_semantic_ids
from ..outdoor.findanything_gt_input import record

ROOT = Path(__file__).resolve().parents[3]


@lru_cache(maxsize=1)
def frozen_scorer():
    path = ROOT / 'scripts/evaluate-outdoor-full-baseline.py'
    spec = importlib.util.spec_from_file_location('frozen_outdoor_v4', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.validate_scoring_lock()
    return module


def score_observation(packet, ps, pi, tax, things, confidence):
    """Same math and range endpoints as v4; only method capability is new."""
    support = packet['observed_mask'] & packet['static_mask'] & np.isin(packet['gt_semantic'], list(tax))
    pq = {}
    for scope, lo, hi in [('all', 0, 80), ('0-10m', 0, 10), ('10-20m', 10, 20),
                          ('20-40m', 20, 40), ('40-80m', 40, 80)]:
        select = support & (packet['ranges_m'] >= lo) & (
            packet['ranges_m'] <= hi if hi == 80 else packet['ranges_m'] < hi)
        pq[scope] = panoptic_counts(packet['gt_semantic'][select], packet['gt_instance'][select],
                                    ps[select], pi[select], tax, things)
    return dict(quality=score_packet(packet, ps, pi, tax, things, True),
                ap=frozen_scorer().add_ap(packet, ps, pi, tax, things, confidence), panoptic=pq)


def evaluate(job_path, queries_path, surface_path, output, *, native_instances, neighbor_cache=None,
             primary_only=False):
    """Native capability must be explicit; display method is never spoofed as OVI."""
    scorer = frozen_scorer()
    if primary_only and not native_instances:
        raise ValueError('primary-only development gate requires native instance IDs')
    job_path, queries_path, surface_path, output = map(Path, (job_path, queries_path, surface_path, output))
    job = json.loads(job_path.read_text())
    qm = json.loads((queries_path / 'manifest.json').read_text())
    if qm['status'] != 'complete' or qm['input_hash'] != job['input_hash']:
        raise ValueError('incompatible frozen GT cache')
    if qm['frames'] != job['query_frames'] or len(qm['packets']) != len(qm['frames']):
        raise ValueError('incomplete or reordered query frames')
    with np.load(surface_path, allow_pickle=False) as z:
        if native_instances and 'instance_ids' not in z:
            raise ValueError('native instance capability requires actual instance_ids')
    source = record(surface_path)
    signature = dict(job_sha256=digest(job_path), source=source, native_instances=bool(native_instances),
                     scorer=record(ROOT / 'scripts/evaluate-outdoor-full-baseline.py'),
                     extension=record(__file__), queries=record(queries_path / 'manifest.json'))
    signature['scope'] = 'native-native-0.5m' if primary_only else 'all-12-conditions'
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old['signature'] != signature:
            raise ValueError('changed candidate evaluation inputs or code')
    manifest = dict(status='running', method=job['method'], signature=signature, failures=[])
    write_json(manifest_path, manifest)
    try:
        common = output / 'surface_common_grid.npz'
        scorer.export_surface(surface_path, job['dataset'], common)
        with np.load(common, allow_pickle=False) as z:
            surface = {k: z[k] for k in z.files}
        invalid = ~np.isfinite(surface['confidence'])
        write_json(output / 'confidence_audit.json', dict(points=len(invalid), nonfinite_points=int(invalid.sum()),
            policy='same v4: preserve regions; nonfinite evaluated component confidence makes AP unavailable'))
        tax, things, fn = taxonomy(job['dataset'])
        radii = [.5] if primary_only else [.5, 1., 2.]
        vocabularies = [('native', tax, things, fn)]
        if not primary_only:
            vocabularies.append(('common13', COMMON_TAXONOMY, [9, 10, 11, 12, 13],
                                lambda x: common_semantic_ids(x, job['dataset'])))
        for variant in (['native'] if primary_only else ['cc26'] + (['native'] if native_instances else [])):
            ids = surface['cc26_ids'] if variant == 'cc26' else surface['instance_ids']
            conf = confidence_table(ids, surface['confidence'])
            engine = FiveNeighborProjector(surface['xyz'], surface['labels'], ids)
            geometry_key=hashlib.sha256(engine.xyz.tobytes()).hexdigest()
            for frame, rec in zip(qm['frames'], qm['packets']):
                if digest(rec['path']) != rec['sha256']:
                    raise ValueError('mutated GT packet')
                expected = [output / 'frame_metrics' / f'{variant}-{v}-{r}m' / f'{frame:06d}.json'
                            for r in radii for v, _, _, _ in vocabularies]
                if scorer.complete_frame(expected):
                    continue
                with np.load(rec['path'], allow_pickle=False) as z:
                    packet = {k: z[k] for k in z.files}
                neighbors = cached_neighbors(engine,packet['query_xyz'],neighbor_cache,geometry_key,rec['sha256'])
                for radius in radii:
                    ps, pi = engine.decode(neighbors, radius)
                    pred = output / 'predictions' / variant / f'{frame:06d}-{radius}m.npz'
                    pred.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(pred, semantic=ps, instance=pi)
                    for vocab, t, th, f in vocabularies:
                        current = dict(packet, gt_semantic=f(packet['gt_semantic_raw']))
                        row = score_observation(current, f(ps), pi, t, th, conf)
                        row['prediction'] = record(pred)
                        write_json(output / 'frame_metrics' / f'{variant}-{vocab}-{radius}m' / f'{frame:06d}.json', row)
                write_json(output / 'progress.json', dict(variant=variant, frame=frame, total=len(qm['frames'])))
        scorer.summarize(output, qm['frames'])
        manifest.update(status='complete', evaluated_frames=len(qm['frames']),
                        aggregate=record(output / 'aggregate.json'), ap=record(output / 'ap_aggregate.json'),
                        surface=record(common), ap_availability=record(output / 'ap_availability.json'))
    except BaseException as error:
        manifest.update(status='failed', failures=[dict(type=type(error).__name__, message=str(error))])
        raise
    finally:
        write_json(manifest_path, manifest)
    return manifest


def cached_neighbors(engine,query,root,geometry_key,packet_key):
    """Geometry-only common-grid query cache; unchanged frozen neighbor math.

    Canonical engine.xyz order is hashed. Unique publication-grid coordinates
    make semantic/instance changes irrelevant to kth-distance tie ordering.
    Full packet hash keeps different query observations strictly separated.
    """
    if root is None:return engine.neighbors(query)
    folder=Path(root)/geometry_key;folder.mkdir(parents=True,exist_ok=True)
    path=folder/(packet_key+'.npz');meta=path.with_suffix('.json')
    with path.with_suffix('.lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        if meta.exists():
            row=json.loads(meta.read_text())
            if digest(path)!=row['sha256']:raise ValueError('mutated nearest-neighbor cache')
            with np.load(path,allow_pickle=False) as z:return z['distances'],z['indices']
        value=engine.neighbors(query);tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,distances=value[0],indices=value[1]);tmp.replace(path)
        write_json(meta,dict(sha256=digest(path),geometry_key=geometry_key,packet_key=packet_key,rows=len(query),scope='frozen FiveNeighborProjector only'))
        return value
