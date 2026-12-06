#!/usr/bin/env python3
"""Replay archived Free-SOCP domains, changing only the objective.

The November matched campaign preserved every seed path, float32 corridor
plane and assigned native component ID. This experiment reuses these exact
domains, reconstructs the occupied-face objective metadata, then invokes the
unchanged SparseFreeSplineEquations solver on CPU. No map planner or GT mesh
is needed for the solve stage. The independent evaluation stage uses the same
continuous solid verifier and sampled surface clearance as the matched table.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
from types import SimpleNamespace
import time

import numpy as np

from gmmapro.navigation.ground_benchmark import domain_from_packet
from gmmapro.navigation.ground_splat_free import support_constraints
from gmmapro.navigation.ompl_common import save, sha
from gmmapro.navigation.sparse_free_spline import SparseFreeSplineEquations

REPO = Path(__file__).resolve().parents[1]
INPUTS = Path('/runs/navigation-ground-field-v1/inputs')
ARCHIVE = Path('/runs/navigation-matched-complete-v2-20261106')
ATLAS = Path('/runs/navigation-free-equations-atlas-v1/ab1949fcee26')
METHOD = 'splat_clearance_conic'
CONFIG = REPO/'configs/navigation/free_clearance_v2.json'
VARIANTS = ('full', 'no_metric', 'no_clearance', 'isotropic')


def basis_endpoints(d=6):
    """Exact float32 first and last columns of Splat-Plan Bezier bases."""
    result = {}
    for order, key in enumerate(('time_pts', 'd_time_pts', 'dd_time_pts', 'ddd_time_pts')):
        out = np.zeros((d+1, 2), dtype=np.float32)
        fac = math.factorial(d)//math.factorial(d-order)
        for j in range(order+1):
            value = fac * math.comb(order, j) * (-1)**(order-j)
            out[j, 0] = value
            out[d-order+j, 1] = value
        result[key] = out
    return result


def isotropic_shape(shape, flat):
    """Same center, same mean inverse-metric strength in active dimensions."""
    W = np.linalg.inv(shape)
    if flat:
        W[:2, :2] = np.eye(2) * (np.trace(W[:2, :2])/2)
    else:
        W = np.eye(3) * (np.trace(W)/3)
    return np.linalg.inv(W)


def created_segments(path, polytopes, cells):
    """Replay the pinned routing predicate over the archived seed path.

    The first/last seed segments always create polytopes; all other creation
    steps follow the archived previous convex cell and float32 plane test.
    """
    ids = []
    for i in range(len(path)-1):
        segment = path[i:i+2]
        contained = False
        if i and ids:
            j = len(ids)-1
            A, b = polytopes[j]
            cell = cells[j]
            contained = bool(np.all(A @ segment.T - b[:, None] <= 0.))
            if cell is not None:
                contained = contained and cell.contains(segment).all()
        if i == 0 or i == len(path)-2 or not contained:
            ids.append(i)
            if len(ids) > len(polytopes):
                raise ValueError('Replay generated too many archived corridor sections')
    if len(ids) != len(polytopes):
        raise ValueError(f'Replay generated {len(ids)} sections vs archived {len(polytopes)}')
    return ids


def recover_domain(raw, atlas_cells, domain):
    details = raw['details']; official = details['official']; eq = details['equations']
    path = np.asarray(official['path'], dtype=np.float32)
    blocks = [np.asarray(p, dtype=np.float32) for p in official['polytopes']]
    polys = [(p[:, :3].copy(), p[:, 3].copy()) for p in blocks]
    cells = [None if i is None else atlas_cells[int(i)] for i in eq['free_component_ids']]
    if len(polys) == 1:
        # In the frozen upstream adapter, only the single-polytope case is
        # duplicated for the B-spline objective. The identity is shared.
        assert len(cells) == 2 and cells[0] is cells[1]
    else:
        assert len(cells) == len(polys)
    # All-free cases have exact clearance metadata directly from the atlas.
    # For mixed routes recover the actual creating seed segment of each
    # occupied-only corridor. Its midpoint determines soft face selection.
    indices = created_segments(path, polys, cells[:len(polys)]) if any(c is None for c in cells) else None
    records, occupied = {}, {}
    for j, (A, b) in enumerate(polys):
        cell = cells[j]
        records[id(A)] = (A, b, cell)
        if cell is not None:
            # Compare the preserved native plane prefix to its source cell.
            assert np.array_equal(A[:len(cell.A)], cell.A.astype(np.float32))
            assert np.array_equal(b[:len(cell.b)], cell.b.astype(np.float32))
            count = len(cell.obstacle_ids)
            rows = np.arange(len(cell.A)-count, len(cell.A))
            center = cell.center
        else:
            segment = path[indices[j]:indices[j]+2].astype(float)
            _, ground_b = support_constraints(domain, *segment)
            count = len(A)-len(ground_b)-12
            assert count >= 0
            rows = np.arange(count)
            center = segment.mean(axis=0)
        occupied[id(A)] = (rows, center)
    if len(polys) == 1:
        polys = polys*2
    fingerprint = hashlib.sha256()
    fingerprint.update(path[[0, -1]].tobytes())
    for (A,b),cell in zip(polys,cells):
        fingerprint.update(A.tobytes()+b.tobytes())
        fingerprint.update(np.array([-1 if cell is None else cell.component_id],dtype=np.int64).tobytes())
        if cell is not None:
            fingerprint.update(cell.center.tobytes()+cell.transform.tobytes()+cell.metric_shape.tobytes())
        rows, center = occupied[id(A)]
        fingerprint.update(rows.tobytes()+np.asarray(center).tobytes())
    return path, polys, records, occupied, cells, fingerprint.hexdigest()


def solve(recovered, method, cfg, flat):
    path, polys, records, occupied, cells, digest = recovered
    eq = SparseFreeSplineEquations.__new__(SparseFreeSplineEquations)
    eq.planner = SimpleNamespace(spline_planner=SimpleNamespace(spline_deg=6, time_pts=basis_endpoints()))
    eq.records, eq.occupied_planes = records, occupied
    eq.state = {'enabled': True}; eq.conic = True
    eq.weight = 0. if method == 'no_metric' else cfg['metric_weight']
    eq.clearance_margin = cfg['clearance_target_m']
    eq.clearance_weight = 0. if method == 'no_clearance' else cfg['clearance_weight']
    eq.native = {c.component_id: (c.center, isotropic_shape(c.metric_shape, flat) if method=='isotropic' else c.metric_shape)
                 for c in cells if c is not None}
    start = time.perf_counter()
    coeffs, ok = eq.calculate(polys, path[0], path[-1])
    seconds = time.perf_counter()-start
    spans = None
    if ok:
        cp = np.asarray(coeffs).transpose(0,2,1)
        spans = np.concatenate([cp, np.zeros_like(cp)], axis=2)
    return spans, dict(eq.last, optimizer_wall_s=seconds, solver_success=bool(ok), domain_sha256=digest)


def load_scene(scene):
    source = INPUTS/scene
    packet = json.loads((source/'tasks.json').read_text())
    atlas_path = ATLAS/scene/'atlas.pkl'
    atlas_meta = json.loads((atlas_path.parent/'manifest.json').read_text())
    assert sha(atlas_path)==atlas_meta['pickle_sha']
    for saved, filename in [('occupied_sha','occupied_geometry.npz'),('free_sha','free_geometry.npz'),('tasks_sha','tasks.json')]:
        assert atlas_meta['contract'][saved]==sha(source/filename)
    with atlas_path.open('rb') as f:
        atlas=pickle.load(f)
    return packet, domain_from_packet(packet), {c.component_id:c for c in atlas.cells}


def solve_scene(job):
    root, scene = job
    out = root/'solutions'/scene; out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():
        return json.loads((out/'complete.json').read_text())
    packet, domain, cells = load_scene(scene)
    cfg = json.loads(CONFIG.read_text())
    rows = []; cache = {}; t = time.perf_counter()
    for raw_path in sorted((ARCHIVE/'workers'/scene/METHOD).glob('query-*.json')):
        raw = json.loads(raw_path.read_text())
        assert raw['solver_success'] and len(raw['details']['attempts']) == 1
        assert raw['details']['attempts'][0]['free_enabled']
        recovered = recover_domain(raw, cells, domain)
        digest = recovered[-1]
        if digest not in cache:
            cache[digest] = {m:solve(recovered, m, cfg, hasattr(domain,'height')) for m in VARIANTS}
        answer = cache[digest]
        # Verify the replay of the unchanged full objective against the actual
        # original control points and original clearance/metric metadata.
        old_path = raw_path.with_suffix('.npz')
        assert sha(old_path)==raw['prediction_sha256']
        old = np.load(old_path)['spans']; full, meta = answer['full']
        assert full is not None and full.shape == old.shape
        err = float(np.max(abs(full-old)))
        old_eq = raw['details']['equations']
        assert meta['soc_constraints']==old_eq['soc_constraints'] and meta['clearance_auxiliaries']==old_eq['clearance_auxiliaries']
        assert meta['metric_segments']==old_eq['metric_segments']
        assert abs(meta['free_cost']-old_eq['free_cost']) < 2e-5
        assert abs(meta['clearance_cost']-old_eq['clearance_cost']) < 2e-5
        if err > 1e-4:
            raise ValueError(f'{raw_path}: full archived/replayed control error {err:g} m')
        assert all(v[1]['soc_constraints']==meta['soc_constraints'] for v in answer.values())
        assert all(v[1]['free_component_ids']==meta['free_component_ids'] for v in answer.values())
        for name, (spans, detail) in answer.items():
            prediction = None
            if spans is not None:
                prediction = out/f'{digest}-{name}.npz'
                if not prediction.exists():
                    np.savez_compressed(prediction, spans=spans)
            rows.append(dict(scene=scene,seed=raw['seed'],task=raw['task'],variant=name,
                             archived_raw_sha256=sha(raw_path), archived_full_prediction_sha256=sha(old_path),
                             replay_full_control_max_error_m=err, prediction=None if prediction is None else prediction.name,
                             prediction_sha256=None if prediction is None else sha(prediction), **detail))
    assert len(rows)==120
    save(out/'queries.json',rows)
    summary=dict(scene=scene,rows=len(rows),unique_domains=len(cache),seconds=time.perf_counter()-t,
                 max_full_control_error_m=max(r['replay_full_control_max_error_m'] for r in rows))
    save(out/'complete.json',summary)
    print('solved',summary,flush=True)
    return summary


def evaluate_scene(job):
    root, scene = job
    out=root/'evaluation'/scene; out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():
        return json.loads((out/'complete.json').read_text())
    import open3d as o3d
    from gmmapro.navigation import se3_body,pose_spline_contract as spline
    from gmmapro.navigation.contact_native import load_contact
    from gmmapro.navigation.ompl_common import ray_scene
    from gmmapro.navigation.se3_planner import SE3MeshValidator
    from gmmapro.navigation.trajectory_metrics import curve_metrics,clearance_samples
    native=load_contact();se3_body.optimized_contact=native;spline.optimized_contact=native
    source=INPUTS/scene;packet=json.loads((source/'tasks.json').read_text());domain=domain_from_packet(packet)
    tasks={t['task']:t for t in packet['tasks']}
    triangles=np.load(source/'mesh.npz')['triangles'];mesh=SE3MeshValidator(triangles,domain.body,domain.lo,domain.hi)
    empty=se3_body.SE3Collision(domain.body,np.empty((0,3)),np.empty((0,3,3)))
    ray=ray_scene(triangles)
    solutions=root/'solutions'/scene
    rows=json.loads((solutions/'queries.json').read_text());cache={};t=time.perf_counter()
    for row in rows:
        row.update(success=False,arc_length_m=None,sampled_surface_clearance_min_m=None)
        if not row['solver_success']:
            continue
        prediction=solutions/row['prediction'];assert sha(prediction)==row['prediction_sha256']
        key=(row['prediction_sha256'],row['task'])
        if key in cache:
            row.update(cache[key]);continue
        spans=np.load(prediction)['spans'];task=tasks[row['task']]
        ep=[float(np.linalg.norm(spans[0,0,:3]-np.asarray(task['start'][:3]))),
            float(np.linalg.norm(spans[-1,-1,:3]-np.asarray(task['goal'][:3])))]
        val=spline.certify_spans(spans,empty,domain,mesh=mesh);val['valid']=bool(val['valid'] and max(ep)<2e-5)
        quality=curve_metrics(spans,None);points,gap=clearance_samples(spans,None)
        dist=ray.compute_distance(o3d.core.Tensor(np.ascontiguousarray(points,dtype=np.float32)),nthreads=1).numpy().astype(float)-.23
        new=dict(success=val['valid'],physical_validation=val,endpoint_errors_m=ep,
                 arc_length_m=quality['arc_length_m'],sampled_surface_clearance_min_m=float(dist.min()),
                 clearance_sample_gap_bound_m=gap)
        row.update(new);cache[key]=new
    save(out/'queries.json',rows)
    summary=dict(scene=scene,rows=len(rows),successes={m:sum(r['success'] for r in rows if r['variant']==m) for m in VARIANTS},
                 unique_evaluations=len(cache),seconds=time.perf_counter()-t)
    save(out/'complete.json',summary);print('evaluated',summary,flush=True)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--stage',choices=['solve','evaluate'],required=True)
    p.add_argument('--scenes',default='all');p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True)
    contract=json.loads((ARCHIVE/'manifest.json').read_text())['contract']
    scenes=contract['scenes'] if a.scenes=='all' else a.scenes.split(',')
    assert set(scenes).issubset(contract['scenes'])
    for s in scenes:
        for name,digest in contract['inputs'][s].items():
            assert sha(INPUTS/s/name)==digest, (s,name)
    entry=solve_scene if a.stage=='solve' else evaluate_scene
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(entry,(a.root.resolve(),s)) for s in scenes]
        rows=[f.result() for f in as_completed(futures)]
    save(a.root/(a.stage+'-complete.json'),rows)


if __name__=='__main__':
    main()
