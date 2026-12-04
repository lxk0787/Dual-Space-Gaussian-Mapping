#!/usr/bin/env python3
"""Read-only geometric rejection audit; relaxed tests are diagnostics, not plans."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from gmmapro.navigation.global_roadmap import IndexedDualSpace, RadiusBucketIndex
from gmmapro.navigation.ellipsoid_planner import segment_minimum, covered_intervals

ROOT = Path('/runs/global-ellipsoid-navigation-20261013')


def topology(nodes, pairs):
    ij = np.asarray(pairs, int).reshape(-1, 2)
    graph = csr_matrix((np.ones(len(ij)), (ij[:, 0], ij[:, 1])), shape=(len(nodes), len(nodes)))
    k, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    return dict(components=int(k), largest_nodes=int(sizes.max()), isolated_nodes=int(np.sum(sizes == 1)))


def run(scene):
    folder = ROOT / scene
    cfg = json.loads((folder/'resolved_config.json').read_text())
    g = np.load(folder/'geometry.npz')
    space = IndexedDualSpace(g['occupied_means'], g['occupied_covariances']*cfg['sigma']**2,
        g['free_means'], g['free_covariances']*cfg['sigma']**2, np.diag(np.array(cfg['robot_semiaxes_m'])**2))
    raw_fc = g['free_means']; raw_fq = g['free_covariances']*cfg['sigma']**2
    raw_index = RadiusBucketIndex(raw_fc, np.sqrt(np.linalg.eigvalsh(raw_fq)[:, -1]))
    raw_fi = np.linalg.inv(raw_fq); raw_oi = np.linalg.inv(space.oq)

    def classify(a, b):
        occ = space.candidates(a, b)
        collision_raw = bool(len(occ) and np.any(segment_minimum(a, b, space.oc[occ], raw_oi[occ]) <= 1+1e-9))
        collision_body = bool(len(occ) and np.any(space.occupied_certificate(a, b, occ) <= 1+1e-9))
        fi = raw_index.segment(a, b)
        free_raw = covered_intervals(a, b, raw_fc[fi], raw_fi[fi])
        fi = space.candidates(a, b, free=True)
        free_body = covered_intervals(a, b, space.fc[fi], space.fi[fi])
        return dict(raw_occupied_hit=collision_raw, body_occupied_reject=collision_body,
            raw_free_covered=bool(free_raw), body_free_covered=bool(free_body),
            inflation_only_reject=collision_body and not collision_raw,
            erosion_only_loss=bool(free_raw and not free_body),
            both_body_checks_reject=bool(collision_body and not free_body),
            valid=bool(not collision_body and free_body))

    def stats(rows):
        return dict(count=len(rows), counts={k:sum(int(r[k]) for r in rows) for k in rows[0]})

    groups = []
    for method in cfg['methods']:
        packet = np.load(folder/('%s-s0.npz'%method)); nodes = packet['nodes']; tree = cKDTree(nodes)
        pairs = set()
        for i, p in enumerate(nodes):
            _, js = tree.query(p, k=min(cfg['neighbors']+1, len(nodes)))
            for j in np.atleast_1d(js):
                if i != j:pairs.add(tuple(sorted((i, int(j)))))
        pairs = sorted(pairs)
        bounded = [p for p in pairs if np.linalg.norm(nodes[p[0]]-nodes[p[1]]) <= cfg['maximum_edge_length_m']]
        sample = np.random.RandomState(20261013).choice(len(bounded), min(1024, len(bounded)), replace=False)
        selected = [bounded[i] for i in sorted(sample)]
        rows = [dict(i=i, j=j, **classify(nodes[i], nodes[j])) for i,j in selected]
        counts = stats([{k:v for k,v in r.items() if k not in ('i','j')} for r in rows])
        accepted = [(int(e[0]), int(e[1])) for e in packet['edges']]
        groups.append(dict(method=method, seed=0, candidate_pairs=len(pairs), within_30m_pairs=len(bounded),
            candidate_graph_ignoring_all_collision=topology(nodes, pairs),
            candidate_graph_length_limit_only=topology(nodes, bounded), actual_graph=topology(nodes, accepted),
            sampled_edge_checks=counts, sampled_edges=rows))
    inds = np.linspace(0, len(g['trajectory'])-1, min(256, len(g['trajectory'])), dtype=int)
    points = g['trajectory'][inds]
    point_rows = [classify(p, p) for p in points]
    # Native posterior includes occupied AND free evidence. It is not the solid
    # occupied ellipsoid union used by the experimental planning adapter.
    from gmmapro.navigation.native_geometry import load_geometry_map
    asset = json.loads((folder/'assets.json').read_text())
    native = asset['sources'][0]['path']
    native_map = load_geometry_map(native)
    prob, var = native_map.query_occupancy_batch(np.ascontiguousarray(points+g['origin'], dtype=np.float32))
    prob=np.asarray(prob); var=np.asarray(var); finite=np.isfinite(prob)&np.isfinite(var)
    raw_hit=np.array([r['raw_occupied_hit'] for r in point_rows])
    posterior = dict(finite=int(finite.sum()), nonfinite=int((~finite).sum()),
        occupancy_quantiles=np.percentile(prob[finite], [0,25,50,75,100]).tolist(),
        below_half=int(np.sum(finite & (prob<.5))),
        raw_occupied_hit_but_native_below_half=int(np.sum(finite & raw_hit & (prob<.5))),
        interpretation='threshold .5 used only to show model mismatch, not a navigation safety threshold')
    result = dict(scene=scene, sigma=cfg['sigma'], robot_semiaxes_m=cfg['robot_semiaxes_m'],
        raw_free=len(raw_fc), body_free_retained=len(space.fc), free_components_removed=len(raw_fc)-len(space.fc),
        trajectory_samples=dict(indices=inds.tolist(), checks=stats(point_rows), native_posterior=posterior,
            raw_values=[dict(index=int(i), occupancy=float(p) if np.isfinite(p) else None,
                variance=float(v) if np.isfinite(v) else None, **r) for i,p,v,r in zip(inds,prob,var,point_rows)]),
        methods=groups,
        caveats=['samples of candidate edges, not exhaustive connectivity of continuous free space',
                 'camera centers are diagnostic locations, not guaranteed collision-free robot poses',
                 'relaxing occupied/free constraints is NOT an accepted planning solution',
                 'non-SPD map components excluded by original geometry export; no physical safety claim'])
    (folder/'connectivity_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(scene=scene, free_retained=[len(space.fc),len(raw_fc)],
        trajectory=stats(point_rows), posterior=posterior,
        methods=[{k:v for k,v in r.items() if k!='sampled_edges'} for r in groups])),flush=True)


if __name__ == '__main__':
    for scene in ['kitti360-0000','semantickitti-0008']:run(scene)
