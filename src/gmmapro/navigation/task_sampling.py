"""Topology-blind, shared endpoint tasks for frozen-map planning experiments."""
import numpy as np


def distance_stratified_tasks(pool, seed, bins, per_bin):
    """Never asks a planner whether the pair connects; missing bins stay explicit."""
    pool = np.asarray(pool, float).reshape(-1, 3)
    if not np.isfinite(pool).all() or per_bin < 1:
        raise ValueError('invalid task pool')
    rng = np.random.RandomState(seed)
    i, j = np.triu_indices(len(pool), 1)
    distances = np.linalg.norm(pool[i]-pool[j], axis=1)
    tasks = []
    for index, (lo, hi) in enumerate(bins):
        if not 0 <= lo < hi:
            raise ValueError('invalid distance interval')
        choices = np.flatnonzero((distances >= lo) & (distances < hi))
        order = rng.permutation(choices)
        for k in range(per_bin):
            row = dict(seed=int(seed), distance_bin=index, distance_range_m=[lo, hi],
                       query=len(tasks), available_unique_pairs=len(choices))
            if k >= len(order):
                row.update(start=None, goal=None, status='insufficient_endpoint_pairs')
            else:
                a, b = int(i[order[k]]), int(j[order[k]])
                if rng.randint(2): a, b = b, a
                row.update(start=pool[a].tolist(), goal=pool[b].tolist(),
                           pool_indices=[a,b], status='ready')
            tasks.append(row)
    return tasks


def trajectory_quantile_indices(positions, quantiles):
    """Spatial arc-length quantiles, independent of collision or method outcome."""
    p=np.asarray(positions,float)
    if p.ndim!=2 or p.shape[1]!=3 or not len(p):raise ValueError('positions required')
    q=np.asarray(quantiles,float)
    if np.any((q<0)|(q>1)):raise ValueError('quantiles out of bounds')
    distance=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    return np.searchsorted(distance,q*distance[-1]).astype(int)
