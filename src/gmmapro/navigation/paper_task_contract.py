"""Explicit common-task adaptations around the pinned upstream planners.

No mesh or task ground truth enters the initializer or optimization. Free
support changes seed selection only; the original occupied veto is retained.
These adapters are not claims of reproducing the papers' original tasks.
"""
import numpy as np
from .native_free_seed import GridSegmentCheck


def install_splat_workspace(planner,lo,hi):
    """Constrain every optimizer corridor to the SAME requested workspace."""
    import torch
    original=planner.get_polytope_from_outputs
    def clipped(data):
        a,b=original(data)
        eye=torch.eye(3,dtype=a.dtype,device=a.device)
        bounds=torch.as_tensor(np.r_[hi,-np.asarray(lo)],dtype=b.dtype,device=b.device)
        return torch.cat([a,eye,-eye]),torch.cat([b,bounds])
    planner.get_polytope_from_outputs=clipped


def exact_grid_endpoints(path, start, goal, check):
    """Retain requested endpoints, checking connectors before corridor solving."""
    if path is None or len(path) == 0:
        raise ValueError('no_grid_path')
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    path = np.asarray(path, float)
    if not check(start, path[0]) or not check(path[-1], goal):
        raise ValueError('endpoint_connector_blocked')
    joined = np.vstack([start, path, goal])
    joined = joined[np.r_[True, np.linalg.norm(np.diff(joined, axis=0), axis=1) > 1e-10]]
    if len(joined) < 2:
        raise ValueError('degenerate_task')
    return joined


class SplatSeedContract:
    """Official grid route plus optional locally free-supported shortcuts.

    The base route remains available when the free ellipsoids are disconnected.
    An edge must lie in one native free ellipsoid and pass the unchanged
    inflated occupied-grid slab test. Free evidence alone never grants passage.
    """
    def __init__(self, voxel, free=None):
        self.original = voxel.create_path
        self.voxel = voxel
        self.hits = self.fallbacks = 0
        self.fallback_reasons = {}
        grid = voxel.grid_centers.cpu().numpy()
        self.check = GridSegmentCheck(voxel.non_navigable_grid.cpu().numpy(),
                                      grid[0, 0, 0], voxel.cell_sizes.cpu().numpy())
        self.free = free
        self.enabled = True
        if free is not None:
            from scipy.spatial import cKDTree
            self.means, covs = (np.asarray(x, float) for x in free)
            self.inverse = np.linalg.inv(covs)
            self.radius = float(np.sqrt(np.linalg.eigvalsh(covs)[:, -1]).max())
            self.tree = cKDTree(self.means)

    def supported(self, a, b):
        ids = sorted(self.tree.query_ball_point(a, self.radius))
        if not ids:
            return False
        da, db = a-self.means[ids], b-self.means[ids]
        qa = np.einsum('ni,nij,nj->n', da, self.inverse[ids], da)
        qb = np.einsum('ni,nij,nj->n', db, self.inverse[ids], db)
        # Convexity: the complete segment lies in the SAME 1-sigma ellipsoid.
        return bool(np.any((qa <= 1.) & (qb <= 1.)))

    def __call__(self, start, goal):
        a, b = start.cpu().numpy(), goal.cpu().numpy()
        if not self.check(a, a) or not self.check(b, b):
            raise ValueError('endpoint_occupied_or_outside')
        # Upstream torch geometry is float32; retain its precision after the
        # float64 slab checks rather than feeding float64 segments to its QP.
        path = exact_grid_endpoints(self.original(start, goal), a, b, self.check).astype(a.dtype)
        if self.free is None or not self.enabled:
            return path
        out = [path[0]]; i = 0; checks = 0
        while i < len(path)-1:
            chosen = i+1
            for j in range(len(path)-1, i+1, -1):
                if checks >= 128:
                    break
                checks += 1
                if self.supported(path[i], path[j]) and self.check(path[i], path[j]):
                    chosen = j
                    break
            out.append(path[chosen]); i = chosen
        if len(out) < len(path):
            self.hits += 1
        else:
            self.fallbacks += 1
            self.fallback_reasons['no_local_shortcut'] = self.fallback_reasons.get('no_local_shortcut', 0)+1
        return np.asarray(out, dtype=path.dtype)


def adapt_foci_solver(text):
    """Hard linear endpoints, not squared zero constraints with zero Jacobian."""
    begin = text.index('    # start start pose contraint')
    end = text.index('    # Position constraints', begin)
    text = text[:begin] + '''    # Common benchmark: fixed-yaw exact translation endpoints.
    cons = cas.vertcat(cons, curve[0,:3].T-start_pos[:3], curve[-1,:3].T-end_pos[:3])
    lbg = np.concatenate((lbg, np.zeros(6)))
    ubg = np.concatenate((ubg, np.zeros(6)))

''' + text[end:]
    return text


def adapt_foci_planner(text):
    old = 'self.ubg[-1] = astar_length * 1.0'
    if old not in text:
        raise ValueError('unexpected upstream FOCI bound assignment')
    text = text.replace(old, '# Keep the declared acceleration bound; do not overwrite it with path length.')
    old = 'num_samples=num_samples, z_range=BENCH_BOUNDS[2]'
    if old not in text:
        raise ValueError('unexpected upstream FOCI solver invocation')
    return text.replace(old, 'num_samples=num_samples, x_range=BENCH_BOUNDS[0], y_range=BENCH_BOUNDS[1], z_range=BENCH_BOUNDS[2]')
