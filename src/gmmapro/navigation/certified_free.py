"""Native-free proposals clipped by hard occupied support planes.

Certificates apply to a frozen bounded-ellipsoid collision model, NOT to
physical free-space probability or unobserved surfaces. No semantic/GT input.
The robot is enclosed by a sphere; every plane includes its support radius.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree


def closest_normals(point, means, covs):
    """Normals toward ellipsoids. Exact support, not projection accuracy,
    establishes the separating halfspace used below."""
    w, v = np.linalg.eigh(covs)
    if np.any(w <= 0) or not np.isfinite(w).all():
        raise ValueError('invalid occupied covariance: cannot certify')
    d = np.einsum('nji,nj->ni', v, point-means)
    inside = np.sum(d*d/w, axis=1) <= 1.
    low = np.zeros(len(w)); high = np.linalg.norm(d, axis=1)*np.sqrt(w[:, -1])+1.
    for _ in range(45):
        mid = (low+high)*.5
        outside = np.sum(w*d*d/(w+mid[:, None])**2, axis=1) > 1.
        low = np.where(outside, mid, low); high = np.where(outside, high, mid)
    closest = means+np.einsum('nij,nj->ni', v, w*d/(w+high[:, None]))
    n = closest-point
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    return n, inside


@dataclass
class FreeCell:
    component_id: int
    center: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    A: np.ndarray
    b: np.ndarray
    obstacle_ids: np.ndarray

    def contains(self, points, margin=0.):
        points = np.atleast_2d(points)
        return np.all(points@self.A.T <= self.b-margin, axis=1)


class CertifiedFreeAtlas:
    """An inscribed native free box intersected with obstacle-safe halfspaces.

    All obstacles whose AABB can meet the box swept by the robot participate.
    Other obstacles are excluded by a conservative AABB separation proof.
    Cells are not required to connect globally; ordinary planning stays valid.
    """
    def __init__(self, means, covs, free_means, free_covs, lo, hi,
                 radius=.12, component_ids=None, max_cells=2048, padding=2e-5,
                 proposal_sigma=1.):
        self.means, self.covs = np.asarray(means, float), np.asarray(covs, float)
        self.radius, self.padding = radius, padding
        self.lo, self.hi = np.asarray(lo), np.asarray(hi)
        if (not np.isfinite(self.covs).all() or
                np.any(np.linalg.eigvalsh(self.covs) <= 0)):
            raise ValueError('invalid occupied covariance')
        occ_extent = np.sqrt(np.diagonal(self.covs, axis1=1, axis2=2))+radius+padding
        self.occ_lo, self.occ_hi = self.means-occ_extent, self.means+occ_extent
        ids = np.arange(len(free_means)) if component_ids is None else np.asarray(component_ids)
        self.cells = []; self.rejected = 0
        # Stable intrinsic ordering, independent of queries and mesh outcomes.
        order = sorted(range(len(ids)), key=lambda i: (-np.linalg.det(free_covs[i]), int(ids[i])))[:max_cells]
        for i in order:
            m, q = np.asarray(free_means[i]), np.asarray(free_covs[i])
            w, v = np.linalg.eigh(q)
            if np.any(w <= 0) or not np.isfinite(w).all():
                self.rejected += 1; continue
            half = proposal_sigma*np.sqrt(w/3.)
            extent = np.abs(v)@half
            lower, upper = np.maximum(m-extent, lo), np.minimum(m+extent, hi)
            if np.any(m <= lo) or np.any(m >= hi) or np.any(lower >= upper):
                self.rejected += 1; continue
            # Unit normals make the padding a coordinate distance.
            A = np.vstack([v.T, -v.T, np.eye(3), -np.eye(3)])
            b = np.r_[half+v.T@m, half-v.T@m, hi, -np.asarray(lo)]-padding
            candidates = np.flatnonzero(np.all(self.occ_hi >= lower, axis=1)&np.all(self.occ_lo <= upper, axis=1))
            if len(candidates):
                n, inside = closest_normals(m, self.means[candidates], self.covs[candidates])
                supports = np.sqrt(np.einsum('ni,nij,nj->n', n, self.covs[candidates], n))
                offsets = np.sum(n*self.means[candidates], axis=1)-supports-radius-padding
                if inside.any() or np.any(n@m >= offsets):
                    self.rejected += 1; continue
                A = np.vstack([A,n]); b = np.r_[b,offsets]
            self.cells.append(FreeCell(int(ids[i]),m,lower,upper,A,b,candidates))
        self.tree = cKDTree(np.array([c.center for c in self.cells]).reshape(-1,3))
        self.lower = np.array([c.lower for c in self.cells]).reshape(-1,3)
        self.upper = np.array([c.upper for c in self.cells]).reshape(-1,3)
        self.max_radius = max((np.linalg.norm(np.maximum(c.upper-c.center,c.center-c.lower)) for c in self.cells),default=0.)
        self.queries = self.hits = self.cleared_voxels = 0
        self.revision = 0

    def invalidate(self):
        """Any native add/fuse/remove/update invalidates this frozen atlas."""
        self.revision += 1; self.cells = []; self.tree = cKDTree(np.empty((0,3)))

    def containing_segment(self, a, b):
        self.queries += 1
        ids=np.asarray(sorted(self.tree.query_ball_point(a,self.max_radius)),int)
        if len(ids):
            ids=ids[np.all(self.lower[ids]<=np.minimum(a,b),axis=1)&np.all(self.upper[ids]>=np.maximum(a,b),axis=1)]
        for i in ids:
            cell = self.cells[i]
            if cell.contains([a,b]).all():
                self.hits += 1; return cell
        return None

    def shortcut_path(self,path):
        """Batched path membership, not O(shortcut attempts * all cells).

        For each point store the furthest later point sharing a convex cell.
        Equal geometry gives deterministic greedy shortcuts, no GT selection.
        """
        furthest=np.minimum(np.arange(len(path))+1,len(path)-1)
        path_lo,path_hi=path.min(0),path.max(0)
        for c in self.cells:
            if np.any(c.upper<path_lo) or np.any(c.lower>path_hi):continue
            ids=np.flatnonzero(np.all(path>=c.lower,axis=1)&np.all(path<=c.upper,axis=1))
            if len(ids)<2:continue
            self.queries+=1
            ids=ids[c.contains(path[ids])]
            if len(ids)>1:
                furthest[ids]=np.maximum(furthest[ids],ids[-1]);self.hits+=1
        out=[path[0]];i=0
        while i<len(path)-1:
            i=int(furthest[i]);out.append(path[i])
        return np.asarray(out,dtype=path.dtype)

    def clear_certified_voxels(self, centers, blocked, cell_sizes):
        """Clear only boxes wholly inside a robot-inflated safety certificate."""
        flat = centers.reshape(-1,3); mask = blocked.reshape(-1).copy()
        tree = cKDTree(flat)
        half = np.asarray(cell_sizes)/2
        for cell in self.cells:
            r = np.linalg.norm(np.maximum(cell.upper-cell.center,cell.center-cell.lower))
            ids = np.asarray(tree.query_ball_point(cell.center,r),int)
            ids = ids[mask[ids]]
            if len(ids):
                margin = np.abs(cell.A)@half
                safe = np.all(flat[ids]@cell.A.T <= cell.b-margin,axis=1)
                self.cleared_voxels += int(safe.sum()); mask[ids[safe]] = False
        return mask.reshape(blocked.shape)

    def statistics(self):
        return dict(cells=len(self.cells),rejected=self.rejected,queries=self.queries,
                    hits=self.hits,cleared_voxels=self.cleared_voxels,
                    bytes=sum(c.A.nbytes+c.b.nbytes+c.center.nbytes+c.lower.nbytes+c.upper.nbytes+c.obstacle_ids.nbytes for c in self.cells))


def install_free_constraints(planner, atlas, *, clear_grid=True, reuse_corridors=True):
    """Official Splat seed, collision-set and QP with certified local reuse."""
    import torch
    from .paper_task_contract import SplatSeedContract
    voxel = planner.gsplat_voxel
    if clear_grid:
        mask = atlas.clear_certified_voxels(voxel.grid_centers.cpu().numpy(),
            voxel.non_navigable_grid.cpu().numpy(),voxel.cell_sizes.cpu().numpy())
        voxel.non_navigable_grid = torch.as_tensor(mask,device=voxel.non_navigable_grid.device)
    seed = SplatSeedContract(voxel)
    def route(start,goal):
        a,b = start.cpu().numpy(),goal.cpu().numpy()
        if atlas.containing_segment(a,b) is not None:
            return np.stack([a,b])
        return atlas.shortcut_path(seed(start,goal))
    voxel.create_path=route
    if reuse_corridors:
        original_set=planner.collision_set.compute_set_one_step
        original_poly=planner.get_polytope_from_outputs
        def collision(segment):
            c=atlas.containing_segment(*segment.cpu().numpy())
            return {'certified_cell':c} if c is not None else original_set(segment)
        def poly(data):
            if 'certified_cell' not in data:return original_poly(data)
            c=data['certified_cell']
            return torch.as_tensor(c.A,dtype=torch.float32),torch.as_tensor(c.b,dtype=torch.float32)
        planner.collision_set.compute_set_one_step=collision
        planner.get_polytope_from_outputs=poly
    return atlas
