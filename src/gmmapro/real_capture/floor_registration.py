"""Repeated measured-floor alignment, never a constant-height/world-free prior.

Reference cells with multiple floor levels are rejected, not averaged. Terrain
heights are local observations; stair risers/treads remain different heights.
Only vertical pose corrections are solved, holding all XY/rotations fixed.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr


class FloorReference:
    def __init__(self,points,views,holdout,*,spacing=.15,minimum_views=3):
        points=np.asarray(points,float);views=np.asarray(views,int);holdout=np.asarray(holdout,bool)
        if points.ndim!=2 or points.shape[1]!=3 or len(points)!=len(views) or len(views)!=len(holdout) or not np.isfinite(points).all():raise ValueError('Matched finite floor observations required')
        self.spacing=float(spacing);self.cells={};self.rejected=0
        keys=np.floor(points[:,:2]/spacing).astype(int);order=np.lexsort((views,keys[:,1],keys[:,0]));keys=keys[order]
        starts=np.r_[0,np.flatnonzero(np.any(keys[1:]!=keys[:-1],axis=1))+1,len(keys)]
        for a,b in zip(starts[:-1],starts[1:]):
            ids=order[a:b];train=ids[~holdout[ids]];test=ids[holdout[ids]]
            if len(train)<6 or not len(test) or len(np.unique(views[train]))<minimum_views:continue
            z=points[train,2];height=float(np.median(z))
            # Multiple levels cannot be collapsed to a mean (e.g. two floors).
            if np.ptp(z)>.12 or np.percentile(z,90)-np.percentile(z,10)>.08 or np.max(abs(points[test,2]-height))>.06:
                self.rejected+=1;continue
            self.cells[tuple(keys[a])]=(height,len(np.unique(views[ids])))

    def heights(self,points):
        points=np.asarray(points,float).reshape(-1,3);keys=np.floor(points[:,:2]/self.spacing).astype(int)
        height=np.array([self.cells.get(tuple(key),(np.nan,0))[0] for key in keys])
        return height,keys

    def correction(self,world_points):
        points=np.asarray(world_points,float).reshape(-1,3);height,keys=self.heights(points);valid=np.isfinite(height)
        record=dict(accepted=False,points=len(points),matched=int(valid.sum()),matched_fraction=float(valid.mean()) if len(valid) else 0,
            matched_cells=len(np.unique(keys[valid],axis=0)),navigation_or_semantics_used=False)
        if valid.sum()<60 or record['matched_cells']<20 or record['matched_fraction']<.25:
            record['reason']='insufficient_repeated_floor_overlap';return 0.,record
        residual=height[valid]-points[valid,2];train=residual[::2];test=residual[1::2];delta=float(np.median(train))
        mad=float(np.median(abs(train-delta)));heldout=float(abs(np.median(test)-delta));spread=float(np.percentile(residual,90)-np.percentile(residual,10))
        record.update(delta_z_m=delta,mad_m=mad,heldout_median_disagreement_m=heldout,p90_p10_m=spread)
        if abs(delta)>1.5 or mad>.035 or heldout>.025 or spread>.12:
            record['reason']='ambiguous_or_inconsistent_floor_correspondences';return 0.,record
        record.update(accepted=True,reason='single_level_repeated_floor_verified');return delta,record


def solve_height_graph(original_z,edges,anchors,fixed,*,iterations=30):
    """Robust restricted pose graph: variables are ONLY z corrections.

    edges: (a,b, measured WORLD dz, sigma); anchors: (node, WORLD z,sigma).
    Fixed reference nodes are eliminated exactly, not flattened or merely
    assigned large weights. Real relative height differences enter the RHS.
    """
    z=np.asarray(original_z,float);fixed=np.asarray(fixed,bool)
    if z.ndim!=1 or fixed.shape!=z.shape or not fixed.any() or not np.isfinite(z).all():raise ValueError('Anchored finite height graph required')
    variables=np.flatnonzero(~fixed);lookup={int(n):i for i,n in enumerate(variables)};rows=[];cols=[];values=[];rhs=[];sigmas=[]
    def add(coefficients,target,sigma):
        if not np.isfinite(target) or not np.isfinite(sigma) or sigma<=0:raise ValueError('Finite positive measurement uncertainty required')
        active=[(lookup[n],v) for n,v in coefficients if n in lookup]
        if not active:return
        row=len(rhs)
        for col,value in active:rows.append(row);cols.append(col);values.append(value)
        rhs.append(target);sigmas.append(sigma)
    for a,b,dz,sigma in edges:add([(int(a),-1.),(int(b),1.)],float(dz-(z[b]-z[a])),sigma)
    for n,height,sigma in anchors:add([(int(n),1.)],float(height-z[n]),sigma)
    A=coo_matrix((values,(rows,cols)),shape=(len(rhs),len(variables))).tocsr();rhs=np.asarray(rhs);sigmas=np.asarray(sigmas)
    if len(variables) and not len(rhs):raise ValueError('No constraints on variable heights')
    x=np.zeros(len(variables));history=[]
    for _ in range(iterations):
        residual=(A@x-rhs)/sigmas;weight=np.minimum(1.,1.345/np.maximum(abs(residual),1e-12))
        scale=np.sqrt(weight)/sigmas
        solved=lsqr(A.multiply(scale[:,None]),rhs*scale,atol=1e-10,btol=1e-10,iter_lim=20000)
        if solved[1] not in [0,1,2]:raise RuntimeError('Height least-squares did not converge: '+str(solved[1]))
        change=float(np.max(abs(solved[0]-x))) if len(x) else 0.;x=solved[0];history.append(change)
        if change<1e-6:break
    delta=np.zeros(len(z));delta[variables]=x
    return z+delta,dict(variables=len(variables),fixed_nodes=int(fixed.sum()),constraints=len(rhs),iterations=len(history),
        maximum_correction_m=float(np.max(abs(delta))),iteration_changes_m=history,only_vertical_variables=True,constant_height_assumption=False)
