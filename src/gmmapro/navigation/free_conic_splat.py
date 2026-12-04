"""Native free ellipsoids in the official Splat optimization equations.

No change to map integration, occupied support, robot, seed or evaluator.
Ellipsoids propose CENTER domains, clipped against all expanded occupied AABBs.
Fixed local anisotropic costs keep a QP; exact ellipsoid domains add SOC cones.
"""
from dataclasses import dataclass
from contextlib import contextmanager
import hashlib
import time
import numpy as np
from scipy.spatial import cKDTree
from .certified_free import closest_normals
from .ground_splat_free import ground_slice
from .free_metric_qp import free_metric_quadratic


@dataclass
class ConicFreeCell:
    component_id: int
    center: np.ndarray
    shape: np.ndarray
    transform: np.ndarray
    metric_shape: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    A: np.ndarray
    b: np.ndarray
    obstacle_ids: np.ndarray

    def contains(self,points):
        points=np.atleast_2d(points)
        return (np.all(points>=self.lower-2e-6,axis=1)&np.all(points<=self.upper+2e-6,axis=1)&np.all(points@self.A.T<=self.b,axis=1)&
                (np.linalg.norm((points-self.center)@self.transform.T,axis=1)<=1-1e-10))


class ConicFreeAtlas:
    def __init__(self,means,covs,free_means,free_covs,component_ids,lo,hi,*,height=None,radius=.23,max_cells=1024,padding=2e-5):
        means,covs=np.asarray(means,float),np.asarray(covs,float)
        if means.shape!=(len(means),3) or covs.shape!=(len(means),3,3) or not np.isfinite(means).all() or not np.isfinite(covs).all():
            raise ValueError('finite matched occupied geometry required')
        if len(covs) and (not np.allclose(covs,covs.swapaxes(1,2)) or np.linalg.eigvalsh(covs).min()<=0):
            raise ValueError('positive definite occupied support required')
        self.radius=radius;self.padding=padding;self.height=height;self.cells=[];self.rejected=0;self.queries=self.hits=0
        self.lo,self.hi=np.asarray(lo,float),np.asarray(hi,float);extent=np.sqrt(np.diagonal(covs,axis1=1,axis2=2))+radius+padding
        occ_lo,occ_hi=means-extent,means+extent;proposals=[]
        for m,q,cid in zip(free_means,free_covs,component_ids):
            if height is None:center=np.asarray(m,float);shape=np.asarray(q,float)*9;projection=np.eye(3);metric=shape
            else:
                sliced=ground_slice(m,q,height)
                if sliced is None:continue
                xy,shape=sliced;center=np.r_[xy,height];projection=np.eye(3)[:2];metric=np.zeros((3,3));metric[:2,:2]=shape;metric[2,2]=9*q[2,2]
            if not np.isfinite(shape).all() or np.linalg.eigvalsh(shape).min()<=0:continue
            proposals.append((-float(np.linalg.det(shape)),int(cid),center,shape,projection,metric))
        self.proposals=len(proposals)
        for _,cid,center,shape,projection,metric in sorted(proposals,key=lambda p:(p[0],p[1]))[:max_cells]:
            transform=np.linalg.solve(np.linalg.cholesky(shape),projection)
            half=np.sqrt(np.diag(shape));ext=projection.T@half
            lower=np.maximum(center-ext,self.lo+radius);upper=np.minimum(center+ext,self.hi-radius)
            if height is not None:lower[2]=upper[2]=height
            dims=slice(None) if height is None else slice(0,2)
            if np.any(lower[dims]>=upper[dims]) or np.any(center[dims]<=lower[dims]) or np.any(center[dims]>=upper[dims]):self.rejected+=1;continue
            A=np.vstack([np.eye(3),-np.eye(3)]);b=np.r_[self.hi-radius,-self.lo-radius]-padding
            ids=np.flatnonzero(np.all(occ_hi>=lower,axis=1)&np.all(occ_lo<=upper,axis=1))
            if len(ids):
                n,inside=closest_normals(center,means[ids],covs[ids]);support=np.sqrt(np.einsum('ni,nij,nj->n',n,covs[ids],n))
                offsets=np.sum(n*means[ids],axis=1)-support-radius-padding
                if inside.any() or np.any(n@center>=offsets):self.rejected+=1;continue
                A=np.vstack([A,n]);b=np.r_[b,offsets]
            self.cells.append(ConicFreeCell(cid,center,shape,transform,metric,lower,upper,A,b,ids))
        self.tree=cKDTree(np.array([c.center for c in self.cells]).reshape(-1,3))
        self.max_radius=max((np.linalg.norm(np.maximum(c.upper-c.center,c.center-c.lower)) for c in self.cells),default=0.)
        # Static scale buckets preserve the exact candidate predicate/order.
        # One giant ellipsoid must not turn every local query into a scan of
        # all small cells within the global maximum-radius ball.
        radii=np.array([np.linalg.norm(np.maximum(c.upper-c.center,c.center-c.lower)) for c in self.cells])
        codes=np.ceil(np.log2(np.maximum(radii,1e-12))).astype(int);self.radius_buckets=[]
        for code in sorted(set(codes)):
            ids=np.flatnonzero(codes==code);self.radius_buckets.append((ids,cKDTree(self.tree.data[ids]),float(radii[ids].max())))
        dim=3 if height is None else 2
        self.query_lower=np.array([c.lower for c in self.cells]).reshape(-1,3)
        self.query_upper=np.array([c.upper for c in self.cells]).reshape(-1,3)
        self.query_transform=np.array([c.transform for c in self.cells]).reshape(-1,dim,3)
        h=hashlib.sha256()
        for value in [means,covs,np.asarray(free_means),np.asarray(free_covs),np.asarray(component_ids),np.r_[lo,hi,radius]]:h.update(value.tobytes())
        self.fingerprint=h.hexdigest()

    def containing_segment(self,a,b):
        self.queries+=1;a,b=np.asarray(a),np.asarray(b)
        if self.height is not None and max(abs(a[2]-self.height),abs(b[2]-self.height))>2e-6:return None
        ids=[]
        for rows,tree,radius in self.radius_buckets:ids.extend(rows[tree.query_ball_point(a,radius)].tolist())
        ids=np.asarray(ids,int)
        ids=ids[np.all(self.query_lower[ids]<=np.minimum(a,b)+2e-6,axis=1)&
                np.all(self.query_upper[ids]>=np.maximum(a,b)-2e-6,axis=1)]
        # Vectorized necessary conditions only; original contains() is still
        # the final decision. Absolute-product roundoff guards avoid rejecting
        # near-boundary cells with highly anisotropic/cancelling transforms.
        delta=np.stack([a,b])[None,:,:]-self.tree.data[ids,None,:]
        local=np.einsum('nij,nkj->nki',self.query_transform[ids],delta)
        magnitude=np.einsum('nij,nkj->nki',abs(self.query_transform[ids]),abs(delta))
        ids=ids[np.all(abs(local)<=1+1e-9+64*np.finfo(float).eps*magnitude,axis=(1,2))]
        ids=sorted(ids,key=lambda i:self.cells[i].component_id)
        for i in ids:
            c=self.cells[i]
            if np.any(c.lower>np.minimum(a,b)+2e-6) or np.any(c.upper<np.maximum(a,b)-2e-6):continue
            if c.contains([a,b]).all():self.hits+=1;return c
        return None

    def statistics(self):
        return dict(cells=len(self.cells),proposals=self.proposals,rejected=self.rejected,queries=self.queries,hits=self.hits,
            index='immutable radius-bucket cKDTree; exact component-ID order',
            index_array_bytes=self.query_lower.nbytes+self.query_upper.nbytes+self.query_transform.nbytes+
                sum(ids.nbytes+tree.data.nbytes for ids,tree,radius in self.radius_buckets),
            bytes=sum(sum(x.nbytes for x in [c.center,c.shape,c.transform,c.metric_shape,c.lower,c.upper,c.A,c.b,c.obstacle_ids]) for c in self.cells))


class FreeSplineEquations:
    """Instance-scoped metadata + exact QP/SOCP extension of official matrices.

    Enter routing_context during official generate_path to teach its polytope
    reuse check about SOC domains. The global is restored even on exceptions.
    Only one query per upstream process is supported, as in the official code.
    """
    def __init__(self,planner,atlas,state,free,domain,*,metric_weight=0.,conic=False):
        if metric_weight<0 or not np.isfinite(metric_weight):raise ValueError('nonnegative metric weight')
        self.planner,self.atlas,self.state,self.domain=planner,atlas,state,domain
        self.weight,self.conic=metric_weight,conic;self.records={};self.last={}
        self.native={}
        for cid,m,q in zip(free['component_ids'],free['means'],free['covariances']):
            if hasattr(domain,'height'):
                sliced=ground_slice(m,q,domain.height)
                if sliced is None:continue
                xy,S=sliced;center=np.r_[xy,domain.height];Q=np.zeros((3,3));Q[:2,:2]=S;Q[2,2]=9*q[2,2]
            else:center=m;Q=9*q
            self.native[int(cid)]=(center,Q)
        original_poly=planner.get_polytope_from_outputs
        def poly(data):
            A,b=original_poly(data);cell=data.get('native_free_cell')
            if cell is None and self.state['enabled'] and self.weight>0:cell=atlas.containing_segment(*data['path'].cpu().numpy())
            self.records[id(A)]=(A,b,cell if self.state['enabled'] else None)
            return A,b
        planner.get_polytope_from_outputs=poly
        original_route=planner.gsplat_voxel.create_path
        def route(a,b):self.records.clear();self.last={};return original_route(a,b)
        planner.gsplat_voxel.create_path=route
        self.original_calculate=planner.spline_planner.calculate_b_spline_coeff
        planner.spline_planner.calculate_b_spline_coeff=self.calculate

    @contextmanager
    def routing_context(self):
        import splatplan.splatplan as upstream
        original=upstream.compute_segment_in_polytope
        def check(A,b,segment):
            row=self.records.get(id(A));cell=None if row is None else row[2]
            if self.conic and isinstance(cell,ConicFreeCell) and not cell.contains(segment.cpu().numpy()).all():return False
            return original(A,b,segment)
        upstream.compute_segment_in_polytope=check
        try:yield
        finally:upstream.compute_segment_in_polytope=original

    def calculate(self,polytopes,x0,xf):
        import clarabel
        from scipy import sparse
        from splatplan.spline_utils import get_qp_matrices
        spline=self.planner.spline_planner;n=len(polytopes);records=[self.records.get(id(A),(A,b,None)) for A,b in polytopes]
        cells=[r[2] for r in records];enabled=self.state['enabled']
        cones_present=enabled and self.conic and any(isinstance(c,ConicFreeCell) for c in cells)
        metric_present=enabled and self.weight>0 and any(c is not None for c in cells)
        if not cones_present and not metric_present:
            self.last=dict(metric_segments=0,conic_segments=0,used_original_qp=True)
            return self.original_calculate(polytopes,x0,xf)
        tick=time.perf_counter();data=spline.time_pts
        args=[[data[k]]*n for k in ['time_pts','d_time_pts','dd_time_pts','ddd_time_pts','dddd_time_pts']]
        A,b,C,d,P=get_qp_matrices(*args,polytopes,x0,xf,spline.device)
        A,b,C,d,P=[v.detach().cpu().numpy().astype(float) for v in [A,b,C,d,P]]
        q=np.zeros(P.shape[0]);degree=spline.spline_deg;k=degree+1;block=3*k;metric_terms=[];soc_rows=[];soc_rhs=[];soc_dims=[]
        for j,cell in enumerate(cells):
            if cell is None:continue
            if enabled and self.weight>0:
                center,Q=self.native[cell.component_id];Pf,qf,constant=free_metric_quadratic(center,Q,degree=degree,weight=self.weight)
                sl=slice(j*block,(j+1)*block);P[sl,sl]+=Pf;q[sl]+=qf;metric_terms.append((j,center,Q,constant,Pf,qf))
            if enabled and self.conic and isinstance(cell,ConicFreeCell):
                M=cell.transform;dim=len(M)
                for i in range(k):
                    mat=sparse.lil_matrix((dim+1,len(q)))
                    for axis in range(3):mat[1:,j*block+axis*k+i]=-M[:,axis,None]
                    soc_rows.append(mat.tocsc());soc_rhs.append(np.r_[1.,-M@cell.center]);soc_dims.append(dim+1)
        matrices=[sparse.csc_matrix(C),sparse.csc_matrix(A)]+soc_rows
        rhs=[d,b]+soc_rhs;cones=[clarabel.ZeroConeT(len(d)),clarabel.NonnegativeConeT(len(b))]+[clarabel.SecondOrderConeT(x) for x in soc_dims]
        settings=clarabel.DefaultSettings();settings.verbose=False
        assembly=time.perf_counter()-tick;start=time.perf_counter()
        solver=clarabel.DefaultSolver(sparse.csc_matrix(P),q,sparse.vstack(matrices,format='csc'),np.concatenate(rhs),cones,settings)
        result=solver.solve();solve=time.perf_counter()-start
        self.last=dict(metric_segments=len(metric_terms),conic_segments=sum(isinstance(c,ConicFreeCell) for c in cells) if cones_present else 0,
            soc_constraints=len(soc_dims),variables=len(q),linear_rows=len(d)+len(b),assembly_s=assembly,solve_s=solve,
            solver_status=str(result.status),solver_iterations=result.iterations,used_original_qp=False,
            free_component_ids=[None if c is None else c.component_id for c in cells],metric_weight=self.weight)
        if str(result.status)!='Solved':spline.coeffs=None;return None,False
        z=np.asarray(result.x);spline.coeffs=z.reshape(n,3,k)
        costs=[];residuals=[]
        for j,center,Q,constant,Pf,qf in metric_terms:
            local=z[j*block:(j+1)*block];costs.append(float(.5*local@Pf@local+qf@local+constant))
        for j,c in enumerate(cells):
            if cones_present and isinstance(c,ConicFreeCell):residuals.extend(np.linalg.norm((spline.coeffs[j].T-c.center)@c.transform.T,axis=1)-1)
        self.last.update(free_cost=sum(costs),cone_residual_max=float(max(residuals)) if residuals else None,
            plane_residual_max=float(np.max(A@z-b)),equality_residual_max=float(np.max(abs(C@z-d))))
        return spline.coeffs,True
