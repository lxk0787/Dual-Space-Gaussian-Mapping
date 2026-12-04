"""Pinned FOCI optimizer on common fixed-yaw GMMap tasks.

Not a reproduction of original ANYmal/MA27 scores: single circumsphere body,
common exact endpoints/workspace, MUMPS, common Splat initialization. The
official Warp overlap/Jacobian, B-splines, MINVO bounds and IPOPT core remain.
Free is an optional nonnegative local support penalty, never negative risk.
"""
from pathlib import Path
import sys
import time
import types
import numpy as np
from .ompl_common import AXES
from .certified_free import CertifiedFreeAtlas
from .paper_task_contract import SplatSeedContract

UPSTREAM = Path('/data/external/navigation_references/foci')


def smooth_outside(q):
    z = q-1.
    return .5*(z+np.sqrt(z*z+1e-6))


def fit_controls(path, basis):
    """Least squares with exact spline endpoint equalities; no GT input."""
    delta = np.linalg.norm(np.diff(path, axis=0), axis=1)
    arc = np.r_[0., np.cumsum(delta)]
    if arc[-1] < 1e-9: raise ValueError('degenerate seed')
    target = np.stack([np.interp(np.linspace(0,arc[-1],len(basis)),arc,path[:,i]) for i in range(3)],1)
    ends = basis[[0,-1]]
    H = basis.T@basis+1e-8*np.eye(basis.shape[1])
    K = np.block([[H,ends.T],[ends,np.zeros((2,2))]])
    return np.linalg.solve(K,np.vstack([basis.T@target,path[[0,-1]]]))[:-2]


def adapted_solver_source(source):
    old = '''cons = cas.vertcat(cons, (curve[0,0] - start_pos[0]) ** 2 + (curve[0,1] - start_pos[1]) ** 2 + (curve[0,2] - start_pos[2]) ** 2 + (curve[0,3] - start_pos[3]) ** 2)
    lbg = np.concatenate((lbg, [0]))
    ubg = np.concatenate((ubg, [0.05]))'''
    if source.count(old)!=1: raise ValueError('FOCI source changed: endpoint block')
    source = source.replace(old,'''cons = cas.vertcat(cons, curve[0,:].T-start_pos, curve[-1,:].T-end_pos)
    lbg = np.concatenate((lbg, np.zeros(8)))
    ubg = np.concatenate((ubg, np.zeros(8)))''')
    source = source.replace('"ipopt.linear_solver": "ma27"','"ipopt.linear_solver": "mumps"')
    source = source.replace('"ipopt.print_level": 5','"ipopt.print_level": 0')
    source = source.replace('"ipopt.constr_viol_tol": 1e-2','"ipopt.constr_viol_tol": 1e-6')
    needle = 'cost =  w_0 *jerk_cost + w_1 * obstacle_cost + w_2 * goal_cost'
    if source.count(needle)!=1: raise ValueError('FOCI source changed: objective')
    source = source.replace(needle,needle+'''
    # Native-free penalty cannot cancel occupied overlap cost. No semantics.
    for idx, mean, inverse in FREE_GUIDES:
        diff = curve[idx,:3].T-cas.DM(mean)
        q = cas.mtimes([diff.T,cas.DM(inverse),diff])
        z = q-1.
        cost += FREE_WEIGHT * .5*(z+cas.sqrt(z*z+1e-6))/num_samples
''')
    return source


class FociGmmapPlanner:
    def __init__(self, method, means, covs, free, lo, hi, log, *, ground_initializer=None, ground_z=None):
        import torch
        import casadi as cas
        from .splatnav_comparison import UPSTREAM as SPLAT, gsplat
        sys.path.insert(0,str(SPLAT)); sys.path.insert(0,str(UPSTREAM))
        from initialization.grid_utils import GSplatVoxel
        from foci.splines.bsplines import spline_eval
        torch.set_num_threads(2)
        self.method, self.means, self.covs = method, means, covs
        self.ground_initializer,self.ground_z=ground_initializer,ground_z
        self.lo, self.hi, self.log = lo, hi, log
        self.free = free; self.spline_eval = spline_eval
        self.radius = float(max(AXES)); self.ncontrols = 10; self.nsamples = 40
        tensor = lambda x: torch.as_tensor(x,dtype=torch.float32)
        old_sync = torch.cuda.synchronize
        try:
            torch.cuda.synchronize = lambda *a,**kw: None
            self.grid = None if ground_initializer is not None else GSplatVoxel(gsplat(means,covs),tensor(lo),tensor(hi),64,self.radius,torch.device('cpu'))
        finally: torch.cuda.synchronize = old_sync
        self.atlas = None
        if method != 'foci_common':
            self.atlas = CertifiedFreeAtlas(means,covs,free[0],free[1],lo,hi,
                radius=self.radius,component_ids=free[2],proposal_sigma=3.)
            if self.grid is not None:
                blocked = self.atlas.clear_certified_voxels(self.grid.grid_centers.numpy(),
                    self.grid.non_navigable_grid.numpy(),self.grid.cell_sizes.numpy())
                self.grid.non_navigable_grid = torch.as_tensor(blocked)
        self.route = SplatSeedContract(self.grid) if self.grid is not None else lambda a,b:ground_initializer.route(a.numpy(),b.numpy())
        source = (UPSTREAM/'foci/optim/solvers.py').read_text()
        module = types.ModuleType('foci_common_contract')
        module.FREE_GUIDES=[]; module.FREE_WEIGHT=1.;module.FREE_HULLS=[];module.ROUTE_DURATION=10.
        source=adapted_solver_source(source)
        if ground_initializer is not None:
            source=source.replace('T = cas.norm_2(end_pos - start_pos)/vmax','T = cas.DM(ROUTE_DURATION)')
            needle='    collision_points = kinematics_functor(curve.T).T'
            assert source.count(needle)==1
            source=source.replace(needle,'''    # Every MINVO vertex of a certified span must stay in one safe cell.
    for span, A, b in FREE_HULLS:
        residual = cas.mtimes(cas.DM(A), pos_hulls[span][:,:3].T) - cas.repmat(cas.DM(b),1,4)
        cons = cas.vertcat(cons, cas.vec(residual))
        lbg = np.concatenate((lbg, np.full(A.shape[0]*4,-np.inf)))
        ubg = np.concatenate((ubg, np.zeros(A.shape[0]*4)))
''' + needle)
        exec(compile(source,'FOCI[common-task-MUMPS]', 'exec'),module.__dict__)
        self.module = module
        pose = cas.MX.sym('common_pose',4)
        self.kinematics = cas.Function('common_body',[pose],[pose[:3]])
        q = covs + self.radius**2*np.eye(3)
        self.det, self.inverse = np.linalg.det(q), np.linalg.inv(q)
        self.basis = np.asarray(spline_eval(np.eye(self.ncontrols), self.nsamples))
        self.solver_args = (self.ncontrols,means,self.det,self.inverse,self.kinematics)
        self.solver_kwargs = dict(num_samples=self.nsamples,num_body_parts=1,
            x_range=(lo[0],hi[0]),y_range=(lo[1],hi[1]),z_range=(lo[2],hi[2]))
        if ground_z is not None:
            self.lo=np.array(lo,copy=True);self.hi=np.array(hi,copy=True)
            self.lo[2]=ground_z-1e-6;self.hi[2]=ground_z+1e-6
            self.solver_kwargs['z_range']=(ground_z-1e-6,ground_z+1e-6)
        self.solver, self.lbg, self.ubg, self.callback = module.create_solver(*self.solver_args,**self.solver_kwargs)
        log['adaptations']=['FOCI official Warp overlap/Jacobian + B-spline/MINVO/IPOPT core',
            'MA27 -> MUMPS; single circumsphere body; fixed yaw; exact endpoint and workspace common contract',
            'common Splat 64^3 initializer and constrained linear spline fit instead of original means-A* fit',
            'occupied covariances are common 2sigma geometry; overlap remains soft cost, not probability']
        log['free_field_weight']=1.; log['free_atlas']=self.atlas.statistics() if self.atlas else None
        log['baseline']='FOCI common-task adaptation, NOT official ANYmal or MA27 timing'

    def query(self,start,goal):
        import torch
        tick=time.perf_counter(); a,b=start[:3],goal[:3]
        if self.ground_initializer is not None:
            self.ground_initializer.atlas=self.atlas
            try:route=self.ground_initializer.route(a,b)
            finally:self.ground_initializer.atlas=None
        elif self.atlas and self.atlas.containing_segment(a,b):
            route=np.stack([a,b])
        else:
            route=self.route(torch.tensor(a,dtype=torch.float32),torch.tensor(b,dtype=torch.float32))
            if self.atlas: route=self.atlas.shortcut_path(route)
        controls=fit_controls(route,self.basis)
        initial=np.c_[controls,np.zeros(len(controls))]
        seed_time=time.perf_counter()-tick; guides=[]; compile_time=0.
        if self.method in ('foci_free_field','foci_free_hull'):
            curve=self.basis@controls
            id_to_index={int(x):i for i,x in enumerate(self.free[2])}
            for i,p in enumerate(curve):
                c=self.atlas.containing_segment(p,p)
                if c is not None:
                    j=id_to_index[c.component_id]
                    # 3sigma native support is an attraction region, not permission.
                    guides.append((i,self.free[0][j],np.linalg.inv(9*self.free[1][j])))
            self.module.FREE_GUIDES=guides
            if self.ground_initializer is None:
                t=time.perf_counter()
                self.solver,self.lbg,self.ubg,self.callback=self.module.create_solver(*self.solver_args,**self.solver_kwargs)
                compile_time=time.perf_counter()-t
        if self.ground_initializer is not None:
            from foci.splines.bsplines import get_minvo_hulls
            self.module.ROUTE_DURATION=max(2.,2*np.linalg.norm(np.diff(route,axis=0),axis=1).sum())
            self.module.FREE_HULLS=[]
            if self.method=='foci_free_hull':
                for span,hull in enumerate(get_minvo_hulls(initial)):
                    for cell in self.atlas.cells:
                        if cell.contains(np.asarray(hull)[:,:3],margin=1e-5).all():
                            self.module.FREE_HULLS.append((span,cell.A,cell.b));break
            t=time.perf_counter()
            self.solver,self.lbg,self.ubg,self.callback=self.module.create_solver(*self.solver_args,**self.solver_kwargs)
            compile_time+=time.perf_counter()-t
        low=np.r_[np.tile(self.lo,self.ncontrols).reshape(self.ncontrols,3).T.ravel(),np.zeros(self.ncontrols)]
        high=np.r_[np.tile(self.hi,self.ncontrols).reshape(self.ncontrols,3).T.ravel(),np.zeros(self.ncontrols)]
        t=time.perf_counter()
        sol=self.solver(x0=initial.T.ravel(),p=np.r_[a,0.,b,0.],lbg=self.lbg,ubg=self.ubg,lbx=low,ubx=high)
        solve_time=time.perf_counter()-t; stats=self.solver.stats()
        control=np.array(sol['x']).reshape(4,self.ncontrols).T
        path=np.asarray(self.spline_eval(control,401))
        # Includes compilation in query, no free preprocessing hidden.
        return path,dict(solver_success=bool(stats.get('success',False)),
            solver_status=stats.get('return_status'),iterations=int(stats.get('iter_count',-1)),
            times_astar=seed_time,times_opt=solve_time,solver_compile_s=compile_time,
            free_guides=len(guides),certified_minvo_spans=len(self.module.FREE_HULLS),
            ground_duration=self.module.ROUTE_DURATION if self.ground_initializer is not None else None,controls=control.tolist(),
            initial_route=route.tolist(),free_atlas=self.atlas.statistics() if self.atlas else None)
