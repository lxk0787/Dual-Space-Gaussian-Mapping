"""CPU integration prototype: cubic xyz/yaw spline, overlap + hard geometry.

Not FOCI/acados official reproduction or a real-time controller. Uses independent
equations, SciPy SLSQP and outer-updated gamma. No native-map support is silently
converted to physical obstacles. Bounded-solid input contract is explicit.
"""
from dataclasses import dataclass
import time
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from .ellipsoid_constraints import pose_contact,pose_overlap,certify_bezier
from .free_corridor import time_parameterize


@dataclass
class PoseSplineResult:
    controls: np.ndarray
    samples: np.ndarray
    accepted: bool
    diagnostics: dict


def refine_pose_spline(initial_controls,offsets,body_shapes,obstacle_means,obstacle_shapes,
                       *,geometry_contract,height=None,hard_constraints=True,overlap_weight=.03,
                       outer_iterations=3,max_iterations=100,num_samples=25,
                       refinement_rounds=3,free_corridor=None,motion_limits=None):
    if geometry_contract!='bounded_solids':
        raise ValueError('native evidence-to-risk adapter is not implemented; do not treat statistical support as a solid')
    tick=time.perf_counter();cp=np.asarray(initial_controls,float).copy();n=len(cp)
    if cp.shape!=(n,4) or n<4 or not np.isfinite(cp).all():raise ValueError('cubic xyz/yaw controls')
    if height is not None and not np.allclose(cp[:,2],height):raise ValueError('initial controls violate fixed height')
    offsets=np.asarray(offsets,float).reshape(-1,3);shapes=np.asarray(body_shapes,float).reshape(-1,3,3)
    centers=np.asarray(obstacle_means,float).reshape(-1,3);obstacles=np.asarray(obstacle_shapes,float).reshape(-1,3,3)
    knots=np.r_[np.zeros(4),np.arange(1,n-3),np.full(4,n-3)]
    basis=BSpline(knots,np.eye(n),3);ts=np.linspace(0,n-3,num_samples);b=basis(ts);db=basis(ts,nu=1);ddb=basis(ts,nu=2)
    # Keep subspans within individual polynomial knots so Hermite->Bezier is
    # exact. Uniform collocation intervals can otherwise straddle a B-spline knot.
    corridor_ts=np.unique(np.r_[ts,np.arange(n-2)])
    cl,cr=corridor_ts[:-1],corridor_ts[1:];ch=(cr-cl)[:,None]
    bl,br=basis(cl),basis(cr)
    corridor_basis=np.stack([bl,bl+ch/3*basis(cl,nu=1),br-ch/3*basis(cr,nu=1),br],axis=1)
    # Fixed exact endpoint poses; no goal-cost/start-tolerance shortcuts.
    dims=np.array([0,1,3] if height is not None else [0,1,2,3])
    variables=np.array([i*4+j for i in range(1,n-1) for j in dims])
    reference=cp.copy();history=[]
    def unpack(x):
        values=cp.ravel().copy();values[variables]=x;return values.reshape(n,4)
    def objective(x):
        control=unpack(x);poses=b@control;v=db@control;acc=ddb@control
        # Smoothness in spline parameter, NOT a claim of speed/acceleration bounds.
        # Normalize quadrature so refinement does not arbitrarily change the
        # smoothness/overlap trade-off by adding evaluation points.
        scale=25./num_samples
        value=scale*(.03*np.sum(v*v)+.15*np.sum(acc*acc))+.001*np.sum((control-reference)**2)
        grad=scale*(.06*db.T@v+.3*ddb.T@acc)+.002*(control-reference)
        for k,pose in enumerate(poses):
            for offset,shape in zip(offsets,shapes):
                f,g=pose_overlap(pose,offset,shape,centers,obstacles)
                value+=overlap_weight*f/num_samples
                grad+=overlap_weight/num_samples*b[k,:,None]*g
        return value,grad.ravel()[variables]
    for outer in range(outer_iterations):
        poses=b@cp
        assigned=None if free_corridor is None else free_corridor.assign(basis((cl+cr)/2)@cp,offsets,shapes)
        gamma=np.array([pose_contact(p,o,q,c,s)[2] for p in poses for o,q in zip(offsets,shapes) for c,s in zip(centers,obstacles)])
        def inequalities(x):
            control=unpack(x);poses=b@control;values=[];jac=[];index=0
            for k,pose in enumerate(poses):
                for offset,shape in zip(offsets,shapes):
                    for center,obstacle in zip(centers,obstacles):
                        f,g,_=pose_contact(pose,offset,shape,center,obstacle,gamma[index]);index+=1
                        values.append(f-1.002)
                        jac.append((b[k,:,None]*g).ravel()[variables])
            return np.asarray(values),np.asarray(jac).reshape(len(values),len(variables))
        constraints=[]
        if hard_constraints and len(gamma):constraints=[dict(type='ineq',fun=lambda x:inequalities(x)[0],jac=lambda x:inequalities(x)[1])]
        if free_corridor is not None:
            # Spectral-radius cell containment: numerical Jacobian in this CPU
            # prototype, but final acceptance is continuous and independent.
            constraints.append(dict(type='ineq',fun=lambda x:free_corridor.swept_constraints(
                corridor_basis@unpack(x),offsets,shapes,assigned)))
        result=minimize(lambda x:objective(x),cp.ravel()[variables],jac=True,method='SLSQP',constraints=constraints,
            options={'maxiter':max_iterations,'ftol':1e-8})
        cp=unpack(result.x)
        history.append(dict(outer=outer,solver_success=bool(result.success),message=str(result.message),iterations=int(result.nit),objective=float(result.fun)))
    curve=BSpline(knots,cp,3);certificates=[]
    for lower,upper in zip(np.arange(n-3),np.arange(1,n-2)):
        p0=curve(lower);p3=curve(upper);h=upper-lower
        bezier=np.array([p0,p0+h/3*curve(lower,nu=1),p3-h/3*curve(upper,nu=1),p3])
        cert=certify_bezier(bezier,offsets,shapes,centers,obstacles,
            require_free=free_corridor is not None,
            free_means=None if free_corridor is None else free_corridor.means,
            free_shapes=None if free_corridor is None else free_corridor.shapes)
        certificates.append(dict(certified=cert.certified,reason=cert.reason,subdivisions=cert.subdivisions))
    accepted=all(c['certified'] for c in certificates) and all(np.isfinite(cp.ravel()))
    samples=curve(np.linspace(0,n-3,201))
    elapsed=time.perf_counter()-tick
    if hard_constraints and not accepted and refinement_rounds>0:
        refined=refine_pose_spline(cp,offsets,shapes,centers,obstacles,height=height,
            geometry_contract=geometry_contract,
            hard_constraints=True,overlap_weight=overlap_weight,outer_iterations=outer_iterations,
            max_iterations=max_iterations,num_samples=2*num_samples-1,refinement_rounds=refinement_rounds-1,
            free_corridor=free_corridor,motion_limits=motion_limits)
        refined.diagnostics['total_s']+=elapsed
        refined.diagnostics.setdefault('failed_coarser_grids',[]).insert(0,dict(num_samples=num_samples,
            certificates=certificates,history=history,elapsed_s=elapsed))
        return refined
    timing=None if motion_limits is None else time_parameterize(knots,cp,**motion_limits)
    return PoseSplineResult(cp,samples,accepted,dict(history=history,certificates=certificates,
        total_s=time.perf_counter()-tick,num_samples=num_samples,known_free_checked=free_corridor is not None,
        free_contract=None if free_corridor is None else free_corridor.contract,
        time_parameterization=timing,dynamics_checked=False,kinematic_limits_checked=timing is not None,
        path_length_sampled=float(np.linalg.norm(np.diff(samples[:,:3],axis=0),axis=1).sum()),
        endpoint_error=float(np.linalg.norm(samples[[0,-1]]-reference[[0,-1]])),
        model='bounded solids, cubic xyz/unwrapped-yaw, parameter-domain smoothness only'))
