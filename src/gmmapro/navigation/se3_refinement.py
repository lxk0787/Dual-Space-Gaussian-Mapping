"""FOCI-inspired pose refinement, NOT the official FOCI solver.

Exact SO(3)-dependent Gaussian convolution gradients, and Splat-style support
planes with rotating ellipsoid support. Certified native-free cells supply
additional local hard constraints. Every accepted result must also pass a
continuous swept-body verifier; pointwise optimizer feasibility is insufficient.
"""
import time
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from .se3_body import pose,skew
from .ellipsoid_constraints import optimized_contact


def left_jacobian(w):
    w=np.asarray(w,float);theta=np.linalg.norm(w);W=skew(w)
    if theta<1e-6:return np.eye(3)+.5*W+W@W/6
    return np.eye(3)+(1-np.cos(theta))/theta**2*W+(theta-np.sin(theta))/theta**3*(W@W)


def refine_se3(path,collision,domain,*,use_free=True,translation_trust=.08,
               rotation_trust=.2,overlap_weight=.001,maxiter=20):
    """Trust-region refinement of interior poses, preserving exact endpoints.

    Separation planes are immutable and valid for every candidate orientation.
    An unsuccessful/uncertified optimization returns the input path explicitly.
    The rotation variables are full three-vector left Lie increments, not yaw.
    """
    base=np.asarray([pose(p) for p in path]);body=collision.body;n=len(base)-2
    if n<=0:return base,dict(accepted=False,reason='no_interior_pose',free_cells=0)
    tick=time.perf_counter();planes=[];local=[];free_count=0
    for p in base[1:-1]:
        reach=body.reach+np.sqrt(3)*translation_trust
        ids=np.flatnonzero(np.all(collision.upper>=p[:3]-reach,1)&np.all(collision.lower<=p[:3]+reach,1))
        normals=[];offsets=[]
        for i in ids:
            result=optimized_contact(p[:3]-collision.means[i],body.shape(p),collision.shapes[i])
            v=-result['translation_gradient'];v/=max(np.linalg.norm(v),1e-30)
            normals.append(v);offsets.append(v@collision.means[i]-np.sqrt(v@collision.shapes[i]@v)-1e-7)
        if use_free and collision.atlas is not None:
            atlas=collision.atlas
            for j in sorted(atlas.tree.query_ball_point(p[:3],atlas.max_radius)):
                cell=atlas.cells[j]
                if np.all(body.plane_constraints(p,cell.A,cell.b)[0]<-1e-7):
                    normals.extend(cell.A);offsets.extend(cell.b);free_count+=1;break
        planes.append((np.asarray(normals).reshape(-1,3),np.asarray(offsets)))
        # Constant near-field set for the differentiable soft objective.
        local.append(ids)
    def unpack(x):
        x=x.reshape(n,6);out=base.copy()
        out[1:-1,:3]+=x[:,:3]
        for i in range(n):out[i+1,3:]=(Rotation.from_rotvec(x[i,3:])*Rotation.from_quat(base[i+1,3:])).as_quat()
        return out
    def objective(x):
        values=x.reshape(n,6);p=unpack(x);delta=np.diff(p[:,:3],axis=0)
        cost=float(np.sum(delta*delta)+.05*np.sum(values[:,3:]**2))
        grad=np.zeros((n,6));grad[:,:3]=2*(delta[:-1]-delta[1:]);grad[:,3:]=.1*values[:,3:]
        for i,ids in enumerate(local):
            val,jac=body.overlap(p[i+1],collision.means[ids],collision.shapes[ids])
            cost+=overlap_weight*val;grad[i,:3]+=overlap_weight*jac[:3]
            grad[i,3:]+=overlap_weight*(jac[3:]@left_jacobian(values[i,3:]))
        return cost,grad.ravel()
    def constraint(x):
        values=x.reshape(n,6);p=unpack(x);rows=[];jac=[]
        for i,(A,b) in enumerate(planes):
            val,J=body.plane_constraints(p[i+1],A,b) if len(A) else (np.empty(0),np.empty((0,6)))
            if len(A):
                block=np.zeros((len(A),n*6));J[:,3:]=J[:,3:]@left_jacobian(values[i,3:]);block[:,6*i:6*i+6]=-J
                rows.extend(-val);jac.extend(block)
            if hasattr(domain,'max_tilt'):
                R=Rotation.from_quat(p[i+1,3:]).as_matrix();z=R[:,2]
                rows.append(R[2,2]-np.cos(domain.max_tilt))
                block=np.zeros(n*6)
                block[6*i+3:6*i+6]=np.array([(skew(np.eye(3)[k])@z)[2] for k in range(3)])@left_jacobian(values[i,3:])
                jac.append(block)
        return np.asarray(rows),np.asarray(jac).reshape(-1,n*6)
    bounds=[]
    for _ in range(n):
        bounds.extend([(-translation_trust,translation_trust)]*2+([(0,0)] if hasattr(domain,'support') else [(-translation_trust,translation_trust)])+ [(-rotation_trust,rotation_trust)]*3)
    constraints=[]
    if len(constraint(np.zeros(n*6))[0]):constraints=[dict(type='ineq',fun=lambda x:constraint(x)[0],jac=lambda x:constraint(x)[1])]
    fit=minimize(objective,np.zeros(n*6),jac=True,bounds=bounds,constraints=constraints,method='SLSQP',options={'maxiter':maxiter,'ftol':1e-7})
    candidate=unpack(fit.x);safe=bool(fit.success)
    safe=safe and all(domain.segment(a,b) and collision(a,b) for a,b in zip(candidate[:-1],candidate[1:]))
    improved=objective(fit.x)[0]<=objective(np.zeros(n*6))[0]+1e-8
    return (candidate if safe and improved else base),dict(accepted=bool(safe and improved),solver_success=bool(fit.success),
        reason=str(fit.message),free_cells=free_count,iterations=int(fit.nit),refinement_s=time.perf_counter()-tick,
        objective_before=objective(np.zeros(n*6))[0],objective_after=objective(fit.x)[0],
        continuous_certificate=bool(safe),fallback=not bool(safe and improved))
