"""Post-hoc metrics, never inputs to a planner or a success oracle.

Bezier derivatives use total normalized duration 1. They are not measured
quadruped dynamics. Conservative speed/acceleration retiming is diagnostic.
"""
import numpy as np
from .free_metric_qp import bernstein_gram
from .pose_spline_contract import bernstein_matrix


def curve_metrics(spans=None,path=None):
    if spans is None:
        p=np.asarray(path,float)[:,:3];length=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())
        return dict(arc_length_m=length,normalized_acceleration_energy=None,normalized_jerk_energy=None,
                    kinematic_retime_s=None,spans=None,curve_class='polyline; corner acceleration undefined')
    spans=np.asarray(spans,float)[:,:,:3];n=len(spans);degree=spans.shape[1]-1;energies={};bounds={}
    for order in [1,2,3]:
        derivatives=spans.copy();factor=1.
        for j in range(order):derivatives=np.diff(derivatives,axis=1);factor*=degree-j
        derivatives*=factor*n**order;d=degree-order
        if d<0:energies[order]=0.;bounds[order]=0.;continue
        G=bernstein_gram(d) if d>0 else np.ones((1,1))
        energies[order]=float(np.einsum('sik,ij,sjk->',derivatives,G,derivatives)/n)
        bounds[order]=float(np.linalg.norm(derivatives,axis=2).max())
    t,w=np.polynomial.legendre.leggauss(64);t=(t+1)/2;w=w/2
    dp=degree*np.diff(spans,axis=1);v=np.einsum('ti,sik->stk',bernstein_matrix(degree-1,t),dp)
    length=float(np.sum(np.linalg.norm(v,axis=2)*w))
    return dict(arc_length_m=length,normalized_velocity_energy=energies[1],normalized_acceleration_energy=energies[2],
        normalized_jerk_energy=energies[3],normalized_speed_bound=bounds[1],normalized_acceleration_bound=bounds[2],
        kinematic_retime_s=max(bounds[1],np.sqrt(bounds[2])),vmax_mps=1.,amax_mps2=1.,spans=n,
        curve_class='Bezier, normalized total duration 1; retiming is a derivative-hull bound, not gait feasibility')


def clearance_samples(spans=None,path=None,spacing_bound=.04):
    """Points and global distance-to-nearest-sample bound along the true curve.

    Unsigned distance to any fixed surface is 1-Lipschitz. Subtract gap from a
    sampled minimum for a conservative continuous SURFACE clearance bound.
    This does not establish solid membership or foot/gait support.
    """
    points=[];gaps=[]
    if spans is not None:
        for cp in np.asarray(spans,float)[:,:,:3]:
            d=len(cp)-1;speed=d*np.linalg.norm(np.diff(cp,axis=0),axis=1).max()
            count=max(33,min(4097,int(np.ceil(speed/spacing_bound))+1))
            points.append(bernstein_matrix(d,np.linspace(0,1,count))@cp);gaps.append(speed/(2*(count-1)))
    else:
        p=np.asarray(path,float)[:,:3]
        for a,b in zip(p[:-1],p[1:]):
            length=np.linalg.norm(b-a);count=max(2,int(np.ceil(length/spacing_bound))+1)
            points.append(a+(b-a)*np.linspace(0,1,count)[:,None]);gaps.append(length/(2*(count-1)))
    return np.vstack(points),float(max(gaps,default=0.))
