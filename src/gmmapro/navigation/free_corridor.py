"""Free-cell corridor constraints, derivative-hull timing and local cache.

Cells are certified separately; observed free Gaussians are NOT trusted cells
by default. No obstacle cost can cancel a failed geometric/field certificate.
"""
from dataclasses import dataclass
import hashlib
import numpy as np
from scipy.interpolate import BSpline
from .ellipsoid_constraints import rotation_yaw,bezier_body_envelope


class FreeCorridor:
    def __init__(self, means, shapes, *, contract, revision):
        if contract not in ('bounded_free_cells', 'native_field_certified_cells'):
            raise ValueError('free cell contract must be explicit')
        self.means=np.asarray(means,float).reshape(-1,3)
        self.shapes=np.asarray(shapes,float).reshape(-1,3,3)
        if (len(self.means)!=len(self.shapes) or not len(self.means)
                or not np.isfinite(self.means).all() or not np.isfinite(self.shapes).all()
                or not np.allclose(self.shapes,self.shapes.swapaxes(1,2))
                or np.linalg.eigvalsh(self.shapes).min()<=0 or not revision):
            raise ValueError('finite SPD free cells and revision required')
        self.whiten=np.linalg.inv(np.linalg.cholesky(self.shapes))
        self.contract=contract;self.revision=str(revision)

    def margins(self, pose, offset, shape):
        r,_=rotation_yaw(pose[3]);q=r@shape@r.T
        c=pose[:3]+r@offset
        distance=np.linalg.norm(np.einsum('nij,nj->ni',self.whiten,c-self.means),axis=1)
        extent=np.sqrt(np.linalg.eigvalsh(self.whiten@q@self.whiten.swapaxes(1,2))[:,-1])
        return 1-distance-extent

    def assign(self, poses, offsets, shapes):
        # Stable first-index tie breaking. Assignment remains fixed inside solve.
        return np.array([[int(np.argmax(self.margins(p,o,q)))
                          for o,q in zip(offsets,shapes)] for p in poses])

    def constraints(self, poses, offsets, shapes, assigned, margin=1e-5):
        return np.array([self.margins(p,o,q)[assigned[k,j]]-margin
            for k,p in enumerate(poses) for j,(o,q) in enumerate(zip(offsets,shapes))])

    def swept_constraints(self, bezier_spans, offsets, shapes, assigned, margin=1e-5):
        """Whole-span containment constraints, not collocation-only membership."""
        values=[]
        for k,cp in enumerate(bezier_spans):
            for j,(o,q) in enumerate(zip(offsets,shapes)):
                c,sweep=bezier_body_envelope(cp,o,q);index=assigned[k,j];w=self.whiten[index]
                extent=np.sqrt(np.linalg.eigvalsh(w@sweep@w.T)[-1])
                values.append(1-np.linalg.norm(w@(c-self.means[index]))-extent-margin)
        return np.asarray(values)


def time_parameterize(knots, controls, *, speed, acceleration, yaw_rate, yaw_acceleration,
                      minimum_duration=1e-3):
    """Global time scaling with continuous B-spline derivative hull bounds.

    Kinematic xyz+yaw limits only. Does NOT claim differential-drive feasibility,
    force/torque bounds, zero terminal velocity, or time-optimal control.
    """
    limits=np.asarray([speed,acceleration,yaw_rate,yaw_acceleration,minimum_duration],float)
    if not np.isfinite(limits).all() or np.any(limits<=0):raise ValueError('positive motion limits')
    cp=np.asarray(controls,float);curve=BSpline(knots,cp,3)
    if cp.ndim!=2 or cp.shape[1]!=4 or not np.isfinite(cp).all():raise ValueError('xyz/yaw controls')
    length=float(curve.t[-4]-curve.t[3])
    def hull(derivative):
        c=curve.derivative(derivative)
        # scipy pads derivative c; retain only active basis coefficients.
        a=c.c[:len(c.t)-c.k-1]*length**derivative
        return float(np.linalg.norm(a[:,:3],axis=1).max()),float(np.abs(a[:,3]).max())
    v,w=hull(1);a,alpha=hull(2)
    duration=max(minimum_duration,v/speed,np.sqrt(a/acceleration),w/yaw_rate,np.sqrt(alpha/yaw_acceleration))
    duration*=1+1e-10
    return dict(duration_s=float(duration),speed_upper=v/duration,
        acceleration_upper=a/duration**2,yaw_rate_upper=w/duration,
        yaw_acceleration_upper=alpha/duration**2,continuous_derivative_hulls=True,
        dynamic_model='kinematic xyz+yaw, no nonholonomic or actuator constraints')


@dataclass
class CachedCertificate:
    lower: np.ndarray
    upper: np.ndarray
    value: object


class LocalCertificateCache:
    """Caller supplies conservative swept AABBs and COMPLETE old/new update boxes.

    Insertions matter even if their IDs were absent from an old query. A fusion
    update must cover all source AND result supports. Missing delta => clear all.
    No unsafe dependency-only (existing IDs) invalidation.
    """
    def __init__(self, revision):
        self.revision=str(revision);self.entries={};self.hits=0;self.misses=0

    @staticmethod
    def key(*arrays, contract):
        h=hashlib.sha256(contract.encode())
        for array in arrays:
            a=np.ascontiguousarray(array,dtype=np.float64)
            h.update(str(a.shape).encode());h.update(a.tobytes())
        return h.hexdigest()

    def put(self,key,lower,upper,value):
        lo,hi=np.asarray(lower,float),np.asarray(upper,float)
        if lo.shape!=(3,) or hi.shape!=(3,) or not np.isfinite([lo,hi]).all() or np.any(lo>hi):raise ValueError('swept bounds')
        self.entries[key]=CachedCertificate(lo.copy(),hi.copy(),value)

    def get(self,key,*,revision):
        if str(revision)!=self.revision:raise ValueError('unapplied map revision')
        entry=self.entries.get(key)
        if entry is None:self.misses+=1;return None
        self.hits+=1;return entry.value

    def update(self,revision,changed_bounds=None):
        if str(revision)==self.revision:raise ValueError('new map revision required')
        if changed_bounds is None:
            count=len(self.entries);self.entries.clear()
        else:
            boxes=np.asarray(changed_bounds,float).reshape(-1,2,3)
            if not np.isfinite(boxes).all() or np.any(boxes[:,0]>boxes[:,1]):raise ValueError('change bounds')
            drop=[key for key,entry in self.entries.items()
                  if np.any(np.all(boxes[:,0]<=entry.upper,axis=1)&np.all(boxes[:,1]>=entry.lower,axis=1))]
            count=len(drop)
            for key in drop:del self.entries[key]
        self.revision=str(revision);return count
