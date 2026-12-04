"""Frozen native evidence field and conservative BALL-region bounds.

Matches the current GMMap constant occupied/free cluster readout, not a union of
occupied solids. The certificate bounds this statistical model, NOT physical
collision probability. Invalid components remain unknown, never silently vanish.
No instance labels or language vectors are read. Caller owns map synchronization.
"""
from dataclasses import dataclass
import hashlib
import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class EvidenceBound:
    accepted: bool
    occupancy_upper: float
    evidence_lower: float
    candidate_count: int
    reason: str


class NativeEvidenceField:
    def __init__(self, rows, *, revision, unexplored_evidence=.5,tight_bounds=False):
        if not revision or not np.isfinite(unexplored_evidence) or unexplored_evidence <= 0:
            raise ValueError('revision and positive unexplored evidence required')
        rows = sorted(rows, key=lambda x: int(x['component_id']))
        self.revision = str(revision); self.prior = float(unexplored_evidence)
        self.tight_bounds=bool(tight_bounds)
        self.ids = np.asarray([x['component_id'] for x in rows], np.uint64)
        if len(np.unique(self.ids)) != len(self.ids): raise ValueError('duplicate component ID')
        self.means = np.asarray([x['mean'] for x in rows], float).reshape(-1, 3)
        self.covs = np.asarray([x['covariance'] for x in rows], float).reshape(-1, 3, 3)
        self.lo = np.asarray([x['bounds_min'] for x in rows], float).reshape(-1, 3)
        self.hi = np.asarray([x['bounds_max'] for x in rows], float).reshape(-1, 3)
        self.free = np.asarray([x['is_free'] for x in rows], bool)
        self.weight = np.asarray([x['mixture_weight'] for x in rows], float)
        if not np.isfinite(self.lo).all() or not np.isfinite(self.hi).all() or np.any(self.lo > self.hi):
            raise ValueError('invalid support bounds: cannot localize unknown component')
        n = len(rows); self.inverse = np.zeros((n, 3, 3)); self.scale = np.zeros(n)
        self.whiten_norm = np.zeros(n); self.valid = np.zeros(n, bool)
        self.precision_eigenvalues=np.zeros((n,3)) if tight_bounds else None
        self.eigenvectors=np.zeros((n,3,3)) if tight_bounds else None
        for i in range(n):
            q = self.covs[i]
            if rows[i].get('_native_factor_failed',False):continue
            if (not np.isfinite(q).all() or not np.isfinite(self.means[i]).all()
                    or not np.isfinite(self.weight[i]) or self.weight[i] <= 0 or not np.allclose(q, q.T)):
                continue
            if tight_bounds:eigen,vectors=np.linalg.eigh(q)
            else:eigen=np.linalg.eigvalsh(q)
            if eigen[0] <= 0: continue
            self.inverse[i] = np.linalg.inv(q)
            self.scale[i] = self.weight[i] / np.sqrt(np.linalg.det(q))
            self.whiten_norm[i] = 1 / np.sqrt(eigen[0]); self.valid[i] = True
            if tight_bounds:
                self.precision_eigenvalues[i]=1/eigen;self.eigenvectors[i]=vectors
        # Radius buckets avoid letting one giant support spoil every KD query.
        center = (self.lo + self.hi) / 2
        radius = np.linalg.norm((self.hi - self.lo) / 2, axis=1)
        self.buckets = []
        keys = np.floor(np.log2(np.maximum(radius, 1e-9))).astype(int)
        for key in sorted(set(keys.tolist())):
            ids = np.flatnonzero(keys == key)
            self.buckets.append((ids, cKDTree(center[ids]), float(radius[ids].max())))
        h = hashlib.sha256()
        for a in (self.ids, self.means, self.covs, self.lo, self.hi, self.free, self.weight):
            h.update(a.tobytes())
        if any(row.get('_native_factor_failed',False) for row in rows):
            h.update(b'failed-native-factor');h.update(self.valid.tobytes())
        self.fingerprint = h.hexdigest()

    @classmethod
    def from_native(cls, native, *, revision,tight_bounds=False,use_native_factor=False):
        rows = []
        for occupied in (False, True):
            rows.extend(native.query_components(np.full(3, -1e6, np.float32),
                np.full(3, 1e6, np.float32), occupied))
        if use_native_factor:
            for row in rows:
                if 'covariance_factor_valid' not in row:raise ValueError('native factor API required')
                factor=np.asarray(row['covariance_factor'],float)
                valid=(bool(row['covariance_factor_valid']) and np.isfinite(factor).all()
                       and np.all(np.diag(factor)>0) and np.allclose(factor,np.tril(factor)))
                row['_native_factor_failed']=not valid
                if valid:row['covariance']=factor@factor.T
        return cls(rows, revision=revision,tight_bounds=tight_bounds)

    def candidates(self, center, radius):
        center = np.asarray(center, float)
        if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(radius) or radius < 0:
            raise ValueError('finite ball required')
        groups = [ids[tree.query_ball_point(center, radius + maximum)]
                  for ids, tree, maximum in self.buckets]
        ids = np.sort(np.concatenate(groups)) if groups else np.empty(0, int)
        # Closed support boxes: retain tangencies; conservative at boundaries.
        delta = np.maximum(np.maximum(self.lo[ids] - center, center - self.hi[ids]), 0)
        return ids[np.sum(delta * delta, axis=1) <= radius * radius + 1e-12]

    def point(self, point):
        p = np.asarray(point, float); ids = self.candidates(p, 0.)
        if np.any(~self.valid[ids]): return dict(valid=False, mean=None, variance=None)
        d = p - self.means[ids]
        w = self.scale[ids] * np.exp(-.5 * np.einsum('ni,nij,nj->n', d, self.inverse[ids], d))
        total = self.prior + w.sum(); occupied = w[~self.free[ids]].sum()
        mean = (.5 * self.prior + occupied) / total
        # Native prior variance .25; clusters have variance 0.
        variance = (.5 * self.prior + occupied) / total - mean * mean
        return dict(valid=True, mean=float(mean), variance=float(variance))

    def bound_ball(self, center, radius, *, max_occupancy=.2, min_evidence=1.):
        if not 0 < max_occupancy < .5 or not np.isfinite(min_evidence) or min_evidence < 0:
            raise ValueError('explicit conservative field thresholds required')
        p = np.asarray(center, float); ids = self.candidates(p, radius)
        if np.any(~self.valid[ids]):
            return EvidenceBound(False, 1., 0., len(ids), 'invalid_native_component')
        d = p - self.means[ids]
        norm = np.sqrt(np.maximum(0, np.einsum('ni,nij,nj->n', d, self.inverse[ids], d)))
        extent = radius * self.whiten_norm[ids]
        upper = self.scale[ids] * np.exp(-.5 * np.maximum(0, norm - extent) ** 2)
        lower = self.scale[ids] * np.exp(-.5 * (norm + extent) ** 2)
        inside = np.all((p - radius >= self.lo[ids]) & (p + radius <= self.hi[ids]), axis=1)
        # Cheap certificate first. Tight dual bounds can only improve this
        # bound; evaluating them on already accepted regions wastes most time.
        cheap_lower=lower*inside
        cheap_occ=upper[~self.free[ids]].sum()
        cheap_mu=(.5*self.prior+cheap_occ)/(self.prior+cheap_occ+cheap_lower[self.free[ids]].sum())
        if cheap_mu<max_occupancy and cheap_lower.sum()>=min_evidence:
            return EvidenceBound(True,float(cheap_mu),float(cheap_lower.sum()),len(ids),'bounded_native_field')
        if self.tight_bounds and radius>0 and len(ids):
            coordinates=np.einsum('nji,nj->ni',self.eigenvectors[ids],d)
            qlo,qhi=quadratic_ball_dual_bounds(coordinates,self.precision_eigenvalues[ids],radius)
            upper=np.minimum(upper,self.scale[ids]*np.exp(-.5*qlo))
            lower=np.maximum(lower,self.scale[ids]*np.exp(-.5*qhi))
        # Lower contribution only if the ENTIRE ball stays in R-tree support.
        lower *= inside
        occupied_upper = upper[~self.free[ids]].sum()
        free_lower = lower[self.free[ids]].sum()
        evidence_lower = lower.sum()
        mu = (.5 * self.prior + occupied_upper) / (self.prior + occupied_upper + free_lower)
        ok = bool(mu < max_occupancy and evidence_lower >= min_evidence)
        return EvidenceBound(ok, float(mu), float(evidence_lower), len(ids),
                             'bounded_native_field' if ok else 'risk_or_unknown')

    def certify_ellipsoid(self, center, shape, *, max_depth=10, max_occupancy=.2, min_evidence=1.):
        """Partition a unit-ball bounding cube, conservatively mapped to world balls.

        Discard only cubes provably outside the unit ball. Every remaining cube
        must satisfy the field bound or be split. Unknown at depth cap fails.
        Retains anisotropy instead of replacing every free Gaussian by a sphere.
        """
        from .ellipsoid_constraints import _spd
        center=np.asarray(center,float);q=_spd(shape);root=np.linalg.cholesky(q)
        if center.shape!=(3,) or not np.isfinite(center).all():raise ValueError('finite cell center')
        checks=0;worst=0.
        corners=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
        def visit(lo,hi,depth):
            nonlocal checks,worst
            nearest=np.maximum(np.maximum(lo,-hi),0)
            if nearest@nearest>1:return True
            mid=(lo+hi)/2;half=(hi-lo)/2
            radius=float(np.linalg.norm((corners*half)@root.T,axis=1).max())
            bound=self.bound_ball(center+root@mid,radius,max_occupancy=max_occupancy,min_evidence=min_evidence)
            checks+=1
            if bound.accepted:worst=max(worst,bound.occupancy_upper);return True
            if depth>=max_depth or bound.reason=='invalid_native_component':return False
            axis=int(np.argmax((hi-lo)*np.linalg.norm(root,axis=0)))
            a=hi.copy();a[axis]=mid[axis];b=lo.copy();b[axis]=mid[axis]
            return visit(lo,a,depth+1) and visit(b,hi,depth+1)
        ok=visit(-np.ones(3),np.ones(3),0)
        return dict(certified=bool(ok),checks=checks,occupancy_upper=worst if ok else None,
                    revision=self.revision,field_fingerprint=self.fingerprint,
                    contract='native_field_not_physical_collision',max_occupancy=max_occupancy,
                    min_evidence=min_evidence,max_depth=max_depth)

    def bound_box(self, center, axes, half, *, candidate_ids=None,
                  max_occupancy=.2, min_evidence=1.):
        """Bound a whole oriented box, not its often much larger bounding ball.

        Convex quadratic maxima occur at corners. Minima are bounded by a
        supporting hyperplane at ANY feasible iterate (not an approximate
        primal minimum, which would be unsafe). Partial R-tree support still
        contributes zero lower evidence. Invalid overlapping boxes stay unknown.
        candidate_ids, if provided, must cover this box (internal recursion).
        """
        c=np.asarray(center,float);r=np.asarray(axes,float);h=np.asarray(half,float)
        if (c.shape!=(3,) or r.shape!=(3,3) or h.shape!=(3,) or
            not all(np.isfinite(x).all() for x in (c,r,h)) or np.any(h<0) or
            not np.allclose(r.T@r,np.eye(3),atol=1e-10) or
            not 0<max_occupancy<.5 or min_evidence<0 or not np.isfinite(min_evidence)):
            raise ValueError('finite orthonormal box and valid thresholds required')
        ids=self.candidates(c,float(np.linalg.norm(h))) if candidate_ids is None else np.asarray(candidate_ids,int)
        extent=np.abs(r)@h
        ids=ids[np.all((self.lo[ids]<=c+extent)&(self.hi[ids]>=c-extent),axis=1)]
        if np.any(~self.valid[ids]):return EvidenceBound(False,1.,0.,len(ids),'invalid_native_component')
        d=c-self.means[ids];precision=self.inverse[ids]
        root=r*h[None,:]
        matrix=np.einsum('ji,njk,kl->nil',root,precision,root)
        linear=np.einsum('ji,njk,nk->ni',root,precision,d)
        constant=np.einsum('ni,nij,nj->n',d,precision,d)
        lo,hi=quadratic_box_bounds(matrix,linear,constant)
        upper=self.scale[ids]*np.exp(-.5*lo)
        inside=np.all((c-extent>=self.lo[ids])&(c+extent<=self.hi[ids]),axis=1)
        lower=self.scale[ids]*np.exp(-.5*hi)*inside
        occupied=upper[~self.free[ids]].sum();free=lower[self.free[ids]].sum()
        mu=(.5*self.prior+occupied)/(self.prior+occupied+free)
        accepted=mu<max_occupancy and lower.sum()>=min_evidence
        return EvidenceBound(bool(accepted),float(mu),float(lower.sum()),len(ids),
                             'bounded_native_box' if accepted else 'risk_or_unknown')


def quadratic_box_bounds(matrix,linear,constant,iterations=8):
    """Bounds for u'A u + 2 b'u + c, -1 <= u <= 1, A PSD.

    Coordinate descent only tightens a globally valid tangent lower bound.
    Practical float64 padding, not a formal interval arithmetic proof.
    """
    a=np.asarray(matrix,float);b=np.asarray(linear,float);c=np.asarray(constant,float)
    corners=np.array([[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (-1.,1.)])
    values=np.einsum('ki,nij,kj->nk',corners,a,corners)+2*b@corners.T+c[:,None]
    high=values.max(axis=1) if len(a) else np.empty(0)
    u=np.zeros_like(b);lower=np.zeros(len(a))
    for _ in range(iterations):
        for j in range(3):
            gradient=np.einsum('ni,ni->n',a[:,j,:],u)+b[:,j]
            u[:,j]=np.clip(u[:,j]-gradient/np.maximum(a[:,j,j],1e-300),-1,1)
        au=np.einsum('nij,nj->ni',a,u);gradient=2*(au+b)
        f=np.sum(u*(au+2*b),axis=1)+c
        lower=np.maximum(lower,f-np.sum(gradient*u,axis=1)-np.abs(gradient).sum(axis=1))
    padding=1e-10*(1+np.abs(c)+np.abs(a).sum(axis=(1,2))+2*np.abs(b).sum(axis=1))
    return np.maximum(0,lower-padding),np.maximum(0,high+padding)


def quadratic_ball_dual_bounds(coordinates,precision_eigenvalues,radius,iterations=24):
    """Certified-in-real-arithmetic dual bounds, not extrema from unsafe samples.

    Bound (d+u)' A (d+u), ||u||<=r, in A's eigenbasis. ANY nonnegative
    multiplier gives a valid lower bound; ANY multiplier > lambda_max(A)
    gives an upper bound. Bisection improves tightness, not validity. Roundoff
    padding is practical, not formal IEEE interval arithmetic.
    """
    d=np.asarray(coordinates,float);a=np.asarray(precision_eigenvalues,float)
    if d.ndim!=2 or d.shape[1]!=3 or a.shape!=d.shape or not np.isfinite([d,a]).all() or np.any(a<=0) or not np.isfinite(radius) or radius<=0:
        raise ValueError('positive precision and radius required')
    norm=np.linalg.norm(d,axis=1);square=d*d;low=np.zeros(len(d))
    outside=norm>radius
    if np.any(outside):
        aa=a[outside];ss=square[outside];factor=norm[outside]/radius-1
        ll=np.log(aa.min(1)*factor);hh=np.log(aa.max(1)*factor)
        for _ in range(iterations):
            lm=(ll+hh)/2;lam=np.exp(lm)
            displacement=np.sum(ss*(aa/(aa+lam[:,None]))**2,axis=1)
            greater=displacement>radius**2
            ll=np.where(greater,lm,ll);hh=np.where(greater,hh,lm)
        lam=np.exp((ll+hh)/2)
        term=np.sum(ss*aa/(aa+lam[:,None]),axis=1)
        low[outside]=np.maximum(0,lam*(term-radius**2)-1e-12*lam*(term+radius**2))
    maximum=a.max(1);ad=a*d;adnorm=np.linalg.norm(ad,axis=1)
    # delta=lambda-lambda_max, a strictly positive dual-feasible multiplier.
    dl=np.maximum(maximum*1e-12,np.finfo(float).tiny)
    dh=np.maximum(dl,adnorm/radius)
    ll,hh=np.log(dl),np.log(dh)
    for _ in range(iterations):
        lm=(ll+hh)/2;delta=np.exp(lm)
        denominator=(maximum[:,None]-a)+delta[:,None]
        derivative=np.sum((ad/denominator)**2,axis=1)
        greater=derivative>radius**2
        ll=np.where(greater,lm,ll);hh=np.where(greater,hh,lm)
    delta=np.exp((ll+hh)/2);lam=maximum+delta
    high=np.sum(a*square,axis=1)+lam*radius**2+np.sum(ad**2/((maximum[:,None]-a)+delta[:,None]),axis=1)
    return low,high*(1+1e-12)+1e-12


def certify_native_bezier(field, controls, offsets, shapes, *, max_depth=14,
                          max_occupancy=.2, min_evidence=1.):
    """Continuous swept-body field-bound certificate, not sampled safety.

    It bounds the model mean everywhere in the body, NOT the probability of
    at least one collision or unmodelled physical obstacles.
    """
    from .ellipsoid_constraints import bezier_body_envelope
    controls=np.asarray(controls,float);count=0
    if len(offsets)!=len(shapes) or not len(offsets):raise ValueError('robot parts')
    def visit(cp,depth):
        nonlocal count
        clear=True
        for offset,shape in zip(offsets,shapes):
            c,q=bezier_body_envelope(cp,offset,shape)
            bound=field.bound_ball(c,float(np.sqrt(np.linalg.eigvalsh(q)[-1])),
                max_occupancy=max_occupancy,min_evidence=min_evidence)
            count+=1;clear &= bound.accepted
            if bound.reason=='invalid_native_component':return False
        if clear:return True
        if depth>=max_depth:return False
        levels=[cp]
        while len(levels[-1])>1:levels.append((levels[-1][:-1]+levels[-1][1:])/2)
        return visit(np.array([v[0] for v in levels]),depth+1) and visit(np.array([v[-1] for v in levels[::-1]]),depth+1)
    ok=visit(controls,0)
    return dict(certified=bool(ok),checks=count,revision=field.revision,
        contract='native_field_not_physical_collision',max_occupancy=max_occupancy,min_evidence=min_evidence)
