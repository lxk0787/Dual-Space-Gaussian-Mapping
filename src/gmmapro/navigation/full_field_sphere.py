"""Sphere planning against the COMPLETE native occupied/free posterior field.

Unknown space fails closed. Native free ellipsoids only cache certificates of
the same field. No occupied-solid union or GT mesh is used for planning.
"""
import time
import numpy as np
from .se3_body import EllipsoidBody
from .pose_spline_contract import WorkspacePoseDomain,split_controls
from .native_roadmap import VerifiedEllipsoidCells

class SphereDomain(WorkspacePoseDomain):
    def sample(self,rng,rotate=False):
        return np.r_[rng.uniform(self.lo+self.body.reach,self.hi-self.body.reach),[0,0,0,1]]

def make_domain(radius,packet):
    body=EllipsoidBody([radius]*3);lo=packet['bounds']['lo'];hi=packet['bounds']['hi']
    if packet.get('support_regions'):
        from .stair_domain import StairSupportDomain
        return StairSupportDomain(body,lo,hi,packet['support_regions'])
    return SphereDomain(body,lo,hi)

def native_cells(field,*,radius,cap=128):
    """Deterministic, task-independent proposals from native free components."""
    ids=np.flatnonzero(field.free&field.valid)
    ids=ids[np.argsort(field.ids[ids],kind='stable')]
    if len(ids)>cap:ids=ids[np.linspace(0,len(ids)-1,cap,dtype=int)]
    centers=[];shapes=[];components=[];records=[];tick=time.perf_counter()
    for i in ids:
        attempts=[]
        for scale in [3.,1.5,.75,.375]:
            q=field.covs[i]*scale**2
            if np.sqrt(np.linalg.eigvalsh(q)[0])<=radius:break
            certificate=field.certify_ellipsoid(field.means[i],q,max_depth=8)
            attempts.append(dict(scale=scale,**certificate))
            if certificate['certified']:
                centers.append(field.means[i]);shapes.append(q);components.append(field.ids[i]);break
        records.append(dict(component_id=int(field.ids[i]),attempts=attempts))
    cells=VerifiedEllipsoidCells(centers,shapes,components);cells.field_fingerprint=field.fingerprint
    return cells,dict(build_s=time.perf_counter()-tick,proposals=len(ids),certified=len(centers),records=records,
        bytes=cells.means.nbytes+cells.shapes.nbytes+cells.component_ids.nbytes+cells.inverse.nbytes+cells.minimum_axis.nbytes)

def certify_capsule(field,a,b,radius,*,max_depth=18):
    """Bound the entire swept ball by a capsule-clipped oriented box tree.

    Unlike recursively covering a long edge with overlapping inflated balls,
    each spatial subregion is visited once. Boxes provably outside the capsule
    are discarded; every other box must pass the FULL field bound. A failed
    certificate never licenses collision or unknown space.
    """
    a,b=np.asarray(a,float)[:3],np.asarray(b,float)[:3]
    if radius<=0 or not np.isfinite(np.r_[a,b,radius]).all():raise ValueError('finite capsule')
    vector=b-a;length=float(np.linalg.norm(vector));axis=vector/length if length>1e-12 else np.array([1.,0.,0.])
    reference=np.eye(3)[int(np.argmin(abs(axis)))];u=np.cross(axis,reference);u/=np.linalg.norm(u)
    axes=np.stack([axis,u,np.cross(axis,u)],axis=1);origin=(a+b)/2
    half=np.array([length/2+radius,radius,radius]);stack=[(-half,half,0)];checks=0
    while stack:
        low,high,depth=stack.pop();near=np.maximum(np.maximum(low,-high),0)
        radial=np.r_[max(0.,near[0]-length/2),near[1:]]
        if radial@radial>radius**2+1e-14:continue
        middle=(low+high)/2;point=origin+axes@middle
        bound=field.bound_box(point,axes,(high-low)/2);checks+=1
        if bound.accepted:continue
        if bound.reason=='invalid_native_component':return dict(certified=False,field_calls=checks,reason=bound.reason)
        d=np.r_[max(0.,abs(middle[0])-length/2),middle[1:]]
        if d@d<=radius**2:
            value=field.point(point)
            if not value['valid'] or value['mean']>=.2:return dict(certified=False,field_calls=checks,reason='unsafe_capsule_witness')
        if depth>=max_depth:return dict(certified=False,field_calls=checks,reason='capsule_depth_limit')
        k=int(np.argmax(high-low));left=high.copy();left[k]=middle[k];right=low.copy();right[k]=middle[k]
        stack.extend([(right,high,depth+1),(low,left,depth+1)])
    return dict(certified=True,field_calls=checks,reason='continuous_native_capsule')

class FieldSphereCollision:
    def __init__(self,field,radius,cells=None):
        if radius<=0 or not np.isfinite(radius):raise ValueError('positive radius')
        if cells is not None and cells.field_fingerprint!=field.fingerprint:raise ValueError('stale field certificate')
        self.field=field;self.radius=radius;self.cells=cells;self.body=EllipsoidBody([radius]*3)
        self.calls=self.field_calls=self.cell_hits=0

    def __call__(self,a,b=None):
        a=np.asarray(a)[:3];b=a if b is None else np.asarray(b)[:3];self.calls+=1
        if self.cells is not None and self.cells.covers(a,b,self.radius):
            self.cell_hits+=1;return True
        result=certify_capsule(self.field,a,b,self.radius)
        self.field_calls+=result['field_calls']
        return result['certified']

    def certify_spans(self,spans,max_depth=12):
        checks=0
        def visit(cp,depth):
            nonlocal checks
            center=(cp.min(0)+cp.max(0))/2;half=(cp.max(0)-cp.min(0))/2+self.radius
            bound=self.field.bound_box(center,np.eye(3),half);checks+=1
            if bound.accepted:return True
            # A fixed r-expanded axis box never shrinks to the sphere. Close to
            # boundaries, certify its true ball envelope instead of requiring
            # physically unnecessary cube corners to remain free forever.
            rho=float(np.linalg.norm(cp-center,axis=1).max())
            if rho<self.radius/2:
                ball=certify_capsule(self.field,center,center,self.radius+rho);checks+=ball['field_calls']
                if ball['certified']:return True
            if depth>=max_depth or bound.reason=='invalid_native_component':return False
            left,right=split_controls(cp)
            return visit(left,depth+1) and visit(right,depth+1)
        valid=all(visit(np.asarray(cp)[:,:3],0) for cp in spans)
        return dict(valid=valid,checks=checks,contract='continuous full occupied/free posterior bound, not physical collision probability')

def field_corridors(path,collision,domain,*,padding=.015,max_depth=10):
    """Oriented center boxes enclosed by FULL-field certified swept balls.

    Every point in the center box lies within sqrt(3)*padding of its segment.
    Certifying the segment capsule of radius r+sqrt(3)*padding therefore proves
    whole-body safety for every Bezier curve whose controls lie in this box.
    Unlike a single componentwise field lower bound, spatial capsule partition
    permits different free components to cover different parts of the region.
    """
    path=np.asarray(path);regions=None
    if hasattr(domain,'split_support_route'):path,regions=domain.split_support_route(path)
    corridors=[];checks=0
    def visit(a,b,region,depth):
        nonlocal checks
        vector=b[:3]-a[:3];length=np.linalg.norm(vector);direction=vector/length if length>1e-12 else np.array([1.,0.,0.])
        u=np.cross(direction,np.eye(3)[int(np.argmin(abs(direction)))]);u/=np.linalg.norm(u)
        axes=np.stack([direction,u,np.cross(direction,u)]);center=(a[:3]+b[:3])/2
        half=np.array([length/2+padding,padding,padding]);A=np.vstack([axes,-axes]);B=np.r_[half+axes@center,half-axes@center]
        radius=collision.radius+np.sqrt(3)*padding
        if collision.cells is not None and collision.cells.covers(a[:3],b[:3],radius):
            certified=True;collision.cell_hits+=1
        else:
            bound=certify_capsule(collision.field,a[:3],b[:3],radius);checks+=bound['field_calls'];certified=bound['certified']
        if certified:
            A=np.vstack([A,np.eye(3),-np.eye(3)]);B=np.r_[B,domain.hi-collision.radius,-domain.lo-collision.radius]
            if region is not None:A=np.vstack([A,region[0]]);B=np.r_[B,region[1]]
            corridors.append((A,B));return
        if depth>=max_depth:raise ValueError('uncertified full-field corridor')
        mid=(a+b)/2;visit(a,mid,region,depth+1);visit(mid,b,region,depth+1)
    for i,(a,b) in enumerate(zip(path[:-1],path[1:])):visit(a,b,None if regions is None else regions[i],0)
    return corridors,dict(field_box_checks=checks,corridors=len(corridors))
