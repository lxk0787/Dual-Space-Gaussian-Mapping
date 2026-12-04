"""Explicit, bounded nominal stepping between measured RGB-D tread cells.

These prisms describe BODY-center support during a small step, not a stair
detector or a contact/dynamics certificate. Occupied collision tests are NOT
disabled for floors/risers. No interpolation between arbitrary floor levels.
"""
from dataclasses import dataclass,asdict
import numpy as np
from scipy.spatial import cKDTree
from .ground_surface import SurfaceDomain,SurfaceRoadmap
from gmmapro.navigation.se3_body import interpolate


def transition_roi(profile):
    """Existing annotated exit/entry windows; never derived from task success."""
    from .odometry import camera_extrinsic
    invE=np.linalg.inv(camera_extrinsic(profile['source']))
    points=np.array([(np.asarray(r['world_from_camera'])@invE)[:3,3]
        for d in profile['profiles'].values() for r in d['frames']
        if 165<=r['elapsed_s']<=200 or 765<=r['elapsed_s']<=805])
    if not len(points):raise ValueError('No measured poses in annotated doorway windows')
    return np.array([points.min(0)-[1.,1.,.6],points.max(0)+[1.,1.,.6]])


def inward_float32_planes(A,b,lo,hi):
    """Quantized halfspaces remain a SUBSET over the declared workspace.

    Ahat*x <= bhat implies A*x <= b: bhat is rounded down after subtracting
    a bound for (A-Ahat)*x. Only support-plane serialization is affected;
    obstacles, body size, physical support widths and rises do not change.
    """
    A,b=np.asarray(A,float),np.asarray(b,float)
    Ah=A.astype(np.float32);magnitude=np.maximum(abs(np.asarray(lo)),abs(np.asarray(hi)))
    error=abs(A-Ah.astype(float))@magnitude
    desired=b-error-1e-7
    bh=desired.astype(np.float32)
    bh=np.where(bh.astype(float)>desired,np.nextafter(bh,np.float32(-np.inf)),bh)
    return Ah,bh


@dataclass(frozen=True)
class StepPolicy:
    minimum_rise_m: float=.035
    maximum_rise_m: float=.23
    minimum_run_m: float=.18
    maximum_run_m: float=.45
    maximum_slope_deg: float=35.
    lateral_half_width_m: float=.08
    endpoint_extension_m: float=.02
    minimum_views: int=2

    def __post_init__(self):
        values=np.array([self.minimum_rise_m,self.maximum_rise_m,self.minimum_run_m,
            self.maximum_run_m,self.maximum_slope_deg,self.lateral_half_width_m,self.endpoint_extension_m])
        if not np.isfinite(values).all() or not (0<self.minimum_rise_m<=self.maximum_rise_m
            and 0<self.minimum_run_m<=self.maximum_run_m and 0<self.maximum_slope_deg<90
            and self.lateral_half_width_m>0 and self.endpoint_extension_m>=0 and self.minimum_views>=2):
            raise ValueError('Finite bounded measured-step policy required')


class MeasuredStepDomain(SurfaceDomain):
    def __init__(self,body,lo,hi,centers,spacing=.2,*,view_counts=None,policy=None,roi=None):
        super().__init__(body,lo,hi,centers,spacing)
        self.policy=policy or StepPolicy();p=self.policy
        if p.lateral_half_width_m>self.half[:2].min() or p.endpoint_extension_m>self.half[:2].min():
            raise ValueError('Step endpoints must stay in measured support cells')
        views=np.asarray(view_counts if view_counts is not None else np.zeros(len(self.centers)),int)
        if views.shape!=(len(self.centers),):raise ValueError('One measured view count per tread required')
        eligible=views>=p.minimum_views
        if roi is not None:
            roi=np.asarray(roi,float)
            if roi.shape!=(2,3) or not np.isfinite(roi).all() or (roi[0]>roi[1]).any():raise ValueError('Ordered finite ROI required')
            eligible&=np.all(self.centers>=roi[0],axis=1)&np.all(self.centers<=roi[1],axis=1)
        ids=np.flatnonzero(eligible);pairs=[]
        if len(ids):
            pairs=cKDTree(self.centers[ids,:2]).query_pairs(p.maximum_run_m,output_type='ndarray')
        pairs=ids[np.asarray(pairs,dtype=int).reshape(-1,2)]
        if len(pairs):
            delta=self.centers[pairs[:,1]]-self.centers[pairs[:,0]]
            run=np.linalg.norm(delta[:,:2],axis=1);rise=abs(delta[:,2])
            keep=(run>=p.minimum_run_m)&(rise>=p.minimum_rise_m)&(rise<=p.maximum_rise_m)
            keep&=rise<=run*np.tan(np.deg2rad(p.maximum_slope_deg))
            pairs=pairs[keep]
        # Do not generate new modes for the many noisy adjacent floor cells
        # whose direct interpolation is ALREADY supported by the old union.
        # This changes neither that union nor its connectivity and avoids a
        # dense duplicate roadmap quadratic in the number of local modes.
        def already_supported(i,j):
            end=0.
            for low,high,_ in SurfaceDomain.intervals(self,self.centers[i],self.centers[j]):
                if low>end+1e-8:return False
                end=max(end,high)
                if end>=1-1e-8:return True
            return False
        pairs=np.asarray([(i,j) for i,j in pairs if not already_supported(i,j)],int).reshape(-1,2)
        self.step_pairs=np.array(sorted(map(tuple,pairs)),int).reshape(-1,2)
        self.base_regions=len(self.region_lower)
        A=np.vstack([np.eye(3),-np.eye(3)])
        self.region_A=np.tile(A,(self.base_regions,1,1))
        self.region_b=np.c_[self.region_upper,-self.region_lower]
        extra_A=[];extra_b=[];extra_lo=[];extra_hi=[];self.step_nodes=[]
        for i,j in self.step_pairs:
            a,b=self.centers[i],self.centers[j];length=np.linalg.norm(b[:2]-a[:2])
            u=np.r_[(b[:2]-a[:2])/length,0.];v=np.array([-u[1],u[0],0.]);slope=(b[2]-a[2])/length
            n=np.array([0.,0.,1.])-slope*u
            AA=np.array([u,-u,v,-v,n,-n])
            bb=np.array([u@a+length+p.endpoint_extension_m,-u@a+p.endpoint_extension_m,
                v@a+p.lateral_half_width_m,-v@a+p.lateral_half_width_m,
                n@a+self.half[2],-n@a+self.half[2]])
            corners=np.array([a+u*t+v*w+np.array([0,0,slope*t+h])
                for t in [-p.endpoint_extension_m,length+p.endpoint_extension_m]
                for w in [-p.lateral_half_width_m,p.lateral_half_width_m] for h in [-self.half[2],self.half[2]]])
            extra_A.append(AA);extra_b.append(bb);extra_lo.append(corners.min(0));extra_hi.append(corners.max(0))
            self.step_nodes.extend(a+(b-a)*t for t in [.25,.5,.75])
        if extra_A:
            self.region_A=np.concatenate([self.region_A,extra_A]);self.region_b=np.concatenate([self.region_b,extra_b])
            self.region_lower=np.concatenate([self.region_lower,extra_lo]);self.region_upper=np.concatenate([self.region_upper,extra_hi])
        self.step_nodes=np.asarray(self.step_nodes).reshape(-1,3)
        self.region_centers=(self.region_lower+self.region_upper)/2;self.region_tree=cKDTree(self.region_centers)
        self.region_radius=float(np.linalg.norm((self.region_upper-self.region_lower)/2,axis=1).max())
        self.region_probability=np.prod(self.region_upper-self.region_lower,axis=1);self.region_probability/=self.region_probability.sum()
        self.manifest=dict(schema='measured_step_support_v1',policy=asdict(p),roi=None if roi is None else roi.tolist(),
            measured_cells=len(self.centers),step_prisms=len(self.step_pairs),base_regions=self.base_regions,
            collision_obstacles_removed=0,robot_contact_dynamics_verified=False,
            scope='nominal legged stepping assumption between measured support cells; NOT physical traversal certification')

    def __call__(self,p):
        xyz=np.asarray(p[:3])
        if np.any(xyz<self.lo+self.body.reach) or np.any(xyz>self.hi-self.body.reach):return False
        ids=self.near(xyz,xyz)
        return bool(np.any(np.all(np.einsum('nij,j->ni',self.region_A[ids],xyz)<=self.region_b[ids]+1e-9,axis=1)))

    def intervals(self,a,b):
        a,b=np.asarray(a[:3]),np.asarray(b[:3]);ids=self.near(a,b)
        slack=self.region_b[ids]-np.einsum('nij,j->ni',self.region_A[ids],a)
        speed=np.einsum('nij,j->ni',self.region_A[ids],b-a)
        moving=abs(speed)>1e-14;ratio=np.divide(slack,speed,out=np.zeros_like(speed),where=moving)
        low=np.maximum(0,np.where(speed< -1e-14,ratio,-np.inf).max(axis=1))
        high=np.minimum(1,np.where(speed>1e-14,ratio,np.inf).min(axis=1))
        high[np.any((~moving)&(slack< -1e-9),axis=1)]=-1
        return sorted((float(low[k]),float(high[k]),int(ids[k])) for k in np.flatnonzero(high>=low-1e-10))

    def _containing(self,points,tolerance=1e-9):
        points=np.asarray(points,float)[:,:3];ids=self.near(points.min(0),points.max(0))
        good=np.all(np.einsum('nij,kj->nki',self.region_A[ids],points)<=self.region_b[ids,None,:]+tolerance,axis=(1,2))
        return ids[good]

    def region_for(self,a,b):
        good=self._containing([a,b],tolerance=2e-6)
        if not len(good):raise ValueError('No common measured support or step prism: '+repr(np.asarray([a,b]).tolist()))
        i=int(good[np.argmax(np.prod(self.region_upper[good]-self.region_lower[good],axis=1))])
        return self.region_A[i],self.region_b[i]

    def control_hull_supported(self,cp):return bool(len(self._containing(cp)))

    def split_support_route(self,route):
        out=[route[0]];constraints=[]
        for a,b in zip(route[:-1],route[1:]):
            intervals=self.intervals(a,b);t=0.
            choices=[v for v in intervals if v[0]<=1e-9 and v[1]>1e-9]
            if not choices:raise ValueError('Seed starts outside measured support')
            current=max(choices,key=lambda v:(v[1],-v[2]))
            while t<1-1e-9:
                _,end,i=current;end=min(end,1.)
                if end<1-1e-9:
                    choices=[v for v in intervals if v[0]<=end+1e-10 and v[1]>end+1e-9]
                    if not choices:raise ValueError('Seed crosses unmeasured/unsupported stair gap')
                    next_region=max(choices,key=lambda v:(v[1],-v[2]))
                    # Interior of the overlap, NOT exactly the outgoing
                    # region boundary. The latter loses its common region
                    # after float32 world-coordinate rounding (notably y=-70).
                    end=(max(t,next_region[0])+end)/2
                else:next_region=None
                out.append(interpolate(a,b,end));constraints.append((self.region_A[i],self.region_b[i]));t=end
                if next_region is not None:current=next_region
        return np.asarray(out),constraints

    def sample(self,rng,rotate=True):
        # Sampling the original measured cells is sufficient; never sample a
        # bridge's AABB as if it were the actual tilted convex support region.
        xyz=self.centers[int(rng.integers(len(self.centers)))]+rng.uniform(-self.half,self.half)
        if rotate:
            from scipy.spatial.transform import Rotation
            q=Rotation.random(random_state=rng).as_quat()
        else:q=[0,0,0,1]
        return np.r_[xyz,q]


class MeasuredStepRoadmap(SurfaceRoadmap):
    def __init__(self,domain,collision,*,sample_support_height=True):
        super().__init__(domain,collision,sample_support_height=sample_support_height)
        candidates=np.concatenate([domain.step_nodes+np.array([0,0,h]) for h in self.height_offsets])
        if len(candidates):
            # Keep an actual supported sample per small metric bin; rounding
            # coordinates to an unobserved location is explicitly avoided.
            _,ids=np.unique(np.floor(candidates/[.05,.05,.04]).astype(np.int64),axis=0,return_index=True)
            candidates=candidates[np.sort(ids)]
        combined=np.concatenate([self.points,candidates]);_,indices=np.unique(np.round(combined,9),axis=0,return_index=True)
        self.points=combined[np.sort(indices)];self.tree=cKDTree(self.points)
        self.grid={}
        for i,p in enumerate(self.points):self.grid.setdefault(tuple(np.floor(p[:2]/domain.spacing).astype(int)),[]).append(i)

    def _endpoint_connections(self,p):
        # Density must not displace a valid endpoint connector from top-k.
        ids=sorted(self.tree.query_ball_point(p,.75))
        return {i:float(np.linalg.norm(p-self.points[i])) for i in ids if self.edge(p,self.points[i])}
