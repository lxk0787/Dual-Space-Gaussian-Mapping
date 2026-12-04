"""Shared nominal support-volume constraint; not quadruped contact dynamics.

Center height must remain 0.42--0.70 m above an allowed tread/floor rectangle.
Whole segment / Bezier hull checks prohibit flying directly between floors.
The same support metadata is supplied to EVERY method, separate from GMMap.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .pose_spline_contract import WorkspacePoseDomain
from .se3_body import interpolate


class StairSupportDomain(WorkspacePoseDomain):
    def __init__(self,body,lo,hi,regions):
        super().__init__(body,lo,hi)
        self.region_lower=np.array([r['lower'] for r in regions]);self.region_upper=np.array([r['upper'] for r in regions])
        self.region_probability=np.prod(self.region_upper-self.region_lower,axis=1);self.region_probability/=self.region_probability.sum()

    def __call__(self,p):
        return super().__call__(p) and bool(np.any(np.all(p[:3]>=self.region_lower-1e-9,1)&np.all(p[:3]<=self.region_upper+1e-9,1)))

    def intervals(self,a,b):
        d=np.asarray(b[:3])-a[:3];low=np.zeros(len(self.region_lower));high=np.ones(len(low))
        for k in range(3):
            if abs(d[k])<1e-14:
                high[(a[k]<self.region_lower[:,k]-1e-9)|(a[k]>self.region_upper[:,k]+1e-9)]=-1
            else:
                t=(self.region_lower[:,k]-a[k])/d[k];u=(self.region_upper[:,k]-a[k])/d[k]
                low=np.maximum(low,np.minimum(t,u));high=np.minimum(high,np.maximum(t,u))
        ids=np.flatnonzero(high>=low-1e-10)
        return sorted([(float(low[i]),float(high[i]),int(i)) for i in ids])

    def segment(self,a,b):
        if not super().segment(a,b):return False
        end=0.
        for low,high,_ in self.intervals(a,b):
            if low>end+1e-8:return False
            end=max(end,high)
            if end>=1-1e-8:return True
        return False

    def sample(self,rng,rotate=True):
        i=rng.choice(len(self.region_lower),p=self.region_probability)
        xyz=rng.uniform(self.region_lower[i],self.region_upper[i]);q=Rotation.random(random_state=rng).as_quat() if rotate else [0,0,0,1]
        return np.r_[xyz,q]

    def control_hull_supported(self,cp):
        return bool(np.any(np.all(cp[:,:3].min(0)>=self.region_lower-1e-9,1)&np.all(cp[:,:3].max(0)<=self.region_upper+1e-9,1)))

    def split_support_route(self,route):
        """Split any seed into center-region-contained segments, no GT route."""
        out=[route[0]];constraints=[]
        for a,b in zip(route[:-1],route[1:]):
            intervals=self.intervals(a,b);t=0.
            while t<1-1e-9:
                choices=[v for v in intervals if v[0]<=t+1e-9 and v[1]>t+1e-9]
                if not choices:raise ValueError('seed unsupported between floors')
                _,end,index=max(choices,key=lambda v:(v[1],-v[2]));end=min(end,1.)
                out.append(interpolate(a,b,end));constraints.append((np.vstack([np.eye(3),-np.eye(3)]),np.r_[self.region_upper[index],-self.region_lower[index]]));t=end
        return np.array(out),constraints
