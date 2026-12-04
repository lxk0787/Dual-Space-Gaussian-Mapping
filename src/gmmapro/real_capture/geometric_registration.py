"""Observed RGB-D surfel registration; no flat-height or recorded-odom prior.

Point-to-plane updates retain unobservable motion in the supplied visual pose.
Both training and disjoint held-out points must agree with actual reference
surfaces. A correction is not chosen from navigation success or occupancy risk.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def surfels(depth,K,stride=8):
    h,w=depth.shape;rr,cc=np.mgrid[3:h-3:stride,3:w-3:stride]
    def points(y,x):
        z=depth[y,x];return np.stack([(x-K[0,2])*z/K[0,0],(y-K[1,2])*z/K[1,1],z],axis=-1)
    p=points(rr,cc);l,r=points(rr,cc-2),points(rr,cc+2);u,d=points(rr-2,cc),points(rr+2,cc)
    good=(p[:,:,2]>.3)&(p[:,:,2]<6)
    for q in [l,r,u,d]:good&=(q[:,:,2]>.3)&(abs(q[:,:,2]-p[:,:,2])<.04+.01*p[:,:,2])
    n=np.cross(r-l,d-u);length=np.linalg.norm(n,axis=2);good&=length>1e-8;n/=np.maximum(length[:,:,None],1e-15)
    n[np.sum(n*p,axis=2)>0]*=-1
    return p[good],n[good]


class SurfelReference:
    def __init__(self,points,normals):
        self.points=np.asarray(points,float);self.normals=np.asarray(normals,float);self.tree=cKDTree(self.points)
        if self.points.shape!=self.normals.shape or self.points.shape[1:]!=(3,) or not len(points):raise ValueError('Nonempty matched surfels required')

    def matches(self,p,n,maximum):
        distance,ids=self.tree.query(p,k=min(6,len(self.points)))
        if distance.ndim==1:distance,ids=distance[:,None],ids[:,None]
        compatible=np.einsum('nij,nj->ni',self.normals[ids],n)>.85
        distance=np.where(compatible,distance,np.inf);choice=distance.argmin(1);rows=np.arange(len(p));selected=ids[rows,choice]
        good=distance[rows,choice]<maximum
        return good,self.points[selected],self.normals[selected]

    def score(self,points,normals,T):
        p=points@T[:3,:3].T+T[:3,3];n=normals@T[:3,:3].T;good,q,normal=self.matches(p,n,.12)
        residual=abs(np.sum(normal*(p-q),axis=1))
        return dict(points=len(p),inliers=int(good.sum()),fitness=float(good.mean()),
            plane_rmse_m=float(np.sqrt(np.mean(residual[good]**2))) if good.any() else None)

    def fit(self,points,normals,T,iterations=15):
        T=np.asarray(T,float).copy();eigen=None
        for iteration in range(iterations):
            p=points@T[:3,:3].T+T[:3,3];n=normals@T[:3,:3].T
            good,q,normal=self.matches(p,n,.5 if iteration<5 else .20)
            if good.sum()<80:break
            p,q,normal=p[good],q[good],normal[good];r=np.sum(normal*(p-q),axis=1)
            J=np.c_[np.cross(p-T[:3,3],normal),normal];weight=np.minimum(1.,.04/np.maximum(abs(r),1e-12))
            H=J.T@(weight[:,None]*J);g=J.T@(weight*r);eigen,V=np.linalg.eigh(H)
            valid=eigen>max(1e-6,float(eigen[-1])*1e-4)
            delta=-V[:,valid]@((V[:,valid].T@g)/eigen[valid])
            size=max(1.,np.linalg.norm(delta[:3])/.08,np.linalg.norm(delta[3:])/.25);delta/=size
            R=Rotation.from_rotvec(delta[:3]).as_matrix();T[:3,:3]=R@T[:3,:3];T[:3,3]+=delta[3:]
            if np.linalg.norm(delta)<1e-5:break
        return T,eigen

    def register(self,points,normals,initial,visibility=None):
        points,normals=np.asarray(points),np.asarray(normals);initial=np.asarray(initial,float)
        if len(points)<200:return initial.copy(),dict(accepted=False,reason='insufficient_source_surfels')
        train=np.arange(len(points))%2==0;before=self.score(points[~train],normals[~train],initial);candidates=[]
        for dz in [0.,-.4,.4,-.8,.8,-1.2,1.2]:
            seed=initial.copy();seed[2,3]+=dz;fitted,eigen=self.fit(points[train],normals[train],seed)
            translation=float(np.linalg.norm(fitted[:3,3]-initial[:3,3]));angle=float(Rotation.from_matrix(fitted[:3,:3]@initial[:3,:3].T).magnitude())
            score=self.score(points[~train],normals[~train],fitted)
            score.update(seed_dz_m=dz,translation_change_m=translation,rotation_change_deg=float(np.degrees(angle)),
                observable_eigenvalues=None if eigen is None else eigen.tolist())
            if translation<=1.5 and angle<np.deg2rad(10) and score['fitness']>=.45 and score['plane_rmse_m'] is not None and score['plane_rmse_m']<.045:
                if visibility is not None:
                    score['observed_free_conflict']=visibility(points[~train],fitted)
                    if score['observed_free_conflict']['fraction']>.01:continue
                candidates.append((fitted,score))
        if not candidates:return initial.copy(),dict(accepted=False,reason='heldout_registration_not_verified',before=before)
        fitted,score=min(candidates,key=lambda x:(x[1].get('observed_free_conflict',{}).get('fraction',0),-x[1]['fitness'],x[1]['plane_rmse_m'],x[1]['translation_change_m']))
        return fitted,dict(accepted=True,before=before,after=score,selection_uses_navigation=False,constant_height_imposed=False)
