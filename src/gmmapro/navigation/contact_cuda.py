"""Explicit sphere-only CUDA contact; CPU search tree, GPU narrow phase.

Never silently substitutes for SE3Collision. Same AABB, separating plane,
continuous swept envelope and recursion as the frozen CPU checker. FP64 ties
within 1e-9 of the acceptance boundary are resolved by the native CPU formula.
No free-space shortcut is enabled for this RRT baseline.
"""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from .contact_native import load_contact
from .se3_body import SE3Collision, pose, interpolate, angular_distance
from .ellipsoid_constraints import SweptCertificate
from .ellipsoid_planner import minkowski_outer


class CudaSphereContact:
    def __init__(self, means, shapes, build_root='/runs/navigation-contact-cuda-build'):
        import torch
        if not os.environ.get('CUDA_VISIBLE_DEVICES') or not torch.cuda.is_available():
            raise RuntimeError('Explicit CUDA_VISIBLE_DEVICES and working CUDA required')
        means=np.asarray(means,dtype=np.float64);shapes=np.asarray(shapes,dtype=np.float64)
        if means.shape!=(len(shapes),3) or shapes.shape[1:]!=(3,3) or not np.isfinite(shapes).all() or not np.isfinite(means).all():
            raise ValueError('finite Nx3 centers and Nx3x3 shapes required')
        if not np.allclose(shapes,shapes.transpose(0,2,1),atol=1e-12,rtol=1e-12):raise ValueError('symmetric shapes required')
        e,V=np.linalg.eigh(shapes)
        if np.any(e<=0):raise ValueError('positive definite shapes required')
        source=Path(__file__).with_suffix('.cu');compiler='/usr/local/cuda/bin/nvcc'
        version=subprocess.check_output([compiler,'--version'],text=True)
        flags=['-std=c++14','-O3','--shared','-Xcompiler','-fPIC','--fmad=false',
               '-gencode=arch=compute_89,code=sm_89','-gencode=arch=compute_89,code=compute_89',
               '-Xlinker','-rpath','-Xlinker','/usr/local/cuda/lib64']
        self.metadata=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),compiler=version,flags=flags,
            formula='sphere A=aI, same bounded Minkowski; FP64, CPU boundary guard 1e-9',tree='CPU deterministic RRT-Connect')
        key=hashlib.sha256(json.dumps(self.metadata,sort_keys=True).encode()).hexdigest()
        folder=Path(build_root)/key;folder.mkdir(parents=True,exist_ok=True);library=folder/'contact.so'
        if not library.exists():
            import fcntl
            with (folder/'lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if not library.exists():subprocess.run([compiler,*flags,str(source),'-o',str(library)],check=True,capture_output=True,text=True)
        self.metadata.update(library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),library=str(library))
        self.dll=ctypes.CDLL(str(library));self.fn=self.dll.gmmap_cuda_contact
        self.fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*4+[ctypes.c_double]*5+[ctypes.c_void_p]*2
        self.fn.restype=ctypes.c_int
        self.torch=torch;self.means=torch.as_tensor(means,device='cuda',dtype=torch.float64)
        self.e=torch.as_tensor(e,device='cuda',dtype=torch.float64);self.V=torch.as_tensor(V,device='cuda',dtype=torch.float64)
        self.ids=torch.empty(max(1,len(means)),device='cuda',dtype=torch.int64)
        self.output=torch.empty((max(1,len(means)),2),device='cuda',dtype=torch.float64)
        self.host_means=means.copy();self.host_shapes=shapes.copy();self.native=load_contact()
        self.calls=self.candidates=self.boundary_fallbacks=0;self.seconds=0.

    def values(self,ids,center,envelope,body,threshold=1.+1e-8):
        ids=np.ascontiguousarray(ids,dtype=np.int64);center=np.asarray(center,dtype=float)
        if len(ids)==0:return np.empty((0,2))
        if center.shape!=(3,) or not np.isfinite(center).all() or min(envelope,body)<=0 or not np.isfinite([envelope,body]).all():raise ValueError('finite sphere query required')
        if np.any(ids<0) or np.any(ids>=len(self.host_means)):raise ValueError('candidate index out of range')
        tick=time.perf_counter();torch=self.torch
        self.ids[:len(ids)].copy_(torch.from_numpy(ids))
        status=self.fn(len(ids),self.ids.data_ptr(),self.means.data_ptr(),self.e.data_ptr(),self.V.data_ptr(),
                       *map(float,center),float(envelope),float(body),self.output.data_ptr(),torch.cuda.current_stream().cuda_stream)
        if status:raise RuntimeError('CUDA contact failed: '+str(status))
        result=self.output[:len(ids)].cpu().numpy().copy()
        if not np.isfinite(result).all():raise FloatingPointError('nonfinite CUDA contact')
        for i,k in np.argwhere(np.abs(result-threshold)<1e-9):
            result[i,k]=self.native(center-self.host_means[ids[i]],np.eye(3)*[envelope,body][k],self.host_shapes[ids[i]])['value']
            self.boundary_fallbacks+=1
        self.calls+=1;self.candidates+=len(ids);self.seconds+=time.perf_counter()-tick
        return result

    def statistics(self):
        return dict(cuda_calls=self.calls,cuda_candidate_pairs=self.candidates,cuda_contact_s=self.seconds,
                    cpu_boundary_fallbacks=self.boundary_fallbacks)


class CudaSphereCollision(SE3Collision):
    def __init__(self,body,means,occupied_shapes,**kw):
        if not np.array_equal(body.axes,np.full(3,body.axes[0])):raise ValueError('CUDA checker supports a sphere only, not general SO(3)')
        if kw.get('atlas') is not None:raise ValueError('RRT baseline does not use free atlas')
        super().__init__(body,means,occupied_shapes,**kw)
        self.kernel=CudaSphereContact(self.means,self.shapes)

    def segment(self,a,b):
        a,b=pose(a),pose(b);ids=self.candidates(a,b);count=0;self.calls+=1
        # A sphere is orientation invariant. Keep CPU interpolation/envelope
        # construction exactly, rather than introducing a sampled-edge test.
        def visit(x,y,depth):
            nonlocal count
            mid=interpolate(x,y,.5);B=self.body.shape(mid)
            rho=np.linalg.norm(y[:3]-x[:3])/2+2*self.body.reach*np.sin(angular_distance(x,y)/4)
            envelope=B if rho<1e-14 else minkowski_outer(B,np.eye(3)*rho*rho)
            if not np.allclose(envelope,np.eye(3)*envelope[0,0],atol=1e-13,rtol=1e-13):raise ValueError('non-spherical envelope')
            d=mid[:3]-self.means[ids];length=np.linalg.norm(d,axis=1);n=d/np.maximum(length[:,None],1e-30)
            gap=length-np.sqrt(np.einsum('ni,ij,nj->n',n,envelope,n))-np.sqrt(np.einsum('ni,nij,nj->n',n,self.shapes[ids],n))
            if np.all(gap>self.margin):return True,'continuous_se3_swept_envelope'
            scores=self.kernel.values(ids[gap<=self.margin],mid[:3],envelope[0,0],B[0,0],1+self.margin)
            unresolved=scores[:,0]<=1+self.margin
            if np.any(unresolved & (scores[:,1]<=1+self.margin)):return False,'midpoint_overlap_or_unresolved_contact'
            if not np.any(unresolved):return True,'continuous_se3_swept_envelope'
            if depth>=self.max_depth:return False,'uncertified_depth_limit'
            count+=1;ok,why=visit(x,mid,depth+1)
            return visit(mid,y,depth+1) if ok else (ok,why)
        ok,why=visit(a,b,0);self.subdivisions+=count
        return SweptCertificate(ok,why,count)
