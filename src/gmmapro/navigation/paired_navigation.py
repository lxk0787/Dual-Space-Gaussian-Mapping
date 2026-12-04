"""Two independent interventions; shared search, body sampling and validation.

Native map occupancy is queried directly, NOT a union of occupied ellipsoids.
Free components propose extra edges but cannot change occupancy/collision tests.
Body sampling is a numerical planning approximation, never a safety certificate.
"""
import ctypes
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix


class NativeOccupancy:
    def __init__(self,path):
        from gmmapro.backends.gmmap_instance import load_native_module
        module=load_native_module();cfg=module.MapConfig();cfg.use_cuda=False;cfg.num_threads=2
        self.native=module.InstanceMap(cfg);self.native.load(str(path))

    def occupied(self,points):
        mean,_=self.native.query_occupancy_batch(np.ascontiguousarray(points,dtype=np.float32))
        return ~np.isfinite(mean)|(mean>.500001)


class VoxelOccupancy:
    def __init__(self,logodds,lo,hi):
        self.logodds=np.asarray(logodds,dtype=np.float32)
        self.lo=np.asarray(lo);self.hi=np.asarray(hi);self.shape=np.array(logodds.shape)
        self.cell=(self.hi-self.lo)/self.shape

    @classmethod
    def from_depth(cls,depths,poses,lo,hi,resolution=64,intrinsics=None):
        shape=np.full(3,resolution);cell=(hi-lo)/shape
        ids=np.indices(shape).reshape(3,-1).T;centers=lo+(ids+.5)*cell
        field=np.zeros(len(centers),np.float32)
        yy,xx=np.mgrid[:depths.shape[1],:depths.shape[2]]
        if intrinsics is None:
            # Backwards-compatible old camera, never silently reuse it at a
            # different image resolution.
            if depths.shape[1:]!=(60,80):raise ValueError('explicit intrinsics required for non-80x60 observations')
            fx,fy,cx,cy=40.,40.,39.5,29.5
        else:fx,fy,cx,cy=(float(intrinsics[k]) for k in ['fx','fy','cx','cy'])
        rays=np.stack([(xx-cx)/fx,(yy-cy)/fy,np.ones_like(xx)],-1)
        # Same first-hit images and poses as native integration. A voxel is
        # updated at most once per frame, hits take precedence over free.
        for depth,pose in zip(depths,poses):
            camera=(centers-pose[:3,3])@pose[:3,:3]
            z=camera[:,2];valid=z>.02
            u=np.rint(fx*camera[:,0]/np.maximum(z,.00001)+cx).astype(int)
            v=np.rint(fy*camera[:,1]/np.maximum(z,.00001)+cy).astype(int)
            valid&=(u>=0)&(v>=0)&(u<depth.shape[1])&(v<depth.shape[0])
            selected=np.flatnonzero(valid);observed=depth[v[selected],u[selected]]
            free=selected[(observed>0)&(z[selected]<observed-.5*np.linalg.norm(cell))]
            points=(rays*depth[:,:,None])@pose[:3,:3].T+pose[:3,3]
            ix=np.floor((points[depth>0]-lo)/cell).astype(int)
            ix=ix[((ix>=0)&(ix<shape)).all(1)]
            hits=np.unique(np.ravel_multi_index(ix.T,shape)) if len(ix) else np.array([],int)
            delta=np.zeros(len(field),np.float32);delta[free]=-.4;delta[hits]=.85
            field=np.clip(field+delta,-2.,3.5)
        return cls(field.reshape(shape),lo,hi)

    def occupied(self,points):
        ix=np.floor((points-self.lo)/self.cell).astype(int)
        inside=((ix>=0)&(ix<self.shape)).all(1)
        out=np.ones(len(points),bool)
        out[inside]=self.logodds[tuple(ix[inside].T)]>0
        return out


class BodyOracle:
    def __init__(self,field,lo,hi,axes,step=.04):
        self.field=field;self.lo=np.array(lo);self.hi=np.array(hi);self.axes=np.array(axes);self.step=step
        dirs=np.indices((3,3,3)).reshape(3,-1).T-1
        dirs=dirs[np.linalg.norm(dirs,axis=1)>0];dirs=dirs/np.linalg.norm(dirs,axis=1)[:,None]
        self.offsets=np.vstack([np.zeros((1,3)),dirs,dirs*.5])*self.axes
        self.point_queries=0

    def clear(self,centers):
        centers=np.asarray(centers,float).reshape(-1,3)
        allowed=((centers-self.axes>=self.lo-1e-9)&(centers+self.axes<=self.hi+1e-9)).all(1)
        for start in range(0,len(centers),4096):
            c=centers[start:start+4096];points=(c[:,None,:]+self.offsets).reshape(-1,3)
            allowed[start:start+len(c)]&=~self.field.occupied(points).reshape(len(c),-1).any(1)
            self.point_queries+=len(points)
        return allowed

    def edges_clear(self,a,b):
        a=np.asarray(a,float).reshape(-1,3);b=np.asarray(b,float).reshape(-1,3)
        if not len(a):return np.empty(0,bool)
        steps=np.maximum(1,np.ceil(np.linalg.norm(b-a,axis=1)/self.step).astype(int))
        result=np.ones(len(a),bool)
        # Chunk ragged segments to keep bounded intermediate memory.
        for first in range(0,len(a),256):
            last=min(len(a),first+256)
            pts=[a[i]+np.linspace(0,1,steps[i]+1)[:,None]*(b[i]-a[i]) for i in range(first,last)]
            good=self.clear(np.vstack(pts));offset=0
            for i in range(first,last):
                size=steps[i]+1;result[i]=good[offset:offset+size].all();offset+=size
        return result


def lattice(lo,hi,axes,resolution):
    low=np.asarray(lo)+axes;high=np.asarray(hi)-axes;shape=np.full(3,resolution)
    cell=(high-low)/(shape-1);ids=np.indices(shape).reshape(3,-1).T
    return low+ids*cell,shape,low,cell


def local_edges(shape,clear):
    ids=np.arange(np.prod(shape)).reshape(tuple(shape));edges=[]
    for axis in range(3):
        a=[slice(None)]*3;b=a.copy();a[axis]=slice(None,-1);b[axis]=slice(1,None)
        u=ids[tuple(a)].ravel();v=ids[tuple(b)].ravel();good=clear[u]&clear[v]
        edges.append(np.c_[u[good],v[good]])
    return np.vstack(edges)


def macro_proposals(nodes,shape,origin,cell,clear,means,covs,limit=12000,seed=0):
    """Same source IDs/lengths for free-aligned vs direction-shuffled control."""
    tree=cKDTree(nodes);owner=np.full(len(nodes),-1,int);priority=np.zeros(len(nodes))
    eigen,rotation=np.linalg.eigh(covs)
    for i in range(len(means)):
        if eigen[i,0]<=0:raise ValueError('invalid free covariance')
        ids=np.array(sorted(tree.query_ball_point(means[i],np.sqrt(eigen[i,-1]))),int)
        if not len(ids):continue
        delta=nodes[ids]-means[i];q=np.einsum('ni,ij,nj->n',delta,np.linalg.inv(covs[i]),delta)
        ids=ids[(q<.64)&clear[ids]&(eigen[i,-1]>priority[ids])]
        owner[ids]=i;priority[ids]=eigen[i,-1]
    sources=np.flatnonzero(owner>=0)
    if len(sources)>limit:sources=sources[np.linspace(0,len(sources)-1,limit,dtype=int)]
    if not len(sources):return np.empty((0,2),int),np.empty((0,2),int)
    ids=owner[sources];direction=rotation[ids,:,-1];delta=nodes[sources]-means[ids]
    inv=np.linalg.inv(covs[ids]);aa=np.einsum('ni,nij,nj->n',direction,inv,direction)
    bb=np.einsum('ni,nij,nj->n',delta,inv,direction)
    cc=np.einsum('ni,nij,nj->n',delta,inv,delta)-1
    root=np.sqrt(np.maximum(0,bb*bb-aa*cc))
    distances=np.c_[(-bb-root)/aa,(-bb+root)/aa]*.8
    source=np.repeat(sources,2);vec=(direction[:,None,:]*distances[:,:,None]).reshape(-1,3)
    rng=np.random.default_rng(seed);random=rng.normal(size=vec.shape);random/=np.linalg.norm(random,axis=1)[:,None]
    def pairs(offset):
        ix=np.rint((nodes[source]+offset-origin)/cell).astype(int)
        valid=((ix>=0)&(ix<shape)).all(1)
        target=np.full(len(ix),-1,int);target[valid]=np.ravel_multi_index(ix[valid].T,shape)
        # Keep invalid proposals in the budget; never replenish after veto.
        return np.c_[source,target]
    return pairs(vec),pairs(random*np.linalg.norm(vec,axis=1)[:,None])


def accepted_macros(proposals,nodes,clear,oracle):
    good=(proposals[:,1]>=0)&(proposals[:,0]!=proposals[:,1])
    pairs=proposals[good];pairs=pairs[clear[pairs[:,1]]]
    pairs=np.unique(np.sort(pairs,axis=1),axis=0)
    if len(pairs):pairs=pairs[oracle.edges_clear(nodes[pairs[:,0]],nodes[pairs[:,1]])]
    return pairs


class CommonPlanner:
    def __init__(self,nodes,edges,clear,oracle,library,cell,max_repairs=8):
        self.nodes=np.ascontiguousarray(nodes,np.float64);self.oracle=oracle;self.cell=cell;self.max_repairs=max_repairs
        edges=np.unique(np.sort(edges,axis=1),axis=0);u=np.r_[edges[:,0],edges[:,1]];v=np.r_[edges[:,1],edges[:,0]]
        w=np.linalg.norm(nodes[u]-nodes[v],axis=1)
        self.graph=coo_matrix((w,(u,v)),shape=(len(nodes),len(nodes))).tocsr()
        self.ptr=np.ascontiguousarray(self.graph.indptr,np.int32);self.dst=np.ascontiguousarray(self.graph.indices,np.int32)
        self.weights=np.ascontiguousarray(self.graph.data,np.float64)
        self.allowed=np.flatnonzero(clear);self.tree=cKDTree(nodes[self.allowed])
        self.fn=ctypes.CDLL(str(library)).paired_astar
        self.fn.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,
                          ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_void_p,ctypes.c_void_p]
        self.fn.restype=ctypes.c_int

    def query(self,start,goal,seconds=20.,max_expansions=262144):
        began=time.perf_counter();before=self.oracle.point_queries;meta=dict(expansions=0,relaxations=0,repairs=0)
        def done(path,reason):
            meta.update(status=reason,point_queries=self.oracle.point_queries-before)
            return path,meta
        if not self.oracle.clear([start,goal]).all():return done(None,'endpoint_blocked')
        ends=[]
        for point in [start,goal]:
            if not len(self.allowed):return done(None,'no_search_nodes')
            distance,near=self.tree.query(point,k=min(8,len(self.allowed)));chosen=None
            for d,j in zip(np.atleast_1d(distance),np.atleast_1d(near)):
                n=self.allowed[int(j)]
                if d<=2*np.linalg.norm(self.cell) and self.oracle.edges_clear([point],[self.nodes[n]])[0]:chosen=n;break
            if chosen is None:return done(None,'endpoint_connector_blocked')
            ends.append(chosen)
        weights=self.weights.copy();output=np.empty(len(self.nodes),np.int32);counts=np.zeros(2,np.uint64)
        for repair in range(self.max_repairs+1):
            remaining=seconds-(time.perf_counter()-began)
            if remaining<=0:return done(None,'query_budget')
            size=self.fn(len(self.nodes),self.ptr.ctypes.data,self.dst.ctypes.data,weights.ctypes.data,self.nodes.ctypes.data,
                         int(ends[0]),int(ends[1]),max_expansions,remaining,output.ctypes.data,counts.ctypes.data)
            meta['expansions']+=int(counts[0]);meta['relaxations']+=int(counts[1])
            if size<0:return done(None,{-1:'no_path',-2:'expansion_budget',-3:'query_budget'}[size])
            ids=output[:size].copy();good=self.oracle.edges_clear(self.nodes[ids[:-1]],self.nodes[ids[1:]])
            if good.all():
                path=np.vstack([start,self.nodes[ids],goal]);meta['raw_length']=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum())
                # Identical, capped collision-checked shortcutting in all arms.
                result=[path[0]];i=0;checks=0
                while i<len(path)-1:
                    j=len(path)-1
                    while j>i+1 and checks<128:
                        checks+=1
                        if self.oracle.edges_clear([path[i]],[path[j]])[0]:break
                        j-=1
                    if checks>=128:j=i+1
                    result.append(path[j]);i=j
                meta['shortcut_checks']=checks
                return done(np.asarray(result),'ok')
            for u,v in zip(ids[:-1][~good],ids[1:][~good]):
                for a,b in [(u,v),(v,u)]:
                    left,right=self.ptr[a:a+2];pos=np.flatnonzero(self.dst[left:right]==b)
                    weights[left+pos]=np.inf
            meta['repairs']+=1
        return done(None,'repair_budget')
