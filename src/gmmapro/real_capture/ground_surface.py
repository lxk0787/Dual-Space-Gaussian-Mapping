"""Observed multi-level floor support and global geometric initialization.

Only RGB-D floor/tread patches and estimated poses enter support construction.
The recorded body trajectory is not the search graph. This is nominal ground
support, not a quadruped contact/dynamics or physical-safety guarantee.
"""
import heapq,json,time,hashlib
from pathlib import Path
import cv2,numpy as np
from scipy.spatial import cKDTree
from .io import atomic_json,sha256
from .odometry import camera_extrinsic,unproject
from .structural_up import floor_plane
from gmmapro.navigation.se3_body import SE3Collision,pose
from gmmapro.navigation.ellipsoid_constraints import SweptCertificate
from gmmapro.navigation.stair_domain import StairSupportDomain


class IndexedCollision(SE3Collision):
    """Same exact contact/continuous certificates, complete bucketed broad phase."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);r=np.linalg.norm((self.upper-self.lower)/2,axis=1)
        self.buckets=[];codes=np.ceil(np.log2(np.maximum(r,1e-9))).astype(int)
        for code in sorted(set(codes)):
            ids=np.flatnonzero(codes==code)
            self.buckets.append((ids,cKDTree(self.means[ids]),float(r[ids].max())))

    def candidates(self,a,b):
        a,b=np.asarray(a)[:3],np.asarray(b)[:3];middle=(a+b)/2
        reach=np.linalg.norm(b-a)/2+self.body.reach+self.margin;rows=[]
        for ids,tree,radius in self.buckets:
            local=tree.query_ball_point(middle,reach+radius)
            if local:rows.extend(ids[local].tolist())
        ids=np.array(sorted(rows),int);r=self.body.reach+self.margin
        return ids[np.all(self.upper[ids]>=np.minimum(a,b)-r,axis=1)&np.all(self.lower[ids]<=np.maximum(a,b)+r,axis=1)]


class SphereIndexedCollision(IndexedCollision):
    """Batched exact ellipsoid-support separation for a translating sphere.

    The 1-D closest-point KKT root proposes normals. ANY unit normal supplies a
    valid analytic support plane, so approximate roots never authorize an
    unsafe edge. Subdivide unresolved segments, fail closed at the depth cap.
    The saved final curve is still checked by the independent SE3 verifier.
    """
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if not np.all(self.body.axes==self.body.reach):raise ValueError('Sphere-specific collision oracle')
        self.eigenvalues,self.eigenvectors=np.linalg.eigh(self.shapes)

    def segment(self,a,b):
        a,b=pose(a),pose(b);ids=self.candidates(a,b);self.calls+=1;count=0
        q,V=self.eigenvalues[ids],self.eigenvectors[ids];means=self.means[ids];r=self.body.reach
        def visit(x,y,depth):
            nonlocal count
            if not len(ids):return True,'no_occupied_candidate'
            middle=(x+y)/2;d=middle-means;coordinates=np.einsum('nji,nj->ni',V,d)
            if np.any(np.sum(coordinates**2/q,axis=1)<=1):return False,'sphere_center_in_occupied'
            low=np.zeros(len(ids));high=np.sqrt(np.sum(q*coordinates**2,axis=1))
            for _ in range(48):
                lam=(low+high)/2;outside=np.sum(q*coordinates**2/(q+lam[:,None])**2,axis=1)>1
                low=np.where(outside,lam,low);high=np.where(outside,high,lam)
            closest=q*coordinates/(q+high[:,None]);delta=d-np.einsum('nij,nj->ni',V,closest)
            length=np.linalg.norm(delta,axis=1);n=delta/np.maximum(length[:,None],1e-30)
            support=np.sqrt(np.maximum(0,np.einsum('ni,nij,nj->n',n,self.shapes[ids],n)))
            # Exact support of E plus sphere radius, not an ellipsoid/sphere
            # voxel approximation or a finite set of trajectory samples.
            gap=np.minimum(np.sum(n*(x-means),axis=1),np.sum(n*(y-means),axis=1))-support-r
            if np.all(gap>self.margin):return True,'continuous_sphere_support_plane'
            midgap=np.sum(n*d,axis=1)-support-r
            if np.any(midgap<=self.margin):return False,'midpoint_overlap_or_unresolved_sphere_plane'
            if depth>=self.max_depth:return False,'uncertified_sphere_depth_limit'
            count+=1;ok,reason=visit(x,middle,depth+1)
            return visit(middle,y,depth+1) if ok else (ok,reason)
        ok,reason=visit(a[:3],b[:3],0);self.subdivisions+=count
        return SweptCertificate(ok,reason,count)


class SurfaceDomain(StairSupportDomain):
    def __init__(self,body,lo,hi,centers,spacing=.2):
        self.spacing=spacing;self.centers=np.asarray(centers,float)
        self.half=np.array([spacing*.8,spacing*.8,.12]);self.tree=cKDTree(self.centers)
        regions=[dict(lower=p-self.half,upper=p+self.half) for p in self.centers]
        # Additional convex certificates, not additional free/support space:
        # a filled 5x5 observed tile is already covered by its original cells.
        # Its shared z interval is their intersection, never a union shortcut.
        cells=np.floor(self.centers[:,:2]/spacing).astype(int);tiles={};side=5
        for i,key in enumerate(cells):tiles.setdefault(tuple(key//side),[]).append(i)
        self.merged_regions=0
        for tile,ids in sorted(tiles.items()):
            levels=np.rint(self.centers[ids,2]/.4).astype(int)
            for level in sorted(set(levels)):
                members=np.asarray(ids)[levels==level];by_xy={}
                for i in members:by_xy.setdefault(tuple(cells[i]),[]).append(i)
                if len(by_xy)!=side**2:continue
                chosen=[]
                for key,values in sorted(by_xy.items()):
                    values=sorted(values,key=lambda i:(self.centers[i,2],i));chosen.append(values[len(values)//2])
                z=self.centers[chosen,2];lower=float(z.max()-.12);upper=float(z.min()+.12)
                if upper-lower<.08:continue
                xy=np.asarray(tile)*side*spacing
                regions.append(dict(lower=np.r_[xy,lower],upper=np.r_[xy+side*spacing,upper]));self.merged_regions+=1
        super().__init__(body,np.asarray(lo),np.asarray(hi),regions)
        self.region_centers=(self.region_lower+self.region_upper)/2;self.region_tree=cKDTree(self.region_centers)
        self.region_radius=float(np.linalg.norm((self.region_upper-self.region_lower)/2,axis=1).max())

    def near(self,a,b):
        a,b=np.asarray(a)[:3],np.asarray(b)[:3]
        return np.array(sorted(self.region_tree.query_ball_point((a+b)/2,np.linalg.norm(b-a)/2+self.region_radius+1e-8)),int)

    def __call__(self,p):
        if np.any(p[:3]<self.lo+self.body.reach) or np.any(p[:3]>self.hi-self.body.reach):return False
        ids=self.near(p,p)
        return bool(np.any(np.all(p[:3]>=self.region_lower[ids]-1e-9,1)&np.all(p[:3]<=self.region_upper[ids]+1e-9,1)))

    def intervals(self,a,b):
        ids=self.near(a,b);direction=np.asarray(b[:3])-a[:3];low=np.zeros(len(ids));high=np.ones(len(ids))
        for k in range(3):
            if abs(direction[k])<1e-14:
                high[(a[k]<self.region_lower[ids,k]-1e-9)|(a[k]>self.region_upper[ids,k]+1e-9)]=-1
            else:
                x=(self.region_lower[ids,k]-a[k])/direction[k];y=(self.region_upper[ids,k]-a[k])/direction[k]
                low=np.maximum(low,np.minimum(x,y));high=np.minimum(high,np.maximum(x,y))
        valid=np.flatnonzero(high>=low-1e-10)
        return sorted((float(low[i]),float(high[i]),int(ids[i])) for i in valid)

    def region_for(self,a,b):
        ids=self.near(a,b)
        good=ids[np.all(np.minimum(a,b)>=self.region_lower[ids]-2e-6,1)&np.all(np.maximum(a,b)<=self.region_upper[ids]+2e-6,1)]
        if not len(good):raise ValueError('No common observed ground-support cell')
        volume=np.prod(self.region_upper[good]-self.region_lower[good],axis=1);i=int(good[np.argmax(volume)])
        return np.vstack([np.eye(3),-np.eye(3)]),np.r_[self.region_upper[i],-self.region_lower[i]]

    def control_hull_supported(self,cp):
        a,b=cp[:,:3].min(0),cp[:,:3].max(0);ids=self.near(a,b)
        return bool(np.any(np.all(a>=self.region_lower[ids]-1e-9,1)&np.all(b<=self.region_upper[ids]+1e-9,1)))


def build_support(profiles,output,*,spacing=.2,processed_all=None,minimum_view_frame_gap=0):
    output=Path(output);output.mkdir(parents=True,exist_ok=False);data=json.loads(Path(profiles).read_text());E=camera_extrinsic(data['source'])
    frames=sorted([r for p in data['profiles'].values() for r in p['frames']],key=lambda r:r['source_frame_id'])
    if processed_all is not None:
        processed_all=Path(processed_all);export=json.loads((processed_all/'export_manifest.json').read_text())
        z=np.load(Path(data['trajectory'])/'trajectory.npz');lookup={int(f):T for f,T in zip(z['frame_ids'],z['world_from_camera'])}
        overrides={r['source_frame_id']:r for r in frames}
        frames=[overrides.get(r['frame_id'],dict(source_frame_id=r['frame_id'],depth=r['depth']['path'],
            quality_mask=str(processed_all/'quality_masks'/f"{r['frame_id']:06d}.png"),world_from_camera=lookup[r['frame_id']]))
            for r in export['frames'] if r['frame_id'] in lookup]
    K=np.array(data['profiles']['indoor']['intrinsics']);up=E[:3,:3].T@np.array([0.,0.,1.]);records=[];patches=[];heights=[]
    rr,cc=np.mgrid[200:400:8,0:640:8];uv=np.c_[cc.ravel(),rr.ravel()];cv2.setNumThreads(2)
    for i,r in enumerate(frames):
        depth=cv2.imread(r['depth'],-1)*.001
        if 'quality_mask' in r:depth[cv2.imread(r['quality_mask'],0)>0]=0
        plane=floor_plane(depth,K,up,seed=r['source_frame_id'])
        if plane is None:continue
        n=np.array(plane['normal_camera']);height=plane['camera_height_m']-(E[:3,:3]@n)@E[:3,3]
        if not .3<height<.85:continue
        T=np.array(r['world_from_camera']);normal=T[:3,:3]@n
        if normal[2]<np.cos(np.deg2rad(15)):continue
        points=unproject(uv,depth,K);good=np.isfinite(points).all(1)&(points[:,2]>.4)&(points[:,2]<5.)
        good&=abs(points@n+plane['camera_height_m'])<.04;points=points[good]
        if len(points)<100:continue
        patches.append((points@T[:3,:3].T+T[:3,3],r['source_frame_id'],height,normal[2]))
        heights.append(height);records.append(dict(source_frame_id=r['source_frame_id'],body_floor_height_m=float(height),points=len(points)))
        if (i+1)%200==0:print('ground patches',i+1,'/',len(frames),len(patches),flush=True)
    if not patches:raise ValueError('No measured ground support')
    height=float(np.median(heights));cloud=[];views=[]
    for points,fid,h,nz in patches:
        if abs(h-height)>.15:continue
        p=points.copy();p[:,2]+=height/nz;cloud.append(p);views.append(np.full(len(p),fid,int))
    p=np.concatenate(cloud);view=np.concatenate(views);key=np.c_[np.floor(p[:,:2]/spacing).astype(int),np.rint(p[:,2]/.12).astype(int)]
    order=np.lexsort((view,key[:,2],key[:,1],key[:,0]));key,p,view=key[order],p[order],view[order]
    starts=np.r_[0,np.flatnonzero(np.any(key[1:]!=key[:-1],axis=1))+1,len(key)];centers=[];support_views=[]
    for a,b in zip(starts[:-1],starts[1:]):
        observed=np.unique(view[a:b]);count=len(observed)
        if count<2 or b-a<4 or observed[-1]-observed[0]<minimum_view_frame_gap:continue
        centers.append([(key[a,0]+.5)*spacing,(key[a,1]+.5)*spacing,float(np.median(p[a:b,2]))]);support_views.append(count)
    centers=np.asarray(centers,float)
    if not len(centers):raise ValueError('No multi-view ground cells')
    np.savez_compressed(output/'ground_support.npz',centers=centers,view_counts=support_views,spacing=spacing,body_floor_height_m=height)
    result=dict(schema='observed_multilevel_support_v1',source_profiles_sha256=sha256(profiles),floor_body_height_m=height,
        spacing_m=spacing,cells=len(centers),floor_patch_frames=records,trajectory_edges_used_as_graph=False,
        full_rgbd_source=str(processed_all) if processed_all is not None else None,
        minimum_observation_frame_span=minimum_view_frame_gap,
        provenance='measured RGB-D horizontal floor/tread samples, at least two selected views per cell; nominal support, not contact dynamics')
    atomic_json(output/'manifest.json',result);return result


class SurfaceRoadmap:
    def __init__(self,domain,collision,*,sample_support_height=False):
        self.domain,self.collision=domain,collision
        self.height_offsets=np.array([0.,-domain.half[2]+.001,domain.half[2]-.001]) if sample_support_height else np.array([0.])
        self.points=np.concatenate([domain.centers+np.array([0,0,h]) for h in self.height_offsets]);self.tree=cKDTree(self.points)
        self.edge_cache={};self.states={};self.last={}
        self.grid={}
        for i,p in enumerate(self.points):self.grid.setdefault(tuple(np.floor(p[:2]/domain.spacing).astype(int)),[]).append(i)
        self.atlas=None;self.free_edges=0;self.free_states=0
        self.full_component_tree=None
        self.support_graph=None

    def _support_graph(self):
        """Potential neighbor graph only; all actual edges still need checks."""
        if self.support_graph is None:
            from scipy.sparse import coo_matrix
            radius=np.sqrt(2*self.domain.spacing**2+.23**2)+1e-9
            pairs=self.tree.query_pairs(radius,output_type='ndarray')
            grid=np.floor(self.points[:,:2]/self.domain.spacing).astype(int)
            keep=np.all(abs(grid[pairs[:,0]]-grid[pairs[:,1]])<=1,axis=1)&(abs(self.points[pairs[:,0],2]-self.points[pairs[:,1],2])<=.23)
            a,b=pairs[keep].T;w=np.linalg.norm(self.points[a]-self.points[b],axis=1)
            self.support_graph=coo_matrix((np.r_[w,w],(np.r_[a,b],np.r_[b,a])),shape=(len(self.points),len(self.points))).tocsr()
        return self.support_graph

    def bind_free_atlas(self,atlas,free):
        """Only the identical radius-eroded scene can certify sphere centers."""
        if not np.all(self.collision.body.axes==self.collision.body.reach):raise ValueError('Center atlas requires a spherical body')
        if atlas.radius!=self.collision.body.reach or atlas.padding<self.collision.margin:raise ValueError('Mismatched free certificate radius/margin')
        h=hashlib.sha256()
        for value in [self.collision.means,self.collision.shapes,np.asarray(free['means']),np.asarray(free['covariances']),
                      np.asarray(free['component_ids']),np.r_[atlas.lo,atlas.hi,atlas.radius]]:h.update(value.tobytes())
        if h.hexdigest()!=atlas.fingerprint:raise ValueError('Free atlas and occupied map fingerprints differ')
        self.atlas=atlas;self.edge_cache.clear();self.full_component_tree=None

    def state(self,p):
        if not self.domain(np.r_[p,[0,0,0,1]]):return False
        if self.atlas is not None and self.atlas.containing_segment(p,p) is not None:self.free_states+=1;return True
        return self.collision(np.r_[p,[0,0,0,1]])
    def edge(self,a,b):
        if not self.domain.segment(np.r_[a,[0,0,0,1]],np.r_[b,[0,0,0,1]]):return False
        if self.atlas is not None and self.atlas.containing_segment(a,b) is not None:self.free_edges+=1;return True
        return self.collision(np.r_[a,[0,0,0,1]],np.r_[b,[0,0,0,1]])

    def _endpoint_connections(self,p):
        _,ids=self.tree.query(p,k=min(40*len(self.height_offsets),len(self.points)))
        return {int(i):float(np.linalg.norm(p-self.points[i])) for i in np.atleast_1d(ids) if np.linalg.norm(p-self.points[i])<=.75 and self.edge(p,self.points[i])}
    def route(self,start,goal,timeout=180.):
        self.last=dict(status='searching',expanded=0,known_edges=len(self.edge_cache));tick=time.monotonic();before=(self.free_edges,self.free_states)
        try:
            path=self._route(start,goal,timeout);self.last['status']='connected';return path
        except (ValueError,TimeoutError) as exc:
            self.last.update(status='failed',reason=str(exc));raise
        finally:self.last.update(elapsed_s=time.monotonic()-tick,known_edges=len(self.edge_cache),
            certified_free_edges=self.free_edges-before[0],certified_free_states=self.free_states-before[1])

    def _route(self,start,goal,timeout):
        start,goal=np.asarray(start),np.asarray(goal);tick=time.monotonic()
        if not self.state(start):raise ValueError('Exact capture start blocked or unsupported')
        if not self.state(goal):raise ValueError('Requested goal blocked or unsupported')
        first,last=self._endpoint_connections(start),self._endpoint_connections(goal)
        if not first or not last:raise ValueError('No certified global-ground endpoint connector')
        start_key=tuple(map(float,start))
        cached=self.full_component_tree
        if cached is not None and cached[0]==start_key:
            cost,parent=cached[1:];self.last.update(component_cache_hit=True,cached_component_nodes=len(cost))
            feasible=[i for i in last if i in cost]
            if not feasible:raise ValueError('No certified path in global observed-ground graph (cached exhaustive component)')
            end=min(feasible,key=lambda i:(cost[i]+last[i],i))
            return self._finish_path(start,goal,end,parent)
        from scipy.sparse.csgraph import dijkstra
        graph=self._support_graph()
        # Removing occupied obstacles gives a SUPERGRAPH of feasible search
        # edges. Its goal distance is therefore an admissible, consistent
        # lower bound, not a weighted/optimistically accepted collision check.
        heuristic=dijkstra(graph,directed=False,indices=np.array(sorted(last),int),min_only=True)+min(last.values())
        self.last.update(heuristic='support-only graph lower bound; occupied tests retained',support_graph_edges=int(graph.nnz//2))
        if not any(np.isfinite(heuristic[i]) for i in first):raise ValueError('No support-only graph connection to this goal; not an occupied-component cache')
        cost=dict(first);parent={i:None for i in first};heap=[(g+heuristic[i],g,i) for i,g in first.items()];heapq.heapify(heap)
        best=float('inf');end=None;expanded=0
        while heap:
            f,g,i=heapq.heappop(heap)
            if np.isfinite(best) and f>=best:break
            if g>cost[i]+1e-10:continue
            if time.monotonic()-tick>timeout:raise TimeoutError('Global ground-search budget, not proof of no path')
            expanded+=1
            self.last['expanded']=expanded
            if i in last and g+last[i]<best:best=g+last[i];end=i
            a,b=graph.indptr[i:i+2]
            for j,w in zip(graph.indices[a:b],graph.data[a:b]):
                ng=g+float(w)
                if ng>=cost.get(j,float('inf')):continue
                key=tuple(sorted([i,j]))
                if key not in self.edge_cache:self.edge_cache[key]=self.edge(self.points[i],self.points[j])
                if not self.edge_cache[key]:continue
                cost[j]=ng;parent[j]=i;heapq.heappush(heap,(ng+heuristic[j],ng,j))
        self.last=dict(expanded=expanded,known_edges=len(self.edge_cache),elapsed_s=time.monotonic()-tick)
        if end is None:
            # Only an EXHAUSTED search proves this finite graph component.
            # A time-budget exception must never populate a negative cache.
            self.full_component_tree=(start_key,cost,parent)
            raise ValueError('No certified path in global observed-ground graph')
        return self._finish_path(start,goal,end,parent)

    def _finish_path(self,start,goal,end,parent):
        ids=[]
        while end is not None:ids.append(end);end=parent[end]
        path=np.vstack([start,self.points[ids[::-1]],goal]);reduced=[path[0]];i=0
        while i<len(path)-1:
            j=i+1
            while j+1<len(path) and np.linalg.norm(path[j+1]-path[i])<1. and self.edge(path[i],path[j+1]):j+=1
            reduced.append(path[j]);i=j
        poses=np.c_[reduced,np.tile([0,0,0,1],(len(reduced),1))]
        return self.domain.split_support_route(poses)[0][:,:3]


def support_topology(folder):
    """Support connectivity diagnostic, explicitly BEFORE occupied checks."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    folder=Path(folder);z=np.load(folder/'ground_support.npz');points=z['centers'];spacing=float(z['spacing']);grid={}
    for i,p in enumerate(points):grid.setdefault(tuple(np.floor(p[:2]/spacing).astype(int)),[]).append(i)
    a=[];b=[]
    for key,ids in sorted(grid.items()):
        for dx,dy in [(0,0),(0,1),(1,-1),(1,0),(1,1)]:
            for i in ids:
                for j in grid.get((key[0]+dx,key[1]+dy),[]):
                    if i!=j and abs(points[i,2]-points[j,2])<=.23:a.append(i);b.append(j)
    matrix=coo_matrix((np.ones(len(a),bool),(a,b)),shape=(len(points),len(points))).tocsr()
    count,label=connected_components(matrix,directed=False);sizes=np.bincount(label);start=int(np.linalg.norm(points,axis=1).argmin());order=np.argsort(-sizes,kind='stable')
    result=dict(no_occupied_collision_yet=True,ground_support_components=count,largest=sizes[order[:10]].tolist(),
        start_component_cells=int(sizes[label[start]]),start_component_id=int(label[start]))
    if count>=2:
        first=np.flatnonzero(label==order[0]);second=np.flatnonzero(label==order[1]);distance,nearest=cKDTree(points[second]).query(points[first]);i=int(distance.argmin())
        result['closest_major_components']=dict(distance_m=float(distance[i]),a=points[first[i]].tolist(),b=points[second[nearest[i]]].tolist())
    np.savez_compressed(folder/'topology.npz',labels=label);atomic_json(folder/'topology.json',result);return result
