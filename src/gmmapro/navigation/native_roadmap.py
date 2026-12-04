"""Model-certified spherical-body roadmap, independent of instances/semantics.

This is a controlled native-field experiment, not HRM/Splat-Nav reproduction.
Free-region certificates accelerate the same field checker, without changing
the occupancy/unknown policy. No physical or nonholonomic safety claim.
"""
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components


class VerifiedEllipsoidCells:
    """Anisotropic native free shapes, shrunk only to satisfy field certificates."""
    def __init__(self,means,shapes,component_ids):
        self.means=np.asarray(means,float).reshape(-1,3)
        self.shapes=np.asarray(shapes,float).reshape(-1,3,3)
        self.component_ids=np.asarray(component_ids,np.uint64)
        if (len(self.means)!=len(self.shapes) or len(self.means)!=len(self.component_ids)
            or not np.isfinite(self.means).all() or not np.isfinite(self.shapes).all()
            or not np.allclose(self.shapes,self.shapes.swapaxes(1,2))
            or (len(self.shapes) and np.linalg.eigvalsh(self.shapes).min()<=0)):
            raise ValueError('finite SPD cells and matching IDs required')
        self.inverse=np.linalg.inv(self.shapes)
        self.minimum_axis=np.sqrt(np.linalg.eigvalsh(self.shapes)[:,0])

    def covers(self,a,b,body_radius):
        a,b=np.asarray(a,float),np.asarray(b,float);v=b-a
        rho=1-body_radius/self.minimum_axis
        keep=rho>0
        if not np.any(keep):return False
        inverse=self.inverse[keep]/rho[keep,None,None]**2;d=a-self.means[keep]
        quadratic=np.einsum('i,nij,j->n',v,inverse,v)
        linear=np.einsum('ni,nij,j->n',d,inverse,v)
        constant=np.einsum('ni,nij,nj->n',d,inverse,d)-1
        if np.linalg.norm(v)<1e-12:return bool(np.any(constant<0))
        discriminant=linear**2-quadratic*constant
        ok=discriminant>0
        half=np.sqrt(discriminant[ok]);q=quadratic[ok];l=linear[ok]
        intervals=sorted(zip((-l-half)/q,(-l+half)/q));end=0.
        for lower,upper in intervals:
            if upper<0:continue
            if lower>end:return False
            end=max(end,float(upper))
            if end>=1:return True
        return False


def native_verified_cells(field,points,*,body_radius=.1,cap=64):
    ids=np.flatnonzero(field.free&field.valid)
    if not len(ids):
        cells=VerifiedEllipsoidCells([],[],[]);cells.field_fingerprint=field.fingerprint
        return cells,[]
    _,near=cKDTree(field.means[ids]).query(points)
    selected=np.unique(ids[near])
    if len(selected)>cap:selected=selected[np.linspace(0,len(selected)-1,cap).astype(int)]
    means=[];shapes=[];component_ids=[];records=[]
    for index in selected:
        accepted=False;attempts=[]
        for scale in (1.,.5,.25,.125):
            shape=field.covs[index]*scale**2
            if np.sqrt(np.linalg.eigvalsh(shape)[0])<=body_radius:break
            cert=field.certify_ellipsoid(field.means[index],shape,max_depth=8)
            attempts.append(dict(scale=scale,**cert))
            if cert['certified']:
                means.append(field.means[index]);shapes.append(shape);component_ids.append(field.ids[index]);accepted=True;break
        records.append(dict(component_id=int(field.ids[index]),accepted=accepted,attempts=attempts))
    cells=VerifiedEllipsoidCells(means,shapes,component_ids)
    cells.field_fingerprint=field.fingerprint
    return cells,records


def cover_segment_by_balls(a,b,centers,radii):
    """Entire center segment inside union of eroded, certified spherical cells."""
    a,b=np.asarray(a,float),np.asarray(b,float);v=b-a;vv=float(v@v)
    centers=np.asarray(centers,float).reshape(-1,3);radii=np.asarray(radii,float)
    if len(centers)!=len(radii):raise ValueError('cell count')
    keep=radii>0;centers=centers[keep];radii=radii[keep]
    if not len(centers):return False
    delta=a-centers
    if vv<1e-24:return bool(np.any(np.sum(delta**2,axis=1)<radii**2))
    projection=-(delta@v)/vv
    distance2=np.maximum(0,np.sum(delta**2,axis=1)-(delta@v)**2/vv)
    ok=distance2<radii**2
    half=np.sqrt(np.maximum(0,(radii[ok]**2-distance2[ok])/vv))
    intervals=sorted(zip(projection[ok]-half,projection[ok]+half));end=0.
    for lower,upper in intervals:
        if upper<0:continue
        if lower>end:return False
        end=max(end,float(upper))
        if end>=1:return True
    return False


def certify_field_segment(field,a,b,body_radius,*,max_depth=10,cells=None,region_depth=8):
    calls=0;reuse=0
    def visit(start,end,depth):
        nonlocal calls,reuse
        covered=(cells.covers(start,end,body_radius) if isinstance(cells,VerifiedEllipsoidCells)
                 else cells is not None and cover_segment_by_balls(start,end,cells[0],cells[1]-body_radius))
        if covered:
            reuse+=1;return True
        center=(start+end)/2;radius=np.linalg.norm(end-start)/2+body_radius
        bound=field.bound_ball(center,radius);calls+=1
        if bound.accepted:return True
        if bound.reason=='invalid_native_component':return False
        if depth>=max_depth:
            # One large ball's componentwise lower bound can be excessively
            # conservative when different free Gaussians cover different parts.
            refined=field.certify_ellipsoid(center,np.eye(3)*radius**2,max_depth=region_depth)
            calls+=refined['checks'];return refined['certified']
        # An unsafe midpoint is a necessary failure; avoids expanding an entire
        # binary tree when the body genuinely has insufficient evidence there.
        point=field.bound_ball(center,body_radius);calls+=1
        if not point.accepted:
            refined=field.certify_ellipsoid(center,np.eye(3)*body_radius**2,max_depth=region_depth)
            calls+=refined['checks']
            if not refined['certified']:return False
        return visit(start,center,depth+1) and visit(center,end,depth+1)
    ok=visit(np.asarray(a,float),np.asarray(b,float),0)
    return dict(certified=bool(ok),field_calls=calls,cell_hits=reuse)


def build_roadmap(field,nodes,*,body_radius=.1,neighbors=8,max_edge=10.,use_cells=False,native_cells=False):
    tick=time.perf_counter();nodes=np.asarray(nodes,float).reshape(-1,3)
    valid=np.array([field.bound_ball(p,body_radius).accepted or
        field.certify_ellipsoid(p,np.eye(3)*body_radius**2,max_depth=8)['certified'] for p in nodes])
    ids=np.flatnonzero(valid);points=nodes[ids]
    radii=np.zeros(len(points));cell_tick=time.perf_counter()
    records=[]
    if use_cells and not native_cells:
        for i,p in enumerate(points):
            for radius in (.15,.3,.6,1.2):
                if field.bound_ball(p,radius).accepted:radii[i]=radius
                else:break
    cells=(points,radii) if use_cells else None
    if native_cells:
        cells,records=native_verified_cells(field,points,body_radius=body_radius)
    cell_s=time.perf_counter()-cell_tick
    pairs=set();tree=cKDTree(points)
    for i,p in enumerate(points):
        _,js=tree.query(p,k=min(neighbors+1,len(points)))
        for j in np.atleast_1d(js):
            if i!=j and np.linalg.norm(p-points[j])<=max_edge:pairs.add(tuple(sorted((i,int(j)))))
    edges=[];calls=hits=0;edge_rows=[]
    for i,j in sorted(pairs):
        cert=certify_field_segment(field,points[i],points[j],body_radius,cells=cells)
        calls+=cert['field_calls'];hits+=cert['cell_hits']
        edge_rows.append(dict(i=int(ids[i]),j=int(ids[j]),**cert))
        if cert['certified']:edges.append((int(ids[i]),int(ids[j]),float(np.linalg.norm(points[i]-points[j]))))
    ij=[(i,j) for i,j,d in edges]+[(j,i) for i,j,d in edges]
    values=[d for i,j,d in edges]*2
    graph=csr_matrix((values,tuple(np.asarray(ij,int).T)) if ij else (len(nodes),len(nodes)),shape=(len(nodes),len(nodes)))
    components,labels=connected_components(graph,directed=False)
    return graph,dict(build_s=time.perf_counter()-tick,cell_build_s=cell_s,valid_nodes=int(valid.sum()),
        total_nodes=len(nodes),edges=len(edges),candidate_edges=len(pairs),field_calls=calls,
        cell_hits=hits,cells=len(cells.means) if native_cells else int((radii>0).sum()),native_cell_records=records,
        graph_bytes=int(graph.data.nbytes+graph.indices.nbytes+graph.indptr.nbytes),
        cell_bytes=int(cells.means.nbytes+cells.shapes.nbytes+cells.component_ids.nbytes) if native_cells else int(points.nbytes+radii.nbytes) if use_cells else 0,
        components=int(components),largest_component=int(np.bincount(labels).max()),
        valid_mask=valid.tolist(),edge_rows=edge_rows),cells


def query_roadmap(graph,nodes,start,goal):
    tick=time.perf_counter();dist,pre=dijkstra(graph,indices=start,return_predecessors=True)
    ok=bool(np.isfinite(dist[goal]));path=[]
    if ok:
        at=int(goal);path=[at]
        while at!=start:
            at=int(pre[at]);path.append(at)
        path.reverse()
    return dict(success=ok,path_ids=path,path=np.asarray(nodes)[path].tolist(),
        path_length=float(dist[goal]) if ok else None,query_s=time.perf_counter()-tick,
        straight_distance=float(np.linalg.norm(nodes[start]-nodes[goal])),
        goal_position_error=0. if ok else None,
        status='model_certified_polyline' if ok else 'no_graph_path')
