#!/usr/bin/env python3
"""HRM official assets + non-pipe fixtures -> actual depth-integrated GMMap.

Meshes / solid membership are sensor and benchmark-construction inputs only.
Planners receive only the native map; original mesh is an independent validator.
"""
import argparse,json,time,subprocess
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from gmmapro.navigation.ompl_common import save,sha,ray_scene,distance
from gmmapro.navigation.se3_body import EllipsoidBody,SE3Collision
from gmmapro.navigation.se3_planner import SE3MeshValidator
from gmmapro.navigation.pose_spline_contract import WorkspacePoseDomain

ROOT=Path(__file__).resolve().parents[1]
HRM=Path('/data/external/navigation_references/hrm')
AXES=[.28,.12,.10]
FIXTURES=['offset_doors','alternating_gates','s_bend','slalom_columns','staggered_shelves','double_window','tilted_window','split_rejoin']


def geometry(name):
    import open3d as o3d
    parts=[];source={};lo=np.zeros(3);hi=np.array([10.,6.,3.])
    def box(c,size):parts.append(dict(a=(np.array(size)/2).tolist(),eps=[.05,.05],c=c,R=np.eye(3).tolist(),box=True))
    if name.startswith('HRM_'):
        kind=name[4:];base=HRM/'resources/3D';rows={}
        for role in ['arena','obstacle']:
            path=base/f'env_superquadrics_{kind}_3D_{role}.csv';rows[role]=np.atleast_2d(np.loadtxt(path,delimiter=','));source[str(path)]=sha(path)
        arena=rows['arena'][0];scale=10/(2*max(arena[:3]));offset=arena[5:8]-arena[:3]
        hi=2*arena[:3]*scale
        for x in rows['obstacle']:
            axis=x[8:11];R=Rotation.from_rotvec(axis/np.linalg.norm(axis)*x[11]).as_matrix()
            parts.append(dict(a=(x[:3]*scale).tolist(),eps=x[3:5].tolist(),c=((x[5:8]-offset)*scale).tolist(),R=R.tolist()))
        arena_part=dict(a=(arena[:3]*scale).tolist(),eps=arena[3:5].tolist(),c=((arena[5:8]-offset)*scale).tolist(),R=np.eye(3).tolist())
    else:
        arena_part=dict(a=(hi/2).tolist(),eps=[.05,.05],c=(hi/2).tolist(),R=np.eye(3).tolist(),box=True)
        def gate(x,center,width=.55):
            for low,high in [(0,center-width/2),(center+width/2,6)]:
                if high>low:box([x,(low+high)/2,1.5],[.2,high-low,3])
        if name=='offset_doors':gate(3,1.8,.7);gate(7,4.2,.7)
        elif name=='alternating_gates':
            for x,y in [(2.5,1.5),(5,4.5),(7.5,1.5)]:gate(x,y,.65)
        elif name=='s_bend':box([3.5,2.2,1.5],[.3,4.4,3]);box([6.5,3.8,1.5],[.3,4.4,3])
        elif name=='slalom_columns':
            for x in [2.5,5,7.5]:
                for y in [1,3,5]:parts.append(dict(a=[.45,.65,1.5],eps=[1,1],c=[x,y,1.5],R=np.eye(3).tolist()))
        elif name=='staggered_shelves':
            for x,y in [(2.5,1.9),(5,4.1),(7.5,1.9)]:box([x,y,1.5],[1.,3.8,3.])
        elif name in ['double_window','tilted_window']:
            for x,z in [(3.3,.8),(6.6,2.2)]:
                gap_y=.70;gap_z=.42
                for low,high in [(0,3-gap_y/2),(3+gap_y/2,6)]:box([x,(low+high)/2,1.5],[.2,high-low,3])
                for low,high in [(0,z-gap_z/2),(z+gap_z/2,3)]:box([x,3,(low+high)/2],[.2,gap_y,high-low])
            if name=='tilted_window':
                # Whole scene rigid rotation: real three-axis body problem,
                # same aperture difficulty, not a gravity-constrained task.
                R=Rotation.from_euler('x',25,degrees=True).as_matrix()
                for p in parts:p['c']=((np.array(p['c'])-hi/2)@R.T+hi/2).tolist();p['R']=R.tolist();p.pop('box',None)
        else:
            box([5,3,1.5],[4,1.7,3]);box([2.4,1.2,1.5],[.25,2.4,3]);box([7.6,4.8,1.5],[.25,2.4,3])
    def mesh(p):
        if p.get('box'):
            m=o3d.geometry.TriangleMesh.create_box(*(2*np.array(p['a'])));m.translate(-np.array(p['a']))
        else:
            u,v=np.meshgrid(np.linspace(-np.pi/2,np.pi/2,33),np.linspace(-np.pi,np.pi,65))
            f=lambda x,e:np.sign(x)*abs(x)**e
            x=np.stack([p['a'][0]*f(np.cos(u),p['eps'][0])*f(np.cos(v),p['eps'][1]),
                        p['a'][1]*f(np.cos(u),p['eps'][0])*f(np.sin(v),p['eps'][1]),p['a'][2]*f(np.sin(u),p['eps'][0])],-1).reshape(-1,3)
            ids=np.arange(65*33).reshape(65,33);a=ids[:-1,:-1].ravel();b=ids[1:,:-1].ravel();c=ids[1:,1:].ravel();d=ids[:-1,1:].ravel()
            m=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(x),o3d.utility.Vector3iVector(np.vstack([np.c_[a,b,c],np.c_[a,c,d]])))
        m.rotate(np.array(p['R']),center=[0,0,0]);m.translate(p['c']);return m
    scene=mesh(arena_part)
    for p in parts:scene+=mesh(p)
    scene.remove_degenerate_triangles();tri=np.asarray(scene.vertices)[np.asarray(scene.triangles)]
    def inside(points,p):
        xyz=np.abs((points-np.array(p['c']))@np.array(p['R'])/np.array(p['a']))
        if p.get('box'):return np.all(xyz<1,axis=1)
        e1,e2=p['eps'];return (xyz[:,0]**(2/e2)+xyz[:,1]**(2/e2))**(e2/e1)+xyz[:,2]**(2/e1)<1
    def valid(points):
        ok=inside(points,arena_part)
        for p in parts:ok&=~inside(points,p)
        return ok
    return tri,lo,hi,valid,dict(parts=parts,arena=arena_part,source=source)


def prepare(root,name,views=160):
    import open3d as o3d
    from gmmapro.backends.gmmap_instance import load_native_module,native_config_from_camera
    out=root/name;out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():return
    tri,lo,hi,solid_valid,meta=geometry(name);save(out/'geometry.json',meta);np.savez_compressed(out/'mesh.npz',triangles=tri)
    rayscene=ray_scene(tri);rng=np.random.default_rng(2701)
    pool=rng.uniform(lo+.3,hi-.3,(20000,3));pool=pool[solid_valid(pool)]
    pool=pool[distance(rayscene,pool)>.20]
    assert len(pool)>100
    native=load_native_module();w,h=128,96;K=np.array([[64,0,63.5],[0,64,47.5],[0,0,1.]])
    cfg=native_config_from_camera(h,w,K,20.,2,minimum_lines=2,minimum_pixels=20,min_gaussian_length=.08,native_module=native)
    mapper=native.InstanceMap(cfg);yy,xx=np.mgrid[:h,:w];camera=np.stack([(xx-cfg.cx)/cfg.fx,(yy-cfg.cy)/cfg.fy,np.ones_like(xx)],-1)
    depths=[];poses=[];cloud=[];times=[];tick=time.perf_counter()
    for i in range(views):
        origin=pool[(i*251+19)%len(pool)];target=pool[(i*353+711)%len(pool)]
        f=target-origin;f/=np.linalg.norm(f);up=np.array([0.,0.,1.]) if abs(f[2])<.95 else np.array([0.,1.,0.]);right=np.cross(f,up);right/=np.linalg.norm(right);R=np.stack([right,np.cross(f,right),f],1)
        directions=camera@R.T;rays=np.concatenate([np.broadcast_to(origin,directions.shape),directions],-1).astype(np.float32)
        d=rayscene.cast_rays(o3d.core.Tensor(rays),nthreads=2)['t_hit'].numpy();d=np.where(np.isfinite(d)&(d>.02)&(d<20),d,0).astype(np.float32)
        T=np.eye(4,dtype=np.float32);T[:3,:3]=R;T[:3,3]=origin
        t=time.perf_counter();mapper.integrate_depth(d,T);times.append(time.perf_counter()-t)
        depths.append(d);poses.append(T);cloud.append((origin+directions*d[:,:,None])[d>0][::4])
    mapper.save(str(out/'map.gmmap'));counts={}
    for occupied in [True,False]:
        rows=mapper.query_components(np.full(3,-1e4,np.float32),np.full(3,1e4,np.float32),occupied)
        rows=[x for x in rows if x['covariance_factor_valid']];f=np.asarray([x['covariance_factor'] for x in rows]).reshape(-1,3,3)
        kind='occupied' if occupied else 'free';counts[kind]=len(rows)
        np.savez_compressed(out/(kind+'_geometry.npz'),means=np.asarray([x['mean'] for x in rows]).reshape(-1,3),covariances=f@f.transpose(0,2,1),component_ids=np.asarray([x['component_id'] for x in rows],np.uint64))
    np.savez_compressed(out/'observations.npz',depth=depths,poses=poses);np.savez_compressed(out/'observed_points.npz',points=np.vstack(cloud))
    body=EllipsoidBody(AXES);occ=np.load(out/'occupied_geometry.npz');collision=SE3Collision(body,occ['means'],occ['covariances']*4)
    validator=SE3MeshValidator(tri,body,lo,hi);domain=WorkspacePoseDomain(body,lo,hi);tasks=[];audit=dict(endpoint_rejected=0,straight_rejected=0,pair_attempts=0)
    # Pre-run task construction: uniform endpoints, shared physical validity,
    # blocked straight motion, no planner success/route selection or GT route.
    for attempt in range(5000):
        audit['pair_attempts']+=1;s,g=pool[rng.choice(len(pool),2,replace=False)]
        if np.linalg.norm(g-s)<3:continue
        a=np.r_[s,[0,0,0,1]];b=np.r_[g,[0,0,0,1]]
        if not all(domain(p) and collision(p) and validator.segment(p,p) for p in [a,b]):audit['endpoint_rejected']+=1;continue
        if validator.segment(a,b):audit['straight_rejected']+=1;continue
        tasks.append(dict(task=len(tasks),start=a.tolist(),goal=b.tolist(),kind='nonstraight_shared_valid_endpoints',reference_straight=False))
        if len(tasks)==4:break
    # Missing tasks are explicit failure, never silently reduce denominator.
    save(out/'tasks.json',dict(tasks=tasks,expected=4,audit=audit,bounds=dict(lo=lo.tolist(),hi=hi.tolist()),body_axes=AXES,
        note='common map-valid endpoints define planning task; no connectivity filtering; not a map-fidelity comparison'))
    save(out/'manifest.json',dict(scene=name,source_kind='HRM official asset adapted to single ellipsoid' if name.startswith('HRM_') else 'prespecified constructed stress fixture',
        script_sha256=sha(__file__),native_binding_sha256=sha(native.__file__),hrm_commit=subprocess.check_output(['git','-C',str(HRM),'rev-parse','HEAD'],text=True).strip(),
        source=meta['source'],views=views,components=counts,build_s=time.perf_counter()-tick,integration_s=times,
        native_config={k:getattr(cfg,k) for k in dir(cfg) if not k.startswith('_')},map_bytes=(out/'map.gmmap').stat().st_size,
        task_complete=len(tasks)==4,units='normalized HRM extent10; constructed fixture coordinate units',synthetic_depth_online_native_integration=True))
    print(name,counts,'tasks',len(tasks),'seconds',time.perf_counter()-tick,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/navigation-narrow-v1/inputs'));p.add_argument('--scenes');a=p.parse_args()
    names=a.scenes.split(',') if a.scenes else ['HRM_'+x for x in ['sparse','cluttered','maze','home','narrow']]+FIXTURES
    for name in names:prepare(a.root,name)
