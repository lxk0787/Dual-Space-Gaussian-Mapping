#!/usr/bin/env python3
"""Complete assets -> calibrated depth -> indoor native occupied/free map.

No planning outcome, constructive witness or GT semantic information is used
to select cameras or change geometry. Original assets remain unmodified.
"""
import argparse,inspect,json,runpy,subprocess,time,shutil
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from gmmapro.navigation.ompl_common import save,sha,ray_scene,distance
from gmmapro.navigation.narrow_benchmark import valid_centers
from gmmapro.navigation.native_evidence import NativeEvidenceField
from gmmapro.backends.gmmap_instance import native_config_from_camera,load_native_module

REPO=Path(__file__).resolve().parents[1]

def indoor_parameters():
    namespace=runpy.run_path(str(REPO/'scripts/run-replica-benchmark.py'))
    preset=namespace['GMMAP_PRESETS']['three_branch_indoor_v1']
    params={}
    for name,p in inspect.signature(native_config_from_camera).parameters.items():
        if name in ['height','width','intrinsics','max_depth_m','num_threads','native_module','use_cuda']:continue
        params[name]=preset.get('gmmap_'+name,p.default)
    return params

def build(args):
    import open3d as o3d
    source=args.source/args.scene;out=args.root/'inputs'/args.scene;out.mkdir(parents=True,exist_ok=True)
    params=indoor_parameters();contract=dict(source_mesh_sha256=sha(source/'mesh.npz'),source_tasks_sha256=sha(source/'tasks.json'),
        preset='three_branch_indoor_v1',parameters=params,width=args.width,height=args.height,views=args.views,
        generator_sha256=sha(__file__),preset_source_sha256=sha(REPO/'scripts/run-replica-benchmark.py'))
    if (out/'manifest.json').exists():
        assert json.loads((out/'manifest.json').read_text())['contract']==contract;return
    packet=json.loads((source/'tasks.json').read_text());meta=json.loads((source/'geometry.json').read_text());tri=np.load(source/'mesh.npz')['triangles']
    reuse=args.reuse_root/'inputs'/args.scene if args.reuse_root else None
    if reuse and (reuse/'manifest.json').exists():
        previous=json.loads((reuse/'manifest.json').read_text());old=previous['contract']
        same=all(old[k]==contract[k] for k in ['preset','parameters','width','height','views','preset_source_sha256'])
        if same and np.array_equal(np.load(reuse/'mesh.npz')['triangles'],tri):
            for name in ['scene_complete.ply','scene_complete.obj','map.gmmap','field.json','occupied_geometry.npz','free_geometry.npz','observed_surface.ply','observed_points.npz','coverage.json','observations']:
                target=out/name
                if not target.exists():target.symlink_to(reuse/name,target_is_directory=(reuse/name).is_dir())
            np.savez_compressed(out/'mesh.npz',triangles=tri);save(out/'geometry.json',meta);save(out/'tasks.json',packet)
            previous.update(contract=contract,reused_geometry_from=str(reuse),original_mapping_contract=old,
                            reused_manifest_sha256=sha(reuse/'manifest.json'))
            save(out/'manifest.json',previous);print(args.scene,'identical geometry/map reused',flush=True);return
    lo,hi=np.array(packet['bounds']['lo']),np.array(packet['bounds']['hi'])
    # Complete original asset, including outer solids. Not just Gaussian centers.
    mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(tri.reshape(-1,3)),o3d.utility.Vector3iVector(np.arange(tri.size//3).reshape(-1,3)))
    mesh.compute_vertex_normals();assert o3d.io.write_triangle_mesh(str(out/'scene_complete.ply'),mesh)
    assert o3d.io.write_triangle_mesh(str(out/'scene_complete.obj'),mesh)
    np.savez_compressed(out/'mesh.npz',triangles=tri);save(out/'geometry.json',meta);save(out/'tasks.json',packet)
    scene=ray_scene(tri);rng=np.random.default_rng(20261028)
    pool=rng.uniform(lo+.20,hi-.20,(30000,3));pool=pool[valid_centers(pool,meta)];pool=pool[distance(scene,pool)>.20]
    if meta.get('camera_height_m') is not None:
        pool[:,2]=float(meta['camera_height_m']);pool=pool[valid_centers(pool,meta)];pool=pool[distance(scene,pool)>.20]
    assert len(pool)>=args.views
    # Greedy spatial camera coverage, independent of navigation start/goal.
    origins=[];minimum=np.full(len(pool),np.inf);index=int(np.argmin(np.linalg.norm(pool-(lo+hi)/2,axis=1)))
    for _ in range((args.views+5)//6):
        origins.append(pool[index]);minimum=np.minimum(minimum,np.linalg.norm(pool-pool[index],axis=1));index=int(np.argmax(minimum))
    axes=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]],float)
    native=load_native_module();h,w=args.height,args.width;K=np.array([[w/2,0,(w-1)/2],[0,w/2,(h-1)/2],[0,0,1.]])
    max_depth=float(np.linalg.norm(hi-lo)+1)
    cfg=native_config_from_camera(h,w,K,max_depth,2,native_module=native,**params);mapper=native.InstanceMap(cfg)
    yy,xx=np.mgrid[:h,:w];camera=np.stack([(xx-cfg.cx)/cfg.fx,(yy-cfg.cy)/cfg.fy,np.ones_like(xx)],-1)
    observations=out/'observations';observations.mkdir(exist_ok=True);cloud=[];frames=[];tick=time.perf_counter();observed_triangles=set()
    for i in range(args.views):
        origin=origins[i//6];f=axes[i%6];up=np.array([0.,0.,1.]) if abs(f[2])<.95 else np.array([0.,1.,0.])
        right=np.cross(f,up);right/=np.linalg.norm(right);R=np.stack([right,np.cross(f,right),f],1)
        directions=camera@R.T;rays=np.concatenate([np.broadcast_to(origin,directions.shape),directions],-1).astype(np.float32)
        hits=scene.cast_rays(o3d.core.Tensor(rays),nthreads=2);d=hits['t_hit'].numpy();valid=np.isfinite(d)&(d>.02)&(d<max_depth)
        d=np.where(valid,d,0).astype(np.float32);T=np.eye(4,dtype=np.float32);T[:3,:3]=R;T[:3,3]=origin
        t=time.perf_counter();mapper.integrate_depth(d,T);elapsed=time.perf_counter()-t
        frame=observations/f'{i:04d}.npz';np.savez_compressed(frame,depth=d,pose=T,intrinsics=K)
        observed_triangles.update(int(j) for j in np.unique(hits['primitive_ids'].numpy()[valid]))
        xyz=(origin+directions*d[:,:,None])[valid][::16];cloud.append(xyz)
        frames.append(dict(frame=i,path=str(frame),sha256=sha(frame),integration_s=elapsed,valid_pixels=int(valid.sum())))
        if i%12==0:save(out/'progress.json',dict(frame=i,total=args.views,seconds=time.perf_counter()-tick));print(args.scene,i,args.views,flush=True)
    mapper.save(str(out/'map.gmmap'));rows=[];counts={}
    for occupied,name in [(True,'occupied'),(False,'free')]:
        rr=mapper.query_components(np.full(3,-1e5,np.float32),np.full(3,1e5,np.float32),occupied);rows+=rr;counts[name]=len(rr)
        if not occupied:assert all(not r.get('instance_evidence') for r in rr)
        valid=[r for r in rr if r['covariance_factor_valid']];f=np.array([r['covariance_factor'] for r in valid]).reshape(-1,3,3)
        np.savez_compressed(out/f'{name}_geometry.npz',means=np.array([r['mean'] for r in valid]).reshape(-1,3),covariances=f@f.transpose(0,2,1),component_ids=np.array([r['component_id'] for r in valid],np.uint64))
    # Keep every native component, even invalid ones (unknown), with weights and
    # R-tree supports. Covariance factors mirror existing audited native export.
    serial=[]
    for r in sorted(rows,key=lambda x:x['component_id']):
        f=np.array(r['covariance_factor']);valid=bool(r['covariance_factor_valid'])
        serial.append(dict(component_id=int(r['component_id']),is_free=bool(r['is_free']),mean=np.asarray(r['mean']).tolist(),
            covariance=(f@f.T if valid else np.zeros((3,3))).tolist(),mixture_weight=float(r['mixture_weight']),
            bounds_min=np.asarray(r['bounds_min']).tolist(),bounds_max=np.asarray(r['bounds_max']).tolist(),_native_factor_failed=not valid))
    save(out/'field.json',dict(revision=sha(out/'map.gmmap'),rows=serial,representation='full native occupied/free weighted field; invalid components remain unknown'))
    points=np.vstack(cloud);cloud_o3d=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points));cloud_o3d=cloud_o3d.voxel_down_sample(.02)
    assert o3d.io.write_point_cloud(str(out/'observed_surface.ply'),cloud_o3d);points=np.asarray(cloud_o3d.points);np.savez_compressed(out/'observed_points.npz',points=points)
    # Independent surface coverage audit in workspace. Unseen/internal surfaces
    # are NOT silently removed: both full-asset and observed-face statistics.
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
    ids=rng.choice(len(tri),200000,p=area/area.sum());uv=rng.uniform(size=(len(ids),2));uv[uv.sum(1)>1]=1-uv[uv.sum(1)>1]
    samples=tri[ids,0]+uv[:,:1]*(tri[ids,1]-tri[ids,0])+uv[:,1:]*(tri[ids,2]-tri[ids,0])
    inside=np.all((samples>=lo-1e-6)&(samples<=hi+1e-6),axis=1);samples=samples[inside];ids=ids[inside]
    dist,_=cKDTree(points).query(samples);seen=np.isin(ids,list(observed_triangles))
    coverage={str(t):float(np.mean(dist<=t)) for t in [.02,.05,.10]}
    save(out/'coverage.json',dict(mesh_triangles=len(tri),observed_triangles=len(observed_triangles),surface_samples_in_workspace=len(samples),
        all_surface_coverage=coverage,observed_face_coverage={str(t):float(np.mean(dist[seen]<=t)) for t in [.02,.05,.10]},
        mean_distance_m=float(dist.mean()),p95_distance_m=float(np.percentile(dist,95)),sampling_seed=20261028,
        note='Complete assets retained; sampled coverage diagnostic only, not proof every surface or free volume was observed'))
    save(out/'manifest.json',dict(contract=contract,native_binding_sha256=sha(native.__file__),native_config={k:getattr(cfg,k) for k in dir(cfg) if not k.startswith('_')},
        components=counts,invalid_components=sum(r['_native_factor_failed'] for r in serial),frames=frames,build_s=time.perf_counter()-tick,
        complete_asset_sha256=sha(out/'scene_complete.ply'),field_sha256=sha(out/'field.json'),map_bytes=(out/'map.gmmap').stat().st_size,
        sensor_model='six cardinal depth views at deterministic spatial camera locations; native online depth integration; no GT route input'))

def main():
    p=argparse.ArgumentParser();p.add_argument('--reuse-root',type=Path);p.add_argument('--source',type=Path,default=Path('/runs/navigation-graded-v1/inputs'));p.add_argument('--root',type=Path,default=Path('/runs/navigation-indoor-field-v1'));p.add_argument('--scene');p.add_argument('--scenes',default='easy_01_single_door,medium_04_serpentine,hard_01_single_door,hard_10_two_storey_dual');p.add_argument('--views',type=int,default=240);p.add_argument('--width',type=int,default=640);p.add_argument('--height',type=int,default=480);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    if a.scene:build(a);return
    def run(scene):
        out=a.root/'inputs'/scene;out.mkdir(parents=True,exist_ok=True)
        command=[__import__('sys').executable,__file__,'--source',str(a.source),'--root',str(a.root),'--scene',scene,'--views',str(a.views),'--width',str(a.width),'--height',str(a.height)]
        if a.reuse_root:command+=['--reuse-root',str(a.reuse_root)]
        with (out/'build.log').open('a') as log:r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        return dict(scene=scene,returncode=r.returncode)
    names=sorted(s.name for s in a.source.iterdir() if (s/'manifest.json').exists()) if a.scenes=='all' else a.scenes.split(',');statuses=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for result in as_completed([pool.submit(run,s) for s in names]):statuses.append(result.result());save(a.root/'build_status.json',statuses);print(statuses[-1],flush=True)
    save(a.root/'build_complete.json',dict(scenes=len(names),failed=[s for s in statuses if s['returncode']]))
    assert not any(s['returncode'] for s in statuses)

if __name__=='__main__':main()
