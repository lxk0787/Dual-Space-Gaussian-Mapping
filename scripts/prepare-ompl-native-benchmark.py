#!/usr/bin/env python3
"""Assimp full triangles -> synthetic first-hit depth -> native GMMap.

Tasks are OMPL-derived controlled fixed-yaw ellipsoid tasks, NOT the original
articulated/SE3 robot benchmark. Units, original task and all adaptations are
recorded. The mesh is used by the sensor and independent evaluator only.
"""
import argparse
import configparser
import subprocess
import time
from pathlib import Path

import numpy as np
from gmmapro.navigation.ompl_common import AXES, distance, gaussian_ply, ray_scene, save, sha


def prepare(root, name, exporter, views=48, episodes=20, width=80, height=60, source_dir=None):
    import open3d as o3d
    from gmmapro.backends.gmmap_instance import load_native_module
    source=Path(source_dir) if source_dir is not None else Path('/data/external/navigation_benchmarks/omplapp/resources/3D')
    # OMPL repeats planner keys to enumerate planner parameter variants. We
    # read only [problem]; repeated [planner] entries must not reject a scene.
    cfgpath=source/(name+'.cfg'); config=configparser.ConfigParser(strict=False);config.read(cfgpath)
    p=config['problem'];out=root/name;out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():
        raise FileExistsError('immutable completed scene '+str(out))
    vec=lambda key:np.array([float(p[key+'.'+a]) for a in 'xyz'])
    lo,hi=vec('volume.min'),vec('volume.max');scale=10./max(hi-lo)
    meshraw=out/'assimp_triangles.bin'
    subprocess.run([str(exporter),str(source/p['world']),str(meshraw)],check=True)
    raw=np.fromfile(meshraw,np.float32).astype(float).reshape(-1,3,3)
    triangles=(raw-lo)*scale;lower=np.zeros(3);upper=(hi-lo)*scale
    np.savez_compressed(out/'mesh.npz',triangles=triangles,source_offset=lo,scale=scale)
    scene=ray_scene(triangles);whitened=ray_scene(triangles/AXES)
    rng=np.random.default_rng(20261021)
    pool=rng.uniform(lower+AXES,upper-AXES,(12000,3))
    pool=pool[distance(whitened,pool/AXES)>1.5]
    if len(pool)<100:raise ValueError('insufficient collision-free task/camera candidates')
    canonical=dict(id=0,kind='OMPL_config_translation_only',start=((vec('start')-lo)*scale).tolist()+[0.],goal=((vec('goal')-lo)*scale).tolist()+[0.])
    packet=[canonical];i=0
    while len(packet)<episodes and i<100000:
        i+=1;s,g=pool[rng.choice(len(pool),2,replace=False)]
        if np.linalg.norm(g-s)<2.:continue
        packet.append(dict(id=len(packet),kind='uniform_mesh_clearance_no_connectivity_filter',start=s.tolist()+[0.],goal=g.tolist()+[0.]))
    if len(packet)!=episodes:raise ValueError('task generation budget exhausted')
    save(out/'tasks.json',dict(protocol='ompl_derived_fixed_yaw_ellipsoid_v1',bounds={'lo':lower.tolist(),'hi':upper.tolist()},robot={'semi_axes':AXES.tolist(),'yaw':0},seeds={str(i):packet for i in range(3)},unique_tasks=episodes,repeats_are_not_independent_tasks=True,original_config=dict(p),asset=str(out/'occupied.ply')))
    from gmmapro.backends.gmmap_instance import native_config_from_camera
    native=load_native_module()
    # Same geometry entry point as the full mapping backend. These remain
    # synthetic normalized-coordinate observations, not a real RGB-D sequence.
    intrinsics=np.array([[width/2,0,(width-1)/2],[0,width/2,(height-1)/2],[0,0,1.]])
    cfg=native_config_from_camera(height,width,intrinsics,20.,2,
        minimum_lines=2,minimum_pixels=20,min_gaussian_length=.2,native_module=native)
    mapper=native.InstanceMap(cfg)
    yy,xx=np.mgrid[:height,:width]
    rays_camera=np.stack([(xx-cfg.cx)/cfg.fx,(yy-cfg.cy)/cfg.fy,np.ones_like(xx)],-1)
    depths=[];poses=[];integrations=[];cloud=[];tick=time.perf_counter()
    for i in range(views):
        origin=pool[(i*251+19)%len(pool)]
        target=pool[(i*353+711)%len(pool)]
        forward=target-origin;forward/=np.linalg.norm(forward)
        up=np.array([0.,0.,1.]) if abs(forward[2])<.95 else np.array([0.,1.,0.])
        right=np.cross(forward,up);right/=np.linalg.norm(right)
        rot=np.stack([right,np.cross(forward,right),forward],axis=1)
        directions=rays_camera@rot.T
        rays=np.concatenate([np.broadcast_to(origin,directions.shape),directions],axis=-1).astype(np.float32)
        depth=scene.cast_rays(o3d.core.Tensor(rays),nthreads=2)['t_hit'].numpy()
        depth=np.where(np.isfinite(depth)&(depth>.02)&(depth<20),depth,0).astype(np.float32)
        pose=np.eye(4,dtype=np.float32);pose[:3,:3]=rot;pose[:3,3]=origin
        t=time.perf_counter();mapper.integrate_depth(depth,pose);integrations.append(time.perf_counter()-t)
        cloud.append((origin+directions*depth[:,:,None])[depth>0]);depths.append(depth);poses.append(pose)
    mapper.save(str(out/'map.gmmap'))
    # The boolean selects one kind; false means FREE ONLY, not all components.
    rows=[]
    for occupied in (True,False):
        rows.extend(mapper.query_components(np.full(3,-1e4,np.float32),np.full(3,1e4,np.float32),occupied))
    counts={};invalid=[]
    for kind,is_free in [('occupied',False),('free',True)]:
        part=[r for r in rows if r['is_free']==is_free and r['covariance_factor_valid']]
        invalid.extend([int(r['component_id']) for r in rows if r['is_free']==is_free and not r['covariance_factor_valid']])
        means=np.asarray([r['mean'] for r in part],float).reshape(-1,3)
        factors=np.asarray([r['covariance_factor'] for r in part],float).reshape(-1,3,3)
        cov=factors@factors.transpose(0,2,1)
        np.savez_compressed(out/(kind+'_geometry.npz'),means=means,covariances=cov,component_ids=np.asarray([r['component_id'] for r in part],np.uint64))
        counts[kind]=len(part)
        if kind=='occupied':
            if not len(part):raise ValueError('native map has no occupied components')
            gaussian_ply(means,cov*4.,out/'occupied.ply')
    points=np.vstack(cloud);np.savez_compressed(out/'observed_points.npz',points=points)
    np.savez_compressed(out/'observations.npz',depth=np.asarray(depths),poses=np.asarray(poses))
    repos=[('integration',Path(__file__).resolve().parents[1]),('GMMap',Path(__file__).resolve().parents[1]/'third_party/GMMap')]
    if source_dir is None:repos.append(('OMPL',source.parents[1]))
    save(out/'manifest.json',dict(scene=name,source=str(source/p['world']),source_sha256=sha(source/p['world']),cfg_sha256=sha(cfgpath),native_binding_sha256=sha(native.__file__),exporter_sha256=sha(exporter),script_sha256=sha(__file__),units='normalized source units; NOT meters',scale=scale,offset=lo.tolist(),triangles=len(triangles),views=views,episodes=episodes,components=counts,invalid_covariance_component_ids=invalid,map_bytes=(out/'map.gmmap').stat().st_size,build_s=time.perf_counter()-tick,integration_s=integrations,native_config={k:getattr(cfg,k) for k in dir(cfg) if not k.startswith('_')},observation_points=len(points),known_limitations=['finite synthetic sensor coverage; not full-scene reconstruction','canonical robot replaced by common ellipsoid; fixed yaw translation','occupied 2sigma solid-support planning adaptation; not native occupancy posterior'],commits={name:subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip() for name,path in repos}))
    print(name,counts,'seconds',time.perf_counter()-tick,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--scene',required=True);p.add_argument('--exporter',type=Path,required=True);p.add_argument('--views',type=int,default=48);p.add_argument('--episodes',type=int,default=20)
    p.add_argument('--width',type=int,default=80);p.add_argument('--height',type=int,default=60);a=p.parse_args()
    prepare(a.root,a.scene,a.exporter,a.views,a.episodes,a.width,a.height)
