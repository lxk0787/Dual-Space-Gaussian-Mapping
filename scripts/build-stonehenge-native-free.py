#!/usr/bin/env python3
"""Synthetic depth -> actual GMMap occupied/free integration, no labels.

Triangulated 1-sigma splat surfaces provide observations only. They do NOT
replace official planner obstacles or certify free space. All novel seeds
remain checked by the common official grid and unchanged official planner.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',choices=['splatnav','foci'],default='splatnav')
    p.add_argument('--output-scale',type=float,default=None)
    p.add_argument('--ply',type=Path,default=None,
                   help='scale exported geometry to common protocol units (default 20 for FOCI, 1 otherwise)')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/'manifest.json').exists():raise ValueError('immutable output already exists')
    import torch,open3d as o3d
    from gmmapro.backends.gmmap_instance import load_native_module
    torch.set_num_threads(4);tick=time.perf_counter()
    upstream=Path('/data/external/navigation_references/splatnav');sys.path.insert(0,str(upstream))
    from ellipsoids.covariance_utils import quaternion_to_rotation_matrix
    source=Path('/data/external/navigation_benchmarks/stonehenge/splatnav_step-000029999.ckpt')
    s=torch.load(source,map_location='cpu',weights_only=False)['pipeline']
    get=lambda name:s['_model.gauss_params.'+name].detach()
    means=get('means').numpy();scales=get('scales').exp().numpy()
    rotations=quaternion_to_rotation_matrix(get('quats')).numpy()
    output_scale=1.
    if a.source=='foci':
        from plyfile import PlyData
        from scipy.spatial.transform import Rotation
        source=a.ply or Path('/data/external/navigation_benchmarks/stonehenge/foci_official.ply')
        data=PlyData.read(source)['vertex']
        means=np.array([data[k] for k in ('x','y','z')],float).T
        scales=np.exp(np.array([data['scale_'+str(i)] for i in range(3)],float).T)
        rotations=Rotation.from_quat(np.array([data['rot_'+str(i)] for i in (1,2,3,0)],float).T).as_matrix()
        output_scale=20.
        if a.ply is not None: output_scale=1.; unit_scale=1.
    if a.output_scale is not None:
        output_scale=float(a.output_scale)
    mesh=o3d.geometry.TriangleMesh.create_sphere(radius=1,resolution=4)
    v=np.asarray(mesh.vertices);f=np.asarray(mesh.triangles)
    vertices=(np.einsum('nij,nvj->nvi',rotations,v[None]*scales[:,None])+means[:,None]).reshape(-1,3).astype(np.float32)
    triangles=(f[None]+len(v)*np.arange(len(means))[:,None,None]).reshape(-1,3).astype(np.uint32)
    scene=o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.core.Tensor(vertices),o3d.core.Tensor(triangles))
    native=load_native_module();cfg=native.MapConfig()
    cfg.width=64;cfg.height=48;cfg.fx=32.;cfg.fy=32.;cfg.cx=31.5;cfg.cy=23.5
    cfg.num_threads=2;cfg.use_cuda=False;cfg.minimum_lines=2;cfg.minimum_pixels=20
    cfg.min_gaussian_length=.2
    mapper=native.InstanceMap(cfg)
    if a.source=='foci' and a.ply is None: unit_scale=20.
    frames=[];poses=[];integration=[]
    yy,xx=np.mgrid[:48,:64];rays_camera=np.stack([(xx-31.5)/32,(yy-23.5)/32,np.ones_like(xx)],-1)
    for i in range(32):
        theta=2*np.pi*(i+.5)/32;center=means.mean(0)
        orbit=.65*float(np.linalg.norm(means.max(0)-means.min(0))); orbit=max(orbit,.5)
        origin=center+np.array([orbit*np.cos(theta),orbit*np.sin(theta),.18*orbit])
        forward=center-origin;forward/=np.linalg.norm(forward)
        right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right);down=np.cross(forward,right)
        rotation=np.stack([right,down,forward],1)
        directions=rays_camera@rotation.T
        rays=np.concatenate([np.broadcast_to(origin,directions.shape),directions],-1).astype(np.float32)
        depth=scene.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy()
        depth=np.where(np.isfinite(depth)&(depth>0)&(depth<2.5*orbit),depth,0).astype(np.float32)
        transform=np.eye(4,dtype=np.float32);transform[:3,:3]=rotation;transform[:3,3]=origin*unit_scale
        t=time.perf_counter();mapper.integrate_depth(depth*unit_scale,transform);integration.append(time.perf_counter()-t)
        frames.append(depth);poses.append(transform);print(i,'observed',np.count_nonzero(depth),flush=True)
    mapper.save(str(a.out/'map.gmmap'))
    allrows=mapper.query_components(np.full(3,-1e5,np.float32),np.full(3,1e5,np.float32),False)
    occupied=mapper.query_components(np.full(3,-1e5,np.float32),np.full(3,1e5,np.float32),True)
    valid=[r for r in allrows if r['is_free'] and r['covariance_factor_valid']]
    covs=np.array([np.asarray(r['covariance_factor'],float)@np.asarray(r['covariance_factor'],float).T for r in valid])/unit_scale**2
    np.savez_compressed(a.out/'free_geometry.npz',means=np.array([r['mean'] for r in valid])*output_scale/unit_scale,
        covariances=covs*output_scale**2,component_ids=np.array([r['component_id'] for r in valid],np.uint64))
    ovalid=[r for r in occupied if r['covariance_factor_valid']]
    ocovs=np.array([np.asarray(r['covariance_factor'],float)@np.asarray(r['covariance_factor'],float).T for r in ovalid])/unit_scale**2
    np.savez_compressed(a.out/'occupied_geometry.npz',means=np.array([r['mean'] for r in ovalid])*output_scale/unit_scale,
        covariances=ocovs*output_scale**2,component_ids=np.array([r['component_id'] for r in ovalid],np.uint64))
    np.savez_compressed(a.out/'observations.npz',depth=np.array(frames),poses=np.array(poses))
    manifest=dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        native_binding=str(native.__file__),native_binding_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        units='source raw PLY/checkpoint units times output_scale (not measured metric calibration)',unit_scale=unit_scale,output_scale=output_scale,
        views=32,width=64,height=48,fx=32,fy=32,cx=31.5,cy=23.5,sphere_resolution=4,
        observed_source='first hit on inscribed triangulated 1-sigma surfaces, 32 fixed independent orbit views; no return = unknown',
        occupied_components=len(occupied),free_components=len(allrows),valid_free_components=len(valid),
        map_bytes=(a.out/'map.gmmap').stat().st_size,build_s=time.perf_counter()-tick,integration_s=integration,
        contract='synthetic observation native geometry benchmark; proposals only; common official collision model unchanged')
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':main()
