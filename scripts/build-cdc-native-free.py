#!/usr/bin/env python3
"""Synthetic RGB-D geometry fixture for CDC/HRM paired mechanism experiments."""
import json,time,hashlib
from pathlib import Path
import numpy as np
import open3d as o3d
from gmmapro.backends.gmmap_instance import load_native_module


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('/runs/hrm-cdc-free-controlled-20261016/geometry'))
    p.add_argument('--ellipsoids',action='store_true');args=p.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():raise RuntimeError('immutable existing geometry')
    t=time.perf_counter();mesh=o3d.geometry.TriangleMesh()
    for center,radii in [([3,3,0],[.5,2]),([6.5,6,0],[1,2])]:
        cylinder=(o3d.geometry.TriangleMesh.create_sphere(radius=1,resolution=64) if args.ellipsoids else o3d.geometry.TriangleMesh.create_cylinder(radius=1,height=6,resolution=128))
        vertices=np.asarray(cylinder.vertices);vertices[:,:2]*=radii
        if args.ellipsoids:vertices[:,2]*=3
        vertices+=center;mesh+=cylinder
    o3d.io.write_triangle_mesh(str(out/'source_scene.ply'),mesh)
    scene=o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    native=load_native_module();cfg=native.MapConfig()
    cfg.width=64;cfg.height=48;cfg.fx=32;cfg.fy=32;cfg.cx=31.5;cfg.cy=23.5
    cfg.num_threads=2;cfg.use_cuda=False;cfg.minimum_lines=2;cfg.minimum_pixels=20;cfg.min_gaussian_length=.2
    mapper=native.InstanceMap(cfg)
    yy,xx=np.mgrid[:48,:64];camera=np.stack([(xx-31.5)/32,(yy-23.5)/32,np.ones_like(xx)],-1)
    frames=[];poses=[];lifecycle=[]
    for theta in np.linspace(0,2*np.pi,32,endpoint=False):
        center=np.array([5,5,0]);origin=center+np.array([6*np.cos(theta),6*np.sin(theta),0])
        forward=center-origin;forward/=np.linalg.norm(forward)
        right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right);down=np.cross(forward,right)
        rotation=np.stack([right,down,forward],1);directions=camera@rotation.T
        rays=np.concatenate([np.broadcast_to(origin,directions.shape),directions],-1).astype(np.float32)
        depth=scene.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy()
        depth=np.where(np.isfinite(depth)&(depth>0)&(depth<20),depth,0).astype(np.float32)
        pose=np.eye(4,dtype=np.float32);pose[:3,:3]=rotation;pose[:3,3]=origin
        tick=time.perf_counter();mapper.integrate_depth(depth,pose);elapsed=time.perf_counter()-tick
        frames.append(depth);poses.append(pose)
        if len(frames)%8==0:
            snapshot=mapper.query_components(np.full(3,-1e5,np.float32),np.full(3,1e5,np.float32),False)
            lifecycle.append(dict(frame=len(frames),free=sum(r['is_free'] for r in snapshot),integration_s=elapsed))
            mapper.save(str(out/f'frame-{len(frames):03d}.gmmap'))
    mapper.save(str(out/'map.gmmap'))
    rows=mapper.query_components(np.full(3,-1e5,np.float32),np.full(3,1e5,np.float32),False)
    free=[r for r in rows if r['is_free'] and r['covariance_factor_valid']]
    means=np.array([r['mean'] for r in free]);factors=np.array([r['covariance_factor'] for r in free])
    cov=factors@factors.swapaxes(1,2)
    np.savez_compressed(out/'free_geometry.npz',means=means,covariances=cov,component_ids=[r['component_id'] for r in free])
    np.savez_compressed(out/'observations.npz',depth=frames,poses=poses)
    occupied=mapper.query_components(np.full(3,-1e5,np.float32),np.full(3,1e5,np.float32),True)
    occupied=[r for r in occupied if r['covariance_factor_valid']]
    factors=np.array([r['covariance_factor'] for r in occupied])
    np.savez_compressed(out/'occupied_geometry.npz',means=[r['mean'] for r in occupied],covariances=factors@factors.swapaxes(1,2))
    (out/'manifest.json').write_text(json.dumps(dict(contract='synthetic depth on explicit ellipsoids' if args.ellipsoids else 'synthetic depth on extruded CDC ellipses',free_is_certificate=False,views=32,free=len(free),occupied=len(occupied),lifecycle=lifecycle,build_s=time.perf_counter()-t,map_bytes=(out/'map.gmmap').stat().st_size,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))


if __name__=='__main__':main()
