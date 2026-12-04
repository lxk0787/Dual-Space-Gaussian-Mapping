#!/usr/bin/env python3
"""Independent reconstructed Replica mesh clearance for completed native paths.

Distance-to-triangle-surface is 1-Lipschitz. Every segment's sampled minimum
minus half maximum spacing bounds its continuous center-to-surface distance.
Does not infer inside/outside for non-watertight meshes or certify vehicle dynamics.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import open3d as o3d
from plyfile import PlyData


def main():
    output=Path('/runs/native-navigation-replica-mesh-20261014-v2');output.mkdir(exist_ok=True)
    for scene in ('office0','room0'):
        path=Path('/data/Replica')/(scene+'_mesh.ply')
        # Open3D's generic polygon loader can abort partway on these quad PLYs.
        # Read ALL faces first, then define and record deterministic triangulation.
        ply=PlyData.read(str(path));vertices=np.array([ply['vertex'][k] for k in ('x','y','z')],float).T
        faces=ply['face'].data['vertex_indices'];triangles=[]
        for face in faces:
            if len(face)<3:raise ValueError('invalid face, refuse partial geometry')
            triangles.extend((int(face[0]),int(face[j]),int(face[j+1])) for j in range(1,len(face)-1))
        triangles=np.asarray(triangles,np.int32)
        if not np.isfinite(vertices).all() or triangles.min()<0 or triangles.max()>=len(vertices):raise ValueError('invalid complete mesh')
        mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(triangles))
        query=o3d.t.geometry.RaycastingScene(nthreads=2)
        query.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        rows=[]
        for method in ('native_field_direct','native_field_free_cache'):
            source=Path('/runs/native-field-navigation-20261014-v2')/scene/(method+'.json')
            data=json.loads(source.read_text())
            for task in data['tasks']:
                row={k:task[k] for k in ('seed','start','goal','success','distance_bin')};row['method']=method
                if task['success']:
                    points=np.array(task['path']);samples=[];spacing=0.
                    for a,b in zip(points[:-1],points[1:]):
                        length=np.linalg.norm(b-a);count=max(1,int(np.ceil(length/.02)))
                        spacing=max(spacing,length/count)
                        samples.extend(np.linspace(a,b,count+1))
                    samples=np.array(samples,np.float32)
                    distance=query.compute_distance(o3d.core.Tensor(samples)).numpy()
                    minimum=float(distance.min())-.1
                    lower=minimum-spacing/2-1e-5
                    row.update(sampled_surface_clearance=minimum,continuous_surface_clearance_lower=lower,
                        mesh_surface_certificate=bool(lower>0),samples=len(samples))
                else:row.update(mesh_surface_certificate=False)
                rows.append(row)
        packet=dict(scene=scene,mesh=str(path),mesh_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            contract='continuous distance from triangle surfaces via Lipschitz bound; no inside/outside/physical GT guarantee',
            spacing_m=.02,robot_radius_m=.1,ground_truth_used_for_planning=False,rows=rows)
        packet.update(source_faces=len(faces),triangles=len(triangles),vertices=len(vertices),
            triangulation='all polygon faces fan-triangulated from vertex0; no original face dropped',
            invalid_previous_audit='/runs/native-navigation-replica-mesh-20261014 used partial Open3D polygon load; DO NOT USE')
        (output/(scene+'.json')).write_text(json.dumps(packet,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(scene=scene,native_success=sum(r['success'] for r in rows),
            mesh_surface_certified=sum(r['mesh_surface_certificate'] for r in rows),tasks=len(rows))),flush=True)


if __name__=='__main__':main()
