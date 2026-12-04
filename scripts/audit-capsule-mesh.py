#!/usr/bin/env python3
"""Independent complete Replica mesh check; no GT used to choose paths."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import open3d as o3d
from plyfile import PlyData
from scipy.special import comb


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs-root',type=Path,required=True)
    p.add_argument('--adaptive-root',type=Path);a=p.parse_args()
    for scene in ('office0','room0'):
        meshpath=Path('/data/Replica')/(scene+'_mesh.ply');ply=PlyData.read(str(meshpath))
        vertices=np.array([ply['vertex'][k] for k in ('x','y','z')],float).T;faces=ply['face'].data['vertex_indices']
        triangles=np.array([(int(f[0]),int(f[j]),int(f[j+1])) for f in faces for j in range(1,len(f)-1)],np.int32)
        if any(len(f)<3 for f in faces):raise ValueError('invalid face')
        mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(triangles))
        query=o3d.t.geometry.RaycastingScene(nthreads=2);query.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        rows=[]
        for arm in ('base','free_hint'):
            packet=json.loads((a.runs_root/scene/(arm+'.json')).read_text())
            if a.adaptive_root:
                adaptive=json.loads((a.adaptive_root/scene/'complete.json').read_text())
                source=json.loads(Path(adaptive['source']).read_text())
                if hashlib.sha256(Path(adaptive['source']).read_bytes()).hexdigest()!=adaptive['source_sha256']:
                    raise ValueError('adaptive source changed')
                for original,current in zip(source['tasks'],packet['tasks']):
                    if original['path']!=current['path']:raise ValueError('adaptive path not shared between arms')
                for row in adaptive['rows']:packet['tasks'][row['index']]['refinement']=row['refinement']
            for i,task in enumerate(packet['tasks']):
                row=dict(method=arm,index=i,success=task['success'])
                if task['success']:
                    variants={'polyline':task['path']}
                    refine=task.get('refinement',{})
                    if refine.get('success'):variants['official_bezier']=refine['coefficients']
                    for name,path in variants.items():
                        samples=[];spacing=0.
                        if name=='polyline':
                            for start,end in zip(path[:-1],path[1:]):
                                length=np.linalg.norm(np.asarray(start)-end);n=max(1,int(np.ceil(length/.02)))
                                samples.extend(np.linspace(start,end,n+1));spacing=max(spacing,length/n)
                        else:
                            for cp in np.asarray(path):
                                degree=cp.shape[1]-1;speed=np.linalg.norm(degree*np.diff(cp,axis=1),axis=0).max()
                                n=max(1,int(np.ceil(speed/.02)));t=np.linspace(0,1,n+1)
                                basis=np.array([comb(degree,k)*t**k*(1-t)**(degree-k) for k in range(degree+1)])
                                samples.extend((cp@basis).T);spacing=max(spacing,speed/n)
                        distance=query.compute_distance(o3d.core.Tensor(np.asarray(samples,np.float32))).numpy()
                        lower=float(distance.min())-.1-spacing/2-1e-5
                        row[name]=dict(continuous_surface_clearance_lower=lower,passed=bool(lower>0),samples=len(samples))
                rows.append(row)
        result=dict(scene=scene,rows=rows,mesh_sha256=hashlib.sha256(meshpath.read_bytes()).hexdigest(),
            vertices=len(vertices),faces=len(faces),triangles=len(triangles),
            contract='distance to complete triangulated surface; Lipschitz/Bezier-derivative bound; not inside/outside/physical guarantee')
        name='adaptive_independent_mesh.json' if a.adaptive_root else 'independent_mesh.json'
        (a.runs_root/scene/name).write_text(json.dumps(result,indent=2)+'\n')
        print(scene,'polyline',sum(r.get('polyline',{}).get('passed',False) for r in rows),
              'Bezier',sum(r.get('official_bezier',{}).get('passed',False) for r in rows),flush=True)


if __name__=='__main__':main()
