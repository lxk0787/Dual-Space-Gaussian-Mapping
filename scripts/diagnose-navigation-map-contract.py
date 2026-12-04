#!/usr/bin/env python3
"""Post-hoc task endpoint diagnostics; never fed back to any planner."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from gmmapro.navigation.ompl_common import AXES,distance,ray_scene,save,sha
from gmmapro.navigation.paired_navigation import NativeOccupancy


def separated_from_supports(point,means,covs,axes=AXES):
    """Every gamma gives a Minkowski outer bound. False means UNKNOWN."""
    displacement=point-means
    radii=np.sqrt(np.linalg.eigvalsh(covs)[:,-1])+max(axes)
    ids=np.flatnonzero(np.linalg.norm(displacement,axis=1)<=radii)
    if not len(ids):return True
    b=covs[ids];d=displacement[ids];ev=np.linalg.eigvalsh(b);a=np.diag(axes**2)
    lower=.5*np.log(ev[:,0]/max(axes**2));upper=.5*np.log(ev[:,-1]/min(axes**2))
    separated=np.zeros(len(ids),bool)
    for fraction in np.linspace(0,1,33):
        g=lower+(upper-lower)*fraction
        q=(1+np.exp(g))[:,None,None]*a+(1+np.exp(-g))[:,None,None]*b
        u=np.linalg.solve(q,d)
        separated|=np.einsum('ni,ni->n',d,u)>1+1e-7
    return bool(separated.all())


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    config=json.loads((a.root/'matrix_config.json').read_text());result=[]
    import torch
    from types import SimpleNamespace
    from gmmapro.navigation.native_free_seed import GridSegmentCheck
    sys.path.insert(0,'/data/external/navigation_references/splatnav')
    from initialization.grid_utils import GSplatVoxel
    torch.set_num_threads(2)
    for name in config['scenes']:
        source=a.root/'scenes'/name;tasks=json.loads((source/'tasks.json').read_text())['seeds']['0']
        points=np.array([t[k][:3] for t in tasks for k in ['start','goal']])
        g=np.load(source/'occupied_geometry.npz');delta=points[:,None]-g['means'][None]
        q=np.einsum('nki,kij,nkj->nk',delta,np.linalg.inv(g['covariances']),delta)
        inside=(q<=4).any(1)
        occupied=NativeOccupancy(source/'map.gmmap').occupied(points)
        geom=ray_scene(np.load(source/'mesh.npz')['triangles']/AXES)
        clearance=distance(geom,points/AXES)-1
        valid=clearance>.04
        packet=json.loads((source/'tasks.json').read_text());bounds=packet['bounds']
        t=lambda v:torch.as_tensor(v,dtype=torch.float32)
        voxel=GSplatVoxel(SimpleNamespace(means=t(g['means']),covs=t(g['covariances']*4)),
            t(bounds['lo']),t(bounds['hi']),64,float(max(AXES)),torch.device('cpu'))
        check=GridSegmentCheck(voxel.non_navigable_grid.numpy(),voxel.grid_centers[0,0,0].numpy(),voxel.cell_sizes.numpy())
        grid_blocked=np.array([not check(p,p) for p in points])
        separated=np.array([separated_from_supports(p,g['means'],g['covariances']*4) for p in points])
        sphere_separated=np.array([separated_from_supports(p,g['means'],g['covariances']*4,np.full(3,max(AXES))) for p in points])
        row=dict(scene=name,map_sha256=sha(source/'map.gmmap'),unique_endpoints=len(points),mesh_clear=int(valid.sum()),
            center_in_occupied_2sigma=int(inside.sum()),native_center_occupied=int(occupied.sum()),
            mesh_clear_but_center_in_2sigma=int((valid&inside).sum()),
            mesh_clear_2sigma_solid_but_native_center_clear=int((valid&inside&~occupied).sum()),
            splat_grid_blocked=int(grid_blocked.sum()),
            mesh_clear_grid_blocked=int((valid&grid_blocked).sum()),
            mesh_clear_grid_blocked_but_robot_separated_from_all_2sigma=int((valid&grid_blocked&separated).sum()),
            mesh_clear_grid_blocked_but_sphere_separated_from_all_2sigma=int((valid&grid_blocked&sphere_separated).sum()),
            endpoint_rows=[dict(task=t['id'],endpoint=k,mesh_whitened_clearance=float(clearance[2*i+j]),
                native_center_occupied=bool(occupied[2*i+j]),center_in_2sigma=bool(inside[2*i+j]),
                splat_grid_blocked=bool(grid_blocked[2*i+j]),robot_separation_certified_from_2sigma_solids=bool(separated[2*i+j]),sphere_separation_certified_from_2sigma_solids=bool(sphere_separated[2*i+j])) for i,t in enumerate(tasks) for j,k in enumerate(['start','goal'])])
        result.append(row)
    save(a.root/'map_contract_diagnostic.json',dict(complete=True,rows=result,
        interpretation='Center comparison is NOT a body test. Additional whole-robot separation uses valid Minkowski outer bounds on bounded 2-sigma ellipsoids; uncertified is UNKNOWN, not collision. Splat grid is the unchanged official AABB voxelizer plus sphere inflation. Mesh is post hoc only. No diagnostic feeds back to planning.'))
    print('clear mesh endpoints contained in a 2sigma occupied ellipsoid',sum(r['mesh_clear_but_center_in_2sigma'] for r in result),flush=True)


if __name__=='__main__':main()
