#!/usr/bin/env python3
"""Rebuild ONLY frozen initialization grids to localize endpoint rejections.

No path planning or modified results. Use the original Splat environment.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from gmmapro.navigation.native_free_seed import GridSegmentCheck
from gmmapro.navigation.ompl_common import save, sha
from gmmapro.navigation.splatnav_comparison import gsplat, UPSTREAM

sys.path.insert(0, str(UPSTREAM))
from initialization.grid_utils import GSplatVoxel


class RawAABBGrid(GSplatVoxel):
    def create_navigable_grid(self):
        # radius=0 + official unfold=False yields identical pre-dilation AABBs.
        # Avoid upstream squeeze() losing the singleton kernel dimension.
        assert self.radius == 0
        return super().create_navigable_grid(unfold=False)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('reports/latest/navigation_complete_20261023/grid_entrance_audit.json'))
    a=p.parse_args();torch.set_num_threads(2)
    root=Path('/runs/ego-navigation-inputs-v1/scenes')
    results=[]
    for name in ['EGO_forest_seed1','EGO_forest_seed2','EGO_forest_seed3']:
        source=root/name;packet=json.loads((source/'tasks.json').read_text())
        t=lambda x:torch.tensor(x,dtype=torch.float32)
        lo,hi=t(packet['bounds']['lo']),t(packet['bounds']['hi'])
        g=np.load(source/'occupied_geometry.npz');geometry=gsplat(g['means'],4*g['covariances'])
        pts=np.array([x[k][:3] for x in packet['seeds']['0'] for k in ['start','goal']])
        rows={}
        for radius,label in [(0.,'AABB_grid_before_robot_inflation'),(.12,'frozen_robot_inflated_grid')]:
            cls=RawAABBGrid if radius == 0 else GSplatVoxel
            voxel=cls(geometry,lo,hi,64,radius,torch.device('cpu'))
            blocked=voxel.non_navigable_grid.numpy()
            check=GridSegmentCheck(blocked,voxel.grid_centers.numpy()[0,0,0],voxel.cell_sizes.numpy())
            rejected=np.array([not check(x,x) for x in pts])
            rows[label]=dict(endpoint_rejected=int(rejected.sum()),task_rejected=int(rejected.reshape(-1,2).any(1).sum()),
                rejected_endpoint_slots=np.flatnonzero(rejected).tolist(),grid_occupied_fraction=float(blocked.mean()),
                cell_sizes=voxel.cell_sizes.tolist(),robot_kernel_shape=list(voxel.robot_mask.shape),
                robot_kernel_cells=int(voxel.robot_mask.sum()),
                robot_kernel_reflection_mismatches=int((voxel.robot_mask!=voxel.robot_mask.flip([0,1,2])).sum()))
        old=json.loads((Path('/runs/ego-navigation-baselines-v1')/name/'splat/seed-0/results.json').read_text())
        expected=[x['task'] for x in old['rows'] if 'endpoint_occupied_or_outside' in str(x.get('error'))]
        predicted=np.array(rows['frozen_robot_inflated_grid']['rejected_endpoint_slots'])//2
        assert sorted(set(predicted))==sorted(expected), 'Grid re-creation must reproduce recorded endpoint gate'
        results.append(dict(scene=name,map_sha256=sha(source/'map.gmmap'),tasks_sha256=sha(source/'tasks.json'),
            reproduced_recorded_endpoint_task_ids=expected,stages=rows))
    save(a.out,dict(scenes=results,script_sha256=sha(__file__),upstream_grid_sha256=sha(UPSTREAM/'initialization/grid_utils.py'),
        note='Read-only diagnostic. Radius-zero grid isolates AABB rasterization. Frozen radius .12 exactly reproduces recorded endpoint gate. No path planning, no metric changes.'))


if __name__=='__main__':main()
