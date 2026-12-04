#!/usr/bin/env python3
"""Separate sensitivity: reflection-symmetric sphere/voxel initialization.

Pinned upstream uses corners [0,1] without centering the voxel and produces
an asymmetric sphere kernel. This arm changes the SAME kernel in Splat and
both free-space variants. No obstacle/task/radius/solver changes.
"""
import importlib.util
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def sphere_box_kernel(cell_sizes,radius):
    cell=np.asarray(cell_sizes,float)
    if np.any(cell<=0) or radius<0:raise ValueError('invalid cell size or radius')
    extent=np.ceil(radius/cell+.5).astype(int)
    indices=np.stack(np.meshgrid(*[np.arange(-n,n+1) for n in extent],indexing='ij'),-1)
    # Exact point-to-axis-aligned-box distance, not a corner-only test.
    distance=np.linalg.norm(np.maximum(np.abs(indices*cell)-cell/2,0),axis=-1)
    return distance<=radius


def main():
    base=ROOT/'scripts/run-certified-free-comparison.py'
    spec=importlib.util.spec_from_file_location('centered_grid_batch',base)
    batch=importlib.util.module_from_spec(spec);spec.loader.exec_module(batch)
    hashes=batch.hashes();hashes[str(Path(__file__).resolve().relative_to(ROOT))]=batch.sha(Path(__file__).resolve())
    batch.hashes=lambda:dict(hashes);batch.__file__=__file__
    batch.METHODS=['splat','native_free_seed','native_free_constraints']
    if '--worker' in sys.argv:
        from gmmapro.navigation import splatnav_comparison as planners
        sys.path.insert(0,str(planners.UPSTREAM))
        from initialization.grid_utils import GSplatVoxel
        import torch
        def kernel(self):
            self.robot_mask=torch.as_tensor(sphere_box_kernel(self.cell_sizes.cpu().numpy(),float(self.radius)),device=self.device)
        GSplatVoxel.generate_kernel=kernel
        original=planners.make_planner
        def make(*args,**kwargs):
            query=original(*args,**kwargs)
            log=args[-1] if args else kwargs['log']
            log['centered_grid_sensitivity']=True
            log['adaptations'].append('Shared centered sphere-box distance kernel; independent sensitivity, not original published initializer')
            return query
        planners.make_planner=make
    batch.main()


if __name__=='__main__':main()
