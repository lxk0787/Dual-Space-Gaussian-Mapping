#!/usr/bin/env python3
"""Independent audit using unmodified official Splat-Nav intersection kernel.

This is a kernel cross-check, not a reproduction of the Splat-Nav planner.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import numpy as np
import torch
from gmmapro.navigation.ellipsoid_planner import DualSpace


def audit(root,upstream):
    spec=importlib.util.spec_from_file_location('splatnav_intersections',upstream/'ellipsoids/intersection_utils.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    config=json.loads(Path('configs/navigation/free_space_v1.json').read_text())
    robot=np.array(config['robot_semiaxes_m']);records=[]
    for scene in config['scenes']:
        geo=np.load(root/scene/'geometry.npz');nav=json.loads((root/scene/'navigation.json').read_text())
        means=geo['occupied_means'];q=geo['occupied_covariances']*config['occupied_sigma']**2
        space=DualSpace(means,q,geo['free_means'],geo['free_covariances']*config['free_sigma']**2,np.diag(robot**2))
        from scipy.spatial import cKDTree
        tree=cKDTree(means);radius=np.sqrt(np.linalg.eigvalsh(q)[:,-1]).max()+max(robot)
        segments=[]
        for r in nav['records']:
            if r['success']:
                for a,b in zip(r['path'][:-1],r['path'][1:]):
                    if np.linalg.norm(np.array(a)-b)>1e-9:segments.append((a,b))
        # Include direct start-goal segments, both safe and colliding cases.
        segments += [(r['start'],r['goal']) for r in nav['records'] if r['method']=='uniform_prm']
        false_safe=0;conservative_reject=0;pair_count=0;nonfinite=0
        for a,b in segments:
            a,b=np.array(a),np.array(b)
            ids=tree.query_ball_point((a+b)/2,np.linalg.norm(b-a)/2+radius)
            if not ids:continue
            if len(ids)==1:ids=ids*2 # upstream squeeze collapses singleton batches
            qq=q[ids];mm=means[ids];vals,rot=np.linalg.eigh(qq)
            result=mod.compute_intersection_linear_motion(torch.tensor(a),torch.tensor(b-a),
                torch.tensor(rot),torch.tensor(np.sqrt(vals)),torch.tensor(mm),
                R_B=torch.eye(3),S_B=torch.tensor(robot),collision_type='ellipsoid',N=35)
            kk=result['K_opt'].detach().numpy();our=space.occupied_certificate(a,b,np.asarray(ids))
            false_safe+=int(np.sum((our>1+1e-9)&(kk<1-1e-7)))
            conservative_reject+=int(np.sum((our<=1+1e-9)&(kk>1+1e-7)))
            nonfinite+=int(np.sum(~np.isfinite(kk)));pair_count+=len(kk)
        records.append(dict(scene=scene,segments=len(segments),obstacle_pairs=pair_count,
            false_safe_pairs=false_safe,conservative_rejection_pairs=conservative_reject,nonfinite_official_results=nonfinite))
        print(json.dumps(records[-1]),flush=True)
    result=dict(kernel_source=str(upstream),commit=subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip(),
                official_end_to_end_planner_reproduced=False,records=records,
                passed=all(r['false_safe_pairs']==0 and r['nonfinite_official_results']==0 for r in records))
    (root/'official_kernel_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['passed']:raise RuntimeError('official kernel cross-check failed; do not claim certificates validated')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/navigation-v3-20261010'))
    p.add_argument('--upstream',type=Path,default=Path('/data/external/navigation_references/splatnav'))
    a=p.parse_args();audit(a.root,a.upstream)
