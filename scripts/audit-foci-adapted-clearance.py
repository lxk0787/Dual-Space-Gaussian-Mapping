#!/usr/bin/env python3
"""Sample-wise signed clearance of the adapted FOCI demo; not continuous proof."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',required=True)
    p.add_argument('--runs-root',type=Path,required=True);args=p.parse_args()
    snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,utilization.gpu','--format=csv,noheader'],text=True)
    row=next((x for x in snapshot.splitlines() if x.split(',')[0].strip()==args.gpu),None)
    if args.gpu!='cpu' and (row is None or int(row.split(',')[-1].strip().split()[0])>40):raise RuntimeError('selected GPU busy')
    os.environ['CUDA_VISIBLE_DEVICES']=row.split(',')[1].strip() if row else ''
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    import torch
    torch.set_num_threads(2);device='cpu' if args.gpu=='cpu' else 'cuda:0'
    from gmmapro.navigation.global_roadmap import RadiusBucketIndex
    from scipy.spatial import cKDTree
    sys.path.insert(0,'/data/external/navigation_references/foci')
    # Read original scale/rotation, avoiding loss of tiny eigenvalues during
    # covariance reconstruction of extremely flat splats. No Gaussian removed.
    from plyfile import PlyData
    from scipy.spatial.transform import Rotation
    data=PlyData.read('/data/external/navigation_benchmarks/stonehenge/foci_official.ply')['vertex']
    means=20*np.array([data[k] for k in ('x','y','z')],float).T
    scales=20*np.exp(np.array([data['scale_'+str(i)] for i in range(3)],float).T)
    quat=np.array([data['rot_'+str(i)] for i in (1,2,3,0)],float).T
    rot=Rotation.from_quat(quat).as_matrix();order=np.argsort(scales,axis=1)[:,::-1]
    scales=np.take_along_axis(scales,order,axis=1)
    rot=np.take_along_axis(rot,order[:,None,:],axis=2)
    index=RadiusBucketIndex(means,scales[:,0]);tree=cKDTree(means)
    centers=torch.tensor(means,dtype=torch.float32,device=device)
    rotations=torch.tensor(rot.copy(),dtype=torch.float32,device=device)
    axes=torch.tensor(scales.copy(),dtype=torch.float32,device=device)
    source=Path('/data/external/navigation_references/splatnav/results/splat/distances.py')
    spec=importlib.util.spec_from_file_location('splat_distance',source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    def clearance(points,brute=False):
        rows=[];cols=[]
        for k,x in enumerate(points):
            if brute:ids=np.arange(len(means))
            else:
                distance,i=tree.query(x);upper=distance+scales[i,-1]+1e-5;selected=[]
                for original,kd,radius in index.groups:
                    selected.extend(original[kd.query_ball_point(x,upper+radius)].tolist())
                ids=np.array(sorted(selected),int)
                ids=ids[np.linalg.norm(means[ids]-x,axis=1)-scales[ids,0]<=upper]
            rows.extend([k]*len(ids));cols.extend(ids.tolist())
        output=np.full(len(points),np.inf)
        for i in range(0,len(cols),65536):
            ids=torch.tensor(cols[i:i+65536],device=device);r=np.array(rows[i:i+65536])
            xyz=torch.tensor(points[r],dtype=torch.float32,device=device)
            local=torch.bmm(rotations[ids].transpose(1,2),(xyz-centers[ids]).unsqueeze(-1)).squeeze(-1).abs()+1e-8
            distance,*_=module.distance_point_ellipsoid(axes[ids]+1e-8,local)
            sign=torch.sign(torch.sum(local**2/axes[ids]**2,dim=-1)-1)
            margin=sign*torch.sqrt(torch.clamp(distance,min=0))-.1
            np.minimum.at(output,r,margin.cpu().numpy())
        return output
    results=[];checks=[]
    for file in sorted(args.runs_root.glob('seed-*/task-*.json')):
        row=json.loads(file.read_text());result=dict(source=str(file),task=row['task'],solver_success=row['solver_success'])
        if 'samples' in row:
            poses=np.array(row['samples'])[::5];parts=[]
            for delta in (-.2,0,.2):parts.append(poses[:,:3]+delta*np.c_[np.cos(poses[:,3]),np.sin(poses[:,3]),np.zeros(len(poses))])
            points=np.vstack(parts);margin=clearance(points)
            if len(checks)<3:
                sample=points[np.linspace(0,len(points)-1,3).astype(int)]
                fast,full=clearance(sample),clearance(sample,True)
                np.testing.assert_allclose(fast,full,atol=5e-5,rtol=1e-4)
                checks.append(float(np.max(abs(fast-full))))
            result.update(sampled_clearance_pass=bool(np.min(margin)>=0),minimum_clearance=float(np.min(margin)),
                start_position_error=row['start_position_error'],goal_position_error=row['goal_position_error'],
                goal_yaw_error=row['goal_yaw_error'],path_length_sampled=row['path_length_sampled'],elapsed_s=row['elapsed_s'],
                sample_count_per_body=len(poses))
        else:result.update(sampled_clearance_pass=False,error=row.get('error'))
        results.append(result)
        print(json.dumps(result),flush=True)
    packet=dict(scope='201 time samples x3 body spheres, finite 1-sigma splats; NOT continuous/physical guarantee',
        source_distance_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),gpu=args.gpu,
        brute_force_max_errors=checks,rows=results)
    (args.runs_root/'clearance.json').write_text(json.dumps(packet,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
