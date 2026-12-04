#!/usr/bin/env python3
"""Official sample-wise ball-to-ellipsoid clearance, accelerated by safe bounds.

This matches the paper postprocessor's sampled trajectory metric, not continuous
Bezier collision certification or an independent physical ground-truth check.
"""
import hashlib
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
import torch

ROOT=Path('/runs/stonehenge-official-20261013/full')
UP=Path('/data/external/navigation_references/splatnav')
sys.path.insert(0,str(UP))
from ellipsoids.covariance_utils import quaternion_to_rotation_matrix
from gmmapro.navigation.global_roadmap import RadiusBucketIndex
spec=importlib.util.spec_from_file_location('official_distance',UP/'results/splat/distances.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--device',choices=['cpu','cuda:0'],default='cuda:0');args=parser.parse_args()
    if args.device.startswith('cuda'):torch.cuda.set_device(0)
    torch.set_num_threads(4);device=args.device
    state=torch.load('/data/external/navigation_benchmarks/stonehenge/splatnav_step-000029999.ckpt',map_location='cpu',weights_only=False)['pipeline']
    get=lambda key:state['_model.gauss_params.'+key].to(device)
    means=get('means');s=torch.exp(get('scales'));r=quaternion_to_rotation_matrix(get('quats'))
    scales,inds=torch.sort(s,descending=True,dim=-1);rots=torch.gather(r,2,inds[:,None,:].expand_as(r))
    centers=means.cpu().numpy();radii=s.max(1).values.cpu().numpy();small=s.min(1).values.cpu().numpy()
    index=RadiusBucketIndex(centers,radii);tree=cKDTree(centers)
    def margin(points, brute=False):
        p=np.asarray(points,np.float32);rows=[];cols=[]
        for row,x in enumerate(p):
            if brute:ids=np.arange(len(means))
            else:
                d,i=tree.query(x);upper=float(d+small[i]+1e-5);ids=[]
                for original,kd,maxradius in index.groups:
                    local=kd.query_ball_point(x,upper+maxradius)
                    if local:ids.extend(original[local].tolist())
                ids=np.asarray(sorted(ids),int)
                ids=ids[np.linalg.norm(centers[ids]-x,axis=1)-radii[ids]<=upper]
            rows.extend([row]*len(ids));cols.extend(ids.tolist())
        answer=np.full(len(p),np.inf)
        for begin in range(0,len(cols),65536):
            c=torch.tensor(cols[begin:begin+65536],device=device);rr=np.array(rows[begin:begin+65536])
            x=torch.tensor(p[rr],device=device)
            local=torch.bmm(rots[c].transpose(1,2),(x-means[c]).unsqueeze(-1)).squeeze(-1)+1e-8
            local=local.abs();dist,*_=module.distance_point_ellipsoid(scales[c]+1e-8,local)
            phi=torch.sign(torch.sum(local**2/scales[c]**2,dim=-1)-1.)
            clearance=phi*torch.sqrt(torch.clamp(dist,min=0))-.01
            np.minimum.at(answer,rr,clearance.cpu().numpy())
        return answer
    files=sorted(args.root.glob('*/results.json'));cache={};outputs=[];checks=[]
    for path in files:
        packet=json.loads(path.read_text())
        if not packet.get('complete') or not packet.get('full_official_task_count'):raise ValueError('incomplete '+str(path))
        values=[]
        for row in packet['rows']:
            item=dict(trial=row['trial'],feasible=row['feasible'],sampled_safe=False,minimum_clearance_scene_units=None)
            if row['feasible']:
                xyz=np.array(row['traj'],np.float32)[:,:3].copy();key=hashlib.sha256(xyz.tobytes()).hexdigest()
                if key not in cache:
                    result=margin(xyz)
                    if len(checks)<3:
                        chosen=xyz[np.linspace(0,len(xyz)-1,3,dtype=int)]
                        brute=margin(chosen,True);fast=margin(chosen)
                        np.testing.assert_allclose(fast,brute,atol=5e-6,rtol=1e-5)
                        checks.append(dict(points=chosen.tolist(),max_abs_error=float(np.max(np.abs(fast-brute)))))
                    if not np.isfinite(result).all():raise ValueError('nonfinite clearance')
                    cache[key]=result.tolist()
                value=cache[key]
                item.update(sampled_safe=bool(min(value)>=0),minimum_clearance_scene_units=min(value),safety_margin=value)
            values.append(item)
        output=dict(source=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=values,
            scope='official sampled trajectory signed distance minus sphere radius; normalized scene units, not meters or continuous trajectory proof',
            upstream_distance_sha256=hashlib.sha256((UP/'results/splat/distances.py').read_bytes()).hexdigest(),
            exact_bound_bruteforce_checks=checks)
        (path.parent/'clearance.json').write_text(json.dumps(output,indent=2)+'\n');outputs.append(str(path.parent/'clearance.json'))
        print(json.dumps(dict(run=path.parent.name,audited=len(values),unique_trajectories=len(cache))),flush=True)
    (args.root/'clearance_complete.json').write_text(json.dumps(dict(files=outputs,checks=checks),indent=2)+'\n')


if __name__=='__main__':main()
