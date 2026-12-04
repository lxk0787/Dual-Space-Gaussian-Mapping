#!/usr/bin/env python3
"""Synthetic bounded-history cost and depth-corruption response, no GT tuning."""
import argparse
import json
from pathlib import Path
import resource
import time
from types import SimpleNamespace
import numpy as np
from gmmapro.outdoor.field_evidence import FieldConfig
from gmmapro.outdoor.field_support import GeometrySnapshot
from gmmapro.outdoor.observation_consistency import ObservationConsistency
from gmmapro.outdoor.field_replay import atomic_json
from gmmapro.core.gaussian_image_matching import image_gaussian_matches
from gmmapro.core.gaussian_projection import bhattacharyya_2d
from scipy.spatial import cKDTree


def matching_kernel():
    rng=np.random.default_rng(12);n=512
    means=rng.uniform(0,200,(n,2));cov=np.tile(np.diag([4.,1.]),(n,1,1))
    other=means+rng.normal(0,.3,means.shape);entities=np.ones(n,int);ids=np.arange(n,dtype=np.uint64)
    tree=cKDTree(other);timing={};outputs={}
    for mode in ('scalar','batch'):
        samples=[]
        for repeat in range(6):
            started=time.perf_counter()
            if mode=='batch':
                result=image_gaussian_matches(means,cov,entities,other,cov,entities,ids,tree=tree)
            else:
                best=[];bc=[];counts=[]
                for i in range(n):
                    c=sorted(tree.query_ball_point(means[i],12.))
                    scores=bhattacharyya_2d(means[i],cov[i],other[c],cov[c])
                    j=min(range(len(c)),key=lambda j:(-scores[j],ids[c[j]],c[j]))
                    best.append(c[j]);bc.append(scores[j]);counts.append(len(c))
                result=tuple(np.asarray(x) for x in (best,bc,counts))
            if repeat:samples.append(time.perf_counter()-started)
        timing[mode]=dict(mean_s=float(np.mean(samples)),p95_s=float(np.quantile(samples,.95)))
        outputs[mode]=result
    for a,b in zip(outputs['scalar'],outputs['batch']):np.testing.assert_array_equal(a,b)
    return dict(timing=timing,exact=True,scope='only one historical-view image matching kernel, 512 patches')


def correct_plane_changing_visible_crop():
    """Known-correct depth; tangential crop movement is not a depth error."""
    bank=ObservationConsistency(FieldConfig(stage='R',observation_consistency=True))
    grid=np.indices((9,9)).reshape(2,-1).T*.075-.3
    k=np.array([[100.,0,50],[0,100,50],[0,0,1.]])
    for i in range(3):
        points=np.column_stack((grid,np.full(len(grid),5.)))
        if i==2:points[:,0]+=.15
        pose=np.eye(4);pose[0,3]=i*.2
        camera=points-pose[:3,3];uv=camera@k.T;uv=uv[:,:2]/uv[:,2,None]
        obs=SimpleNamespace(index=i,pose=pose,intrinsics=k,points=points,
            pixel_rc=np.rint(uv[:,::-1]).astype(int),boundary=np.zeros(len(points),bool),
            depth=np.full((100,100),5.),entity_mask=np.full((100,100),7,np.int64))
        snap=GeometrySnapshot(i,[1],[[0,0,5]],[np.eye(3)*25])
        weights,stats=bank.observe(obs,snap,[],np.ones(len(points),np.uint64),np.full(len(points),7,np.int64))
    return dict(all_depths_exact_m=5.,visible_crop_tangential_shift_m=.15,
        trust_mean=float(weights.mean()),statistics=stats,
        interpretation='W2 can downweight a correct surface solely because its visible crop changes; not proof of real-scene error causality')


def data(count,index,scale=1.):
    centers=np.column_stack(((np.arange(count)%32-15.5)*.4,
                            (np.arange(count)//32-7.5)*.4,np.full(count,20.)))
    offsets=np.array([[x,y,0] for x in (-.08,0,.08) for y in (-.08,0,.08)])
    points=(centers[:,None]+offsets[None]).reshape(-1,3)
    parent=np.repeat(np.arange(1,count+1,dtype=np.uint64),9)
    pose=np.eye(4);pose[0,3]=index*.15
    k=np.array([[200.,0,128],[0,200,128],[0,0,1.]])
    camera=points-pose[:3,3];image=camera@k.T
    pixels=np.rint((image[:,:2]/image[:,2,None])[:,::-1]).astype(int)
    obs=SimpleNamespace(index=index,pose=pose,intrinsics=k,points=camera*scale+pose[:3,3],
        pixel_rc=pixels,boundary=np.zeros(len(points),bool),depth=np.full((256,256),20.*scale),
        entity_mask=np.full((256,256),7,dtype=np.int64))
    snap=GeometrySnapshot(index,np.arange(1,count+1),centers,np.tile(np.eye(3),(count,1,1)))
    return obs,snap,parent,np.full(len(parent),7,np.int64)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();rows=[]
    for count in (32,128,512):
        bank=ObservationConsistency(FieldConfig(stage='R',observation_consistency=True))
        timings=[];stats=[]
        for i in range(18):
            obs,snap,parents,entities=data(count,i,1.1 if i==17 else 1.)
            started=time.perf_counter();weights,row=bank.observe(obs,snap,[],parents,entities)
            if i>=6:timings.append(time.perf_counter()-started);stats.append(row)
        rows.append(dict(patches_per_frame=count,history_budget=6,points_per_frame=count*9,
            mean_s=float(np.mean(timings)),p95_s=float(np.quantile(timings,.95)),
            history_json_bytes=len(json.dumps(bank.state()).encode()),last_corrupted_frame=stats[-1],
            last_weight_mean=float(weights.mean()),
            warning='synthetic local observations; not full frame support query or end-to-end FPS'))
    atomic_json(args.output,dict(schema='observation_consistency_microbenchmark_v1',rows=rows,matching_kernel=matching_kernel(),
        correct_plane_crop=correct_plane_changing_visible_crop(),
        process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
