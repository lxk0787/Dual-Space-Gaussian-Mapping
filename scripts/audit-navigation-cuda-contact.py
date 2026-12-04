#!/usr/bin/env python3
"""Explicit-device CPU/CUDA gate. No thresholds or scene selection tuning."""
import argparse,json,os,time
from pathlib import Path
import numpy as np
from gmmapro.navigation.contact_native import load_contact
from gmmapro.navigation.contact_cuda import CudaSphereContact,CudaSphereCollision
from gmmapro.navigation import se3_body
from gmmapro.navigation.ground_benchmark import domain_from_packet
from gmmapro.navigation.se3_planner import plan_se3
from gmmapro.navigation.ompl_common import save,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--cases',type=int,default=10000);p.add_argument('--edges',type=int,default=100)
    p.add_argument('--skip-tracks',action='store_true');args=p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==args.gpu
    import torch
    torch.set_num_threads(1);native=load_contact();se3_body.optimized_contact=native;rng=np.random.default_rng(1841)
    q,_=np.linalg.qr(rng.normal(size=(args.cases,3,3)));e=np.exp(rng.uniform(np.log(1e-5),np.log(25.),(args.cases,3)))
    cov=np.einsum('nik,nk,njk->nij',q,e,q);means=rng.normal(size=(args.cases,3))*2
    kernel=CudaSphereContact(means,cov);ids=np.arange(args.cases);center=np.array([.13,-.2,.11])
    gpu=kernel.values(ids,center,.7,.23**2);cpu=np.array([[native(center-m,np.eye(3)*a,c)['value'] for a in [.7,.23**2]] for m,c in zip(means,cov)])
    np.testing.assert_allclose(gpu,cpu,rtol=2e-8,atol=2e-9)
    assert np.array_equal(gpu>1+1e-8,cpu>1+1e-8)
    # Exactly at and either side of contact, rather than random-only easy cases.
    # Derive the boundary displacement about center=0, then probe both sides.
    zero_cpu=np.array([native(-m,np.eye(3)*.23**2,c)['value'] for m,c in zip(means,cov)])
    boundary_means=means/np.sqrt(zero_cpu[:,None]);boundary=CudaSphereContact(boundary_means,cov)
    boundary_rows=[]
    for scale in [1-1e-7,1.,1+1e-7]:
        boundary.host_means[:]=boundary_means*scale
        boundary.means.copy_(torch.as_tensor(boundary.host_means,device='cuda',dtype=torch.float64))
        got=boundary.values(ids,np.zeros(3),.23**2,.23**2)
        expect=np.array([native(-m,np.eye(3)*.23**2,c)['value'] for m,c in zip(boundary.host_means,cov)])
        np.testing.assert_allclose(got[:,1],expect,rtol=2e-8,atol=2e-9)
        assert np.array_equal(got[:,1]>1+1e-8,expect>1+1e-8)
        boundary_rows.append(dict(scale=scale,max_error=float(np.max(abs(got[:,1]-expect)))))
    cfg=json.loads(Path('configs/navigation/free_clearance_v2.json').read_text());scenes=cfg['development_scenes'];rows=[]
    for scene in scenes:
        inp=Path('/runs/navigation-ground-field-v1/inputs')/scene;packet=json.loads((inp/'tasks.json').read_text());domain=domain_from_packet(packet)
        occ=np.load(inp/'occupied_geometry.npz');cpu_col=se3_body.SE3Collision(domain.body,occ['means'],occ['covariances']*4)
        gpu_col=CudaSphereCollision(domain.body,occ['means'],occ['covariances']*4)
        for _ in range(args.edges):
            a,b=domain.sample(rng,False),domain.sample(rng,False)
            ac=cpu_col.segment(a,b);bc=gpu_col.segment(a,b)
            assert ac.certified==bc.certified and ac.subdivisions==bc.subdivisions,(scene,ac,bc)
        for task in ([] if args.skip_tracks else packet['tasks'][:2]):
            a,b=np.array(task['start']),np.array(task['goal']);tick=time.perf_counter()
            cp,cd=plan_se3(a,b,cpu_col,domain,seed=0,timeout=None,max_iterations=None,rotate=False)
            cpu_s=time.perf_counter()-tick;tick=time.perf_counter()
            gp,gd=plan_se3(a,b,gpu_col,domain,seed=0,timeout=None,max_iterations=None,rotate=False)
            gpu_s=time.perf_counter()-tick
            np.testing.assert_array_equal(cp,gp)
            for name in ['iterations','edge_checks','nodes']:assert cd[name]==gd[name]
            rows.append(dict(scene=scene,task=task['task'],cpu_s=cpu_s,gpu_s=gpu_s,iterations=cd['iterations'],identical_path=True))
        print('CPU/CUDA gate scene passed',scene,flush=True)
    save(args.root/'audit.json',dict(passed=True,gpu=args.gpu,cases=args.cases,shape_contact_values=2*args.cases,
        max_error=float(np.max(abs(gpu-cpu))),boundary=boundary_rows,real_edges=len(scenes)*args.edges,tracks=rows,
        kernel=kernel.metadata,source_sha256=sha(__file__),torch=torch.__version__))

if __name__=='__main__':main()
