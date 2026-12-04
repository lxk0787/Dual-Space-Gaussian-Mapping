#!/usr/bin/env python3
"""Resumable CPU mechanism ablation; these are NOT official paper scenes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from gmmapro.navigation.pose_spline import refine_pose_spline
from gmmapro.navigation.free_corridor import FreeCorridor
from gmmapro.navigation.ellipsoid_constraints import certify_bezier
from gmmapro.navigation.orientation_corridor import orientation_corridor_seed,seed_controls
from scipy.interpolate import BSpline


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--runs-root',type=Path,required=True)
    args=parser.parse_args();args.runs_root.mkdir(parents=True,exist_ok=True)
    sources=['scripts/run-dual-space-corridor-checks.py']+[str(p) for p in Path('src/gmmapro/navigation').glob('*.py')]
    manifest=dict(parent_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        sources={s:hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in sources},seeds=[0,1,2],
        protocol='synthetic mechanism checks, same free/obstacle validation in both arms; NOT official benchmarks',
        limits=dict(speed=1.,acceleration=1.,yaw_rate=.8,yaw_acceleration=1.),
        num_samples=25,outer_iterations=3,refinement_rounds=2,max_iterations=100)
    q=np.diag([.6**2,.16**2,.15**2]);rows=[]
    for scene in ['connected_narrow_gap','open_corridor','offset_corridor']:
        if scene=='connected_narrow_gap':
            oc=np.array([[0,.88,0],[0,-.88,0.]])
            oq=np.array([np.eye(3)*.25]*2)
            fc=np.array([[-2,0,0],[0,0,0],[2,0,0]])
            fq=np.array([np.eye(3),np.diag([16,.32**2,.5**2]),np.eye(3)])
        else:
            oc=np.empty((0,3));oq=np.empty((0,3,3))
            fc=np.array([[0,0 if scene=='open_corridor' else .25,0.]])
            fq=np.array([np.diag([16,.8**2,1.])])
        corridor=FreeCorridor(fc,fq,contract='bounded_free_cells',revision=scene)
        for seed in manifest['seeds']:
            cp=np.zeros((8,4));cp[:,0]=np.linspace(-2,2,8)
            cp[:,3]=np.pi/2-1.35*np.exp(-cp[:,0]**2/.65)
            cp[[0,-1],3]=np.pi/2 if scene=='connected_narrow_gap' else 0
            cp[1:-1,3]+=np.random.RandomState(seed).uniform(-.02,.02,6)
            if scene!='connected_narrow_gap':cp[:,1]=.9*np.sin(np.linspace(0,np.pi,8))
            for arm in ['hard_overlap','hard_overlap_free_corridor','orientation_seed_free_corridor']:
                path=args.runs_root/(scene+'-'+arm+'-s'+str(seed)+'.json')
                if path.exists():
                    packet=json.loads(path.read_text())
                    if packet['manifest']!=manifest:raise ValueError('source/config mismatch; use fresh runs-root')
                else:
                    tick=time.perf_counter()
                    try:
                        initial=cp;seed_info=None
                        if arm.startswith('orientation_seed'):
                            seed_info=orientation_corridor_seed(cp[0],cp[-1],corridor,[[0,0,0]],[q],oc,oq,yaw_slices=5)
                            if not seed_info['success']:raise RuntimeError('orientation seed: '+seed_info['reason'])
                            initial=seed_controls(seed_info['poses'],len(cp));seed_info['poses']=seed_info['poses'].tolist()
                        out=refine_pose_spline(initial,[[0,0,0]],[q],oc,oq,
                            geometry_contract='bounded_solids',height=0.,
                            free_corridor=corridor if arm.endswith('free_corridor') else None,
                            motion_limits=manifest['limits'],refinement_rounds=manifest['refinement_rounds'])
                        knots=np.r_[np.zeros(4),np.arange(1,5),np.full(4,5)]
                        curve=BSpline(knots,out.controls,3);checks=[]
                        for t in range(5):
                            a,b=curve(t),curve(t+1)
                            bezier=np.array([a,a+curve(t,nu=1)/3,b-curve(t+1,nu=1)/3,b])
                            checks.append(vars(certify_bezier(bezier,[[0,0,0]],[q],oc,oq,
                                require_free=True,free_means=fc,free_shapes=fq)))
                        result=dict(scene=scene,seed=seed,method=arm,
                            success=bool(out.accepted and all(c['certified'] for c in checks)),
                            elapsed_s=time.perf_counter()-tick,diagnostics=out.diagnostics,
                            seed_info=seed_info,
                            shared_final_free_checks=checks,controls=out.controls.tolist(),samples=out.samples.tolist())
                    except Exception as exc:
                        result=dict(scene=scene,seed=seed,method=arm,success=False,error=repr(exc),elapsed_s=time.perf_counter()-tick)
                    packet=dict(manifest=manifest,result=result,
                        geometry=dict(occupied_means=oc.tolist(),occupied_shapes=oq.tolist(),
                            free_means=fc.tolist(),free_shapes=fq.tolist(),robot_shape=q.tolist()))
                    path.write_text(json.dumps(packet,indent=2,allow_nan=False)+'\n')
                r=packet['result'];rows.append(r)
                print(json.dumps({k:r[k] for k in ('scene','seed','method','success','elapsed_s')}),flush=True)
    (args.runs_root/'complete.json').write_text(json.dumps(dict(manifest=manifest,rows=rows),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
