#!/usr/bin/env python3
"""Small CPU integration checks, explicitly NOT paper benchmark reproductions."""
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from gmmapro.navigation.pose_spline import refine_pose_spline
from gmmapro.navigation.ellipsoid_constraints import rotation_yaw

ROOT=Path(__file__).resolve().parents[1]
OUT=Path('/runs/pose-spline-kernel-check-20261014-v4')
REPORT=ROOT/'reports/latest/navigation_theory_audit_20261014'


def main():
    OUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    q=np.diag([.60**2,.16**2,.15**2]);obstacles=np.array([np.eye(3)*.50**2]*2)
    centers=np.array([[0,.88,0],[0,-.88,0.]])
    rows=[];paths={}
    files=['src/gmmapro/navigation/ellipsoid_constraints.py','src/gmmapro/navigation/pose_spline.py','scripts/run-pose-spline-kernel-check.py']
    source_hashes=[dict(path=p,sha256=hashlib.sha256((ROOT/p).read_bytes()).hexdigest()) for p in files]
    config=dict(scope='one analytic narrow-gap CPU regression fixture, not official FOCI/CDC/HRM benchmark',
        seeds=[0,1,2],control_points=8,num_samples=25,outer_iterations=3,max_iterations=100,
        proof_guided_maximum_grid_refinements=3,
        robot_shape=q.tolist(),occupied_means=centers.tolist(),occupied_shapes=obstacles.tolist(),
        no_free_information_used=True,no_dynamics_or_controller=True)
    for seed in config['seeds']:
        rng=np.random.RandomState(seed);cp=np.zeros((8,4));cp[:,0]=np.linspace(-2,2,8)
        cp[:,3]=np.pi/2-1.35*np.exp(-cp[:,0]**2/.65);cp[[0,-1],3]=np.pi/2
        cp[1:-1,3]+=rng.uniform(-.02,.02,6)
        for hard in [False,True]:
            method='overlap_plus_hard_contact' if hard else 'overlap_only'
            file=OUT/('%s-s%d.json'%(method,seed))
            if file.exists():
                packet=json.loads(file.read_text())
                if packet['config']!=config or packet.get('source_hashes')!=source_hashes:raise ValueError('frozen fixture config/source mismatch; use a new runs root')
                row=packet['result'];path=np.array(packet['samples'])
            else:
                result=refine_pose_spline(cp,[[0,0,0]],[q],centers,obstacles,geometry_contract='bounded_solids',height=0.,hard_constraints=hard)
                row=dict(method=method,seed=seed,continuous_certificate=result.accepted,**result.diagnostics)
                path=result.samples
                packet=dict(config=config,source_hashes=source_hashes,result=row,controls=result.controls.tolist(),samples=path.tolist())
                file.write_text(json.dumps(packet,indent=2,allow_nan=False)+'\n')
            rows.append(row);paths[method,seed]=path
            print(json.dumps(row),flush=True)
    (REPORT/'kernel_integration_results.json').write_text(json.dumps(dict(config=config,rows=rows),indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,method in zip(axes,['overlap_only','overlap_plus_hard_contact']):
        for c in centers:ax.add_patch(Ellipse(c[:2],1,1,color='#888888',alpha=.5))
        for seed in config['seeds']:
            p=paths[method,seed];ax.plot(p[:,0],p[:,1],label='seed '+str(seed))
        for pose in paths[method,0][::20]:
            ax.add_patch(Ellipse(pose[:2],1.2,.32,angle=np.degrees(pose[3]),fill=False,ec='#206c9a',lw=.8))
        ax.set_aspect('equal');ax.set_xlim(-3,3);ax.set_ylim(-1.8,1.8);ax.legend();ax.set_title(method+' (kernel fixture only)')
    fig.tight_layout();fig.savefig(REPORT/'pose_spline_fixture.png',dpi=170);plt.close(fig)
    (REPORT/'kernel_manifest.json').write_text(json.dumps(dict(parent_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        files=source_hashes,runs=str(OUT),cpu_only=True,
        retained_earlier_runs=['/runs/pose-spline-kernel-check-20261014','/runs/pose-spline-kernel-check-20261014-v2','/runs/pose-spline-kernel-check-20261014-v3']),indent=2)+'\n')


if __name__=='__main__':main()
