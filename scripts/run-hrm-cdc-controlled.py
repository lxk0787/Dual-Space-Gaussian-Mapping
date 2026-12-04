#!/usr/bin/env python3
"""Official HRM2D / CDC CasADi solver in a declared common geometric task track.

CDC reference time parameterization is a project adapter (not pyvelopt).
No claims of reproducing official acados MPC timings are made.
"""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np

ROOT=Path('/runs/hrm-cdc-free-controlled-20261016')
TASKS=[([.5,.5],[9,.5]),([.5,1.8],[8,3.5]),([.5,8.5],[9,8.5]),([1,5.5],[9,2]),([1,9],[8,1]),([2,.5],[8,9])]
UP=Path('/data/external/navigation_references/ca_motion_planning_optimal_control')


def validate(poses,start,goal):
    from gmmapro.navigation.ellipsoid_constraints import optimized_contact
    if not len(poses):return dict(goal_success=False,sampled_clear=False)
    dense=[]
    for a,b in zip(poses[:-1],poses[1:]):
        count=max(2,int(np.ceil(np.linalg.norm(b[:2]-a[:2])/.02))+1,int(np.ceil(abs(b[2]-a[2])/.02))+1)
        dense.extend(np.linspace(a,b,count)[:-1])
    dense.append(poses[-1]);contact=[]
    for p in dense:
        c,s=np.cos(p[2]),np.sin(p[2]);r=np.array([[c,-s,0],[s,c,0],[0,0,1]])
        shape=r@np.diag([.35**2,.2**2,1.])@r.T
        for center,axes in [([3,3],[.5,2]),([6.5,6],[1,2])]:
            contact.append(optimized_contact(np.r_[p[:2]-center,0.],shape,np.diag([axes[0]**2,axes[1]**2,1.]))['value'])
    err=float(np.linalg.norm(poses[-1,:2]-goal));start_err=float(np.linalg.norm(poses[0,:2]-start))
    clear=bool(min(contact)>=1-1e-7)
    within=bool(np.all((poses[:,:2]>=[0,-1])&(poses[:,:2]<=[10,11])))
    return dict(goal_success=bool(err<=.1 and start_err<=.1 and clear and within),sampled_clear=clear,within_center_workspace=within,
        minimum_contact_value=float(min(contact)),goal_error=err,start_error=start_err,
        path_length=float(np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1).sum()),validation_samples=len(dense),
        validation_scope='sampled ellipsoid separation; not continuous proof or physical GT')


def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=['hrm','cdc'],required=True)
    p.add_argument('--free',action='store_true');p.add_argument('--task',type=int,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--repair-hrm-refinement',action='store_true')
    args=p.parse_args();np.random.seed(args.seed)
    runroot=args.root
    out=runroot/(args.method+('-free' if args.free else '-base'))/f'seed-{args.seed}'/f'task-{args.task}'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists():raise RuntimeError('immutable task result')
    start,goal=map(np.asarray,TASKS[args.task]);yaw=float(np.arctan2(*(goal-start)[::-1]));t=time.perf_counter()
    free=np.load(ROOT/'geometry/free_geometry.npz')
    manifest=dict(method=args.method,native_free=args.free,seed=args.seed,task=args.task,start=start.tolist(),goal=goal.tolist(),yaw=yaw,
        robot_semiaxes=[.35,.2],workspace_center_bounds=[[0,10],[-1,11]],
        hrm_commit=subprocess.check_output(['git','-C','/data/external/navigation_references/hrm','rev-parse','HEAD'],text=True).strip(),
        cdc_commit=subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True).strip(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        free_geometry_sha256=hashlib.sha256((ROOT/'geometry/free_geometry.npz').read_bytes()).hexdigest(),
        adaptations='HRM2D linked unmodified core; optional interval representative bias. CDC official CasADi/IPOPT solver with common bounded A*, project arc-length reference at .6 units/s, not acados/pyvelopt.',
        timeout_s=240,threads=2,repair_hrm_refinement=args.repair_hrm_refinement)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    result={};poses=np.empty((0,3))
    try:
        if args.method=='hrm':
            np.savetxt(out/'input.txt',np.r_[start,yaw,goal,yaw][None])
            cmd=['/data/external/navigation_benchmarks/hrm2d-controlled-build/hrm2d_controlled',str(out/'input.txt'),str(out/'output.txt')]
            if args.repair_hrm_refinement:cmd[0]='/data/external/navigation_benchmarks/hrm2d-repaired-build/hrm2d_controlled'
            if args.free:
                rows=[]
                for mean,cov in zip(free['means'],free['covariances']):
                    # Exact z=0 slice of a 3D 1-sigma support, not its projection.
                    if cov[2,2]<=0:continue
                    residual=1-mean[2]**2/cov[2,2]
                    if residual<=0:continue
                    center=mean[:2]-cov[:2,2]*mean[2]/cov[2,2]
                    shape=(cov[:2,:2]-np.outer(cov[:2,2],cov[2,:2])/cov[2,2])*residual
                    if np.linalg.eigvalsh(shape).min()<=0:continue
                    inv=np.linalg.inv(shape);rows.append([*center,inv[0,0],inv[0,1],inv[1,1]])
                np.savetxt(out/'free.txt',rows);cmd.append(str(out/'free.txt'))
            with (out/'solver.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=240,check=True)
            lines=(out/'output.txt').read_text().splitlines();header=list(map(float,lines[0].split()))
            poses=np.array([list(map(float,l.split())) for l in lines[1:]]).reshape(-1,3)
            result.update(solver_success=bool(header[0]),build_s=header[1],search_s=header[2],planner_s=header[3])
        else:
            for path in [UP/'camp_cdc24_utils',UP/'camp_path_planning',UP/'camp_cdc24/cf_ellipsoid_traj_tracking']:sys.path.insert(0,str(path))
            from camp_cdc24_utils.configs import ObstacleConfig,DiffDriveRobotConfig,EllipSolverConfig
            from camp_cdc24_utils.robot_model import DiffDriveRobotModel
            from camp_cdc24_utils.utils_obstacle import compute_blocked_grids
            from camp_path_planning.a_star import AStar
            from camp_path_planning.utils import MapConfig
            from cf_ellipsoid_traj_tracking.sum_ellip_solver import SumEllipsoidSolver
            from gmmapro.navigation.free_support_bias import FreeSupportBias
            cfg=EllipSolverConfig();obs=ObstacleConfig()
            tick=time.perf_counter();astar=AStar(MapConfig(xlim=[0,10],ylim=[-1,11],resolution=[.1,.1],obs_extension=.1),start,goal)
            compute_blocked_grids(astar.map,obs)
            neighbors=astar.get_neighbor
            astar.get_neighbor=lambda s:[q for q in neighbors(s) if 0<=q[0]<100 and 0<=q[1]<120]
            if args.free:
                support=FreeSupportBias(free['means'],free['covariances']);cost=astar.cost;heuristic=astar.heuristic
                astar.cost=lambda a,b:cost(a,b)*(.5 if support.contains(np.r_[(np.array(astar.map.map_idx2float(a))+astar.map.map_idx2float(b))*.5,0.]) else 1.)
                astar.heuristic=lambda s:.5*heuristic(s)
            path,_=astar.searching();path=np.array(path)[::-1];path[0]=start;path[-1]=goal
            lengths=np.r_[0,np.linalg.norm(np.diff(path,axis=0),axis=1).cumsum()]
            result['reference_s']=time.perf_counter()-tick
            solver=SumEllipsoidSolver(DiffDriveRobotConfig(),obs,cfg);tick=time.perf_counter();solver.setup_MPC()
            result['build_s']=time.perf_counter()-tick;sim=DiffDriveRobotModel().export_simulator(.1)
            x=np.r_[start,yaw,0.,0.];states=[x.copy()];timings=[];statuses=[];controls=[];nearest=0
            for step in range(300):
                if np.linalg.norm(x[:2]-goal)<=.1:break
                nearest+=int(np.argmin(np.linalg.norm(path[nearest:]-x[:2],axis=1)))
                arc=np.minimum(lengths[-1],lengths[nearest]+np.arange(21)*.06)
                xy=np.c_[np.interp(arc,lengths,path[:,0]),np.interp(arc,lengths,path[:,1])]
                diff=np.diff(xy,axis=0);head=np.r_[np.arctan2(diff[:,1],diff[:,0]),yaw]
                head=x[2]+np.arctan2(np.sin(head-x[2]),np.cos(head-x[2]))
                ref=np.c_[xy,head,np.where(arc<lengths[-1]-.01,.6,0),np.zeros(21)]
                if step==0:solver.initialize_solver(ref)
                tick=time.perf_counter();u,_=solver.solve(x,ref);timings.append(time.perf_counter()-tick)
                statuses.append(solver._solver.stats().get('return_status'));controls.append(u.tolist())
                if not solver._solver.stats().get('success'):raise RuntimeError(str(statuses[-1]))
                x=np.asarray(sim(x0=x,p=u)['xf']).ravel();states.append(x.copy())
            poses=np.array(states)[:,:3]
            result.update(solver_success=True,cycles=len(timings),cycle_s=timings,statuses=statuses,states=np.array(states).tolist(),controls=controls,reference=path.tolist())
    except Exception as exc:result.update(solver_success=False,error=repr(exc))
    result['wall_s']=time.perf_counter()-t;result['poses']=poses.tolist()
    tick=time.perf_counter();result.update(validate(poses,start,goal));result['validation_s']=time.perf_counter()-tick
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k not in ('poses','cycle_s','states','controls','statuses','reference')}))


if __name__=='__main__':main()
