#!/usr/bin/env python3
"""Same real-capture endpoints, genuine official grid + best native-free SOCP."""
import argparse,json,os,subprocess,time,resource
from pathlib import Path
import numpy as np
from gmmapro.real_capture.io import atomic_json,sha256


def worker(a):
    import torch
    from gmmapro.real_capture.navigation import planning_geometry
    from gmmapro.real_capture.refined_navigation import sphere_body
    from gmmapro.real_capture.measured_stairs import transition_roi
    from gmmapro.real_capture.measured_ramps import MeasuredRampDomain,doorway_ramp_roi
    from gmmapro.real_capture.native_ramp_planner import make_native_planner
    from gmmapro.real_capture.ground_surface import IndexedCollision
    from gmmapro.navigation.pose_spline_contract import certify_spans,evaluate_spans
    torch.set_num_threads(2);torch.manual_seed(a.seed);np.random.seed(a.seed)
    torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats()
    a.output.mkdir(parents=True,exist_ok=False);cfg=json.loads((a.root/'config.resolved.json').read_text())
    profile=json.loads(Path('/runs/go2w_refined_20261107/capture3/profiles-final/profiles.json').read_text())
    support_path=Path('/runs/go2w_refined_20261107/capture3/ground-support-complete/ground_support.npz');s=np.load(support_path)
    with np.load(cfg['geometry']) as z:occupied,free,_=planning_geometry(z)
    body=sphere_body(.13);points=s['centers'];lo=np.minimum(points.min(0),occupied['means'].min(0))-2;hi=np.maximum(points.max(0),occupied['means'].max(0))+2
    source=Path('src/gmmapro/real_capture/native_ramp_planner.py');source_hash=sha256(source)
    seeds=[int(s) for s in a.seeds.split(',')] if a.seeds else [a.seed]
    if len(seeds)!=len(set(seeds)):raise ValueError('Duplicate seeds')
    if a.stage=='missions':
        if a.gate_dir is None:raise ValueError('Pass --gate-dir for validated matching native-grid gate')
        gate=json.loads((a.gate_dir/'results.json').read_text());gate_cfg=json.loads((a.gate_dir/'config.resolved.json').read_text())
        if len(gate['tasks'])!=1 or gate['tasks'][0]['status']!='certified_estimated_map':raise ValueError('Native-grid gate did not pass')
        if gate_cfg['adapter_sha256']!=source_hash or gate_cfg['spacing_m']!=[a.xy,a.xy,a.z] or gate['geometry_sha256']!=sha256(cfg['geometry']):raise ValueError('Changed native-grid algorithm/config after gate')
    resolved=dict(seed=a.seed,stage=a.stage,gpu=a.gpu,radius_m=.13,occupied_sigma=2,free_sigma=3,
        spacing_m=[a.xy,a.xy,a.z],best_candidate='splat_clearance_conic',metric_weight=.001,clearance_weight=100.,
        clearance_margin_m=.013,geometry=cfg['geometry'],geometry_sha256=sha256(cfg['geometry']),
        support_sha256=sha256(support_path),trajectory_sha256=cfg['trajectory_sha256'],profile_sha256=cfg['profile_sha256'],
        adapter_sha256=source_hash,upstream_splat_commit='e996e229',
        best_source_config_sha256=sha256('configs/navigation/free_clearance_v2.json'),
        grid_reopening=False,seed_shortcutting=False,endpoint_connector='exact endpoints retained, at most .2m local grid neighborhood',
        integration_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        scope='Original native occupied observations unchanged; slope support compiled as separate map layer. Grid centers are proposals; final entire curves independently certified.')
    resolved.update(seeds=seeds,gate_dir=str(a.gate_dir) if a.gate_dir else None,
                    preset_sha256=sha256('configs/real_capture/native_ramp_planner_v1.json'))
    if a.tasks_json is not None:
        if a.stage!='missions':raise ValueError('Custom fixed tasks require the validated missions stage')
        resolved.update(tasks_json=str(a.tasks_json),tasks_sha256=sha256(a.tasks_json),
                        task_loader_sha256=sha256('src/gmmapro/real_capture/fixed_tasks.py'),
                        task_scope='Explicit new fixed-endpoint cohort; do not mix with historical 54 tasks')
    atomic_json(a.output/'config.resolved.json',resolved)
    d=MeasuredRampDomain(body,lo,hi,points,float(s['spacing']),view_counts=s['view_counts'],roi=transition_roi(profile),ramp_roi=doorway_ramp_roi(profile))
    start=time.perf_counter();planner,eq,spline,atlas,diagnostics,supported,blocked=make_native_planner(occupied,free,d,spacing=(a.xy,a.xy,a.z))
    setup_s=time.perf_counter()-start
    np.savez_compressed(a.output/'planning_map_layer.npz',supported=supported,blocked=blocked,origin=diagnostics['origin'],spacing=diagnostics['spacing_m'])
    collision=IndexedCollision(body,occupied['means'],occupied['covariances']*4)
    if a.stage=='gate':
        old=json.loads((a.root/'fixed-gate/results.json').read_text());tasks=[dict(query_id='fixed_gate',arrival_policy='same_endpoints',start=old['start'],goal=old['goal'])]
    elif a.tasks_json is not None:
        from gmmapro.real_capture.fixed_tasks import load_fixed_tasks
        tasks=load_fixed_tasks(a.tasks_json)
    else:
        tasks=[t for i in range(2) for t in json.loads((a.root/f'navigation-shard-{i}/results.json').read_text())['tasks']]
    rows=[]
    repeated=[(seed,task) for seed in seeds for task in tasks]
    for seed,task in repeated:
        torch.manual_seed(seed);np.random.seed(seed)
        t=time.perf_counter();r={k:task[k] for k in ['query_id','arrival_policy','start','goal']};r.update(status='failed',seed=a.seed)
        for key in ['object_id','member_object_ids','reference_frame','target_scope']:
            if key in task:r[key]=task[key]
        r['seed']=seed
        try:
            with eq.routing_context():value=planner.generate_path(torch.as_tensor(task['start'],device='cuda:0',dtype=torch.float64),torch.as_tensor(task['goal'],device='cuda:0',dtype=torch.float64))
            cp=np.asarray(spline.coeffs).transpose(0,2,1);spans=np.concatenate([cp,np.zeros_like(cp)],axis=2);cert=certify_spans(spans,collision,domain=d,max_depth=14)
            if not cert['valid']:raise ValueError('Independent full-curve collision/support check rejected')
            xyz=evaluate_spans(spans,81)[:,:3];path=a.output/(task['query_id']+'-'+task['arrival_policy']+f'-s{seed}.npz')
            if max(np.linalg.norm(xyz[0]-task['start']),np.linalg.norm(xyz[-1]-task['goal']))>1e-4:raise ValueError('Changed original task endpoint')
            np.savez_compressed(path,xyz=xyz,bezier_spans=spans)
            r.update(status='certified_estimated_map',path=str(path),path_length_m=float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum()),
                path_sha256=sha256(path),certificate=cert,official_times={k:float(v) for k,v in value.items() if k.startswith('times_')},equations=eq.last)
        except (ValueError,RuntimeError,IndexError,TypeError) as exc:r.update(error=type(exc).__name__+': '+str(exc))
        r['elapsed_s']=time.perf_counter()-t;rows.append(r);print(seed,r['query_id'],r['arrival_policy'],r['status'],r['elapsed_s'],r.get('error',''),flush=True)
        atomic_json(a.output/'progress.json',dict(tasks=rows,setup_s=setup_s,diagnostics=diagnostics))
    if sha256(source)!=source_hash:raise ValueError('Native ramp adapter changed while running')
    if a.tasks_json is not None and sha256(a.tasks_json)!=resolved['tasks_sha256']:raise ValueError('Fixed tasks changed while running')
    atomic_json(a.output/'results.json',dict(schema='real_capture_official_native_grid_ramp_v1',tasks=rows,setup_s=setup_s,diagnostics=diagnostics,
        atlas=atlas.statistics(),radius_m=.13,occupied_sigma=2,geometry_sha256=sha256(cfg['geometry']),support_sha256=sha256(support_path),
        planning_map_layer_bytes=(a.output/'planning_map_layer.npz').stat().st_size,peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
        peak_torch_allocated_bytes=int(torch.cuda.max_memory_allocated()),gpu=a.gpu,seed=a.seed,seeds=seeds,
        physical_robot_control=False,ground_truth_available=False,collision_map_overlay_unchanged=True,
        generator_sha256=sha256(__file__),adapter_sha256=sha256(Path('src/gmmapro/real_capture/native_ramp_planner.py'))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/go2w_ramp_outdoor_20261109'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',type=int,default=7);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--seeds');p.add_argument('--gate-dir',type=Path);p.add_argument('--tasks-json',type=Path)
    p.add_argument('--stage',choices=['gate','missions'],default='gate');p.add_argument('--xy',type=float,default=.1);p.add_argument('--z',type=float,default=.02);p.add_argument('--worker',action='store_true');a=p.parse_args()
    if a.worker:worker(a)
    else:
        snapshot=subprocess.check_output(['nvidia-smi','--id',str(a.gpu),'--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv'],text=True);print(snapshot,flush=True)
        command=['/data/external/navigation_benchmarks/splatplan-env/bin/python',str(Path(__file__).resolve()),'--worker','--root',str(a.root),'--output',str(a.output),'--gpu',str(a.gpu),'--stage',a.stage,'--xy',str(a.xy),'--z',str(a.z),'--seed',str(a.seed)]
        if a.seeds:command+=['--seeds',a.seeds]
        if a.gate_dir:command+=['--gate-dir',str(a.gate_dir)]
        if a.tasks_json:command+=['--tasks-json',str(a.tasks_json)]
        env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(a.gpu),PYTHONPATH='src',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',LD_PRELOAD='/opt/conda/envs/gmmappro/lib/libstdc++.so.6')
        start=time.perf_counter();returncode=subprocess.call(command,env=env)
        if a.output.exists():atomic_json(a.output/'execution.json',dict(returncode=returncode,elapsed_s=time.perf_counter()-start,
            command=command,gpu_snapshot=snapshot,generator_sha256=sha256(__file__)))
        raise SystemExit(returncode)
