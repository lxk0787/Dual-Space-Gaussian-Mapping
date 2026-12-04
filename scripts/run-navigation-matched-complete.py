#!/usr/bin/env python3
"""Fresh matched five-method campaign; planning workers never read GT mesh.

Two scene shards at most. Five isolated persistent workers per scene, cyclic
query order, identical CPU affinity/priority and one active query per shard.
Raw paths/config/source hashes and actual campaign resource traces are saved.
"""
import argparse,contextlib,hashlib,importlib.util,json,os,platform,resource,subprocess,sys,time,traceback
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from gmmapro.navigation.ompl_common import save,sha
from gmmapro.navigation.matched_resources import ResourceSampler

REPO=Path(__file__).resolve().parents[1]
METHODS=['splat_ground','splat_clearance_corridor','splat_clearance_conic','rrt_cpu','rrt_cuda']


def external_memory_monitor(controller_pid,stop_event,target):
    # Separate process: neither planner GIL nor request-controller GIL is held
    # by expensive smaps parsing. Monitor CPU affinity excludes timed SMT cores.
    sampler=ResourceSampler(pid=controller_pid,tree=True,period=.1,full_period=1.).start()
    stop_event.wait()
    save(target,sampler.finish())


def module(name,file):
    s=importlib.util.spec_from_file_location(name,REPO/'scripts'/file);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m


def worker(args):
    # stdout is exclusively the small JSON service protocol. All upstream output
    # is logged, never parsed as a result. No mesh or GT evaluator is loaded here.
    protocol=sys.stdout;sys.stdout=sys.stderr;os.sched_setaffinity(0,{args.core})
    from gmmapro.navigation.ground_benchmark import domain_from_packet
    inp=args.inputs/args.scene;folder=args.root/'workers'/args.scene/args.method;folder.mkdir(parents=True,exist_ok=True)
    os.chdir(folder);started=time.perf_counter();use_cuda=args.method!='rrt_cpu';state={};collision=None
    setup_error=None;query=None;torch=None
    try:
        if use_cuda:
            import torch
            torch.set_num_threads(1);torch.cuda.set_device(0);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        packet=json.loads((inp/'tasks.json').read_text());domain=domain_from_packet(packet);occ=np.load(inp/'occupied_geometry.npz')
        tasks={t['task']:t for t in packet['tasks']}
        if args.method.startswith('rrt'):
            from gmmapro.navigation import se3_body
            from gmmapro.navigation.contact_native import load_contact
            from gmmapro.navigation.se3_planner import plan_se3
            if args.method=='rrt_cuda':
                from gmmapro.navigation.contact_cuda import CudaSphereCollision
                collision=CudaSphereCollision(domain.body,occ['means'],occ['covariances']*4)
            else:
                se3_body.optimized_contact=load_contact();collision=se3_body.SE3Collision(domain.body,occ['means'],occ['covariances']*4)
        else:
            cfg=json.loads((REPO/'configs/navigation/free_clearance_v2.json').read_text())
            a=SimpleNamespace(scene=args.scene,method=args.method,inputs=args.inputs,root=args.root,metric_weight=cfg['metric_weight'])
            if args.method=='splat_ground':
                m=module('matched_baseline','run-free-equations-navigation.py');query,state=m.reference.make_planner(a,occ,domain,None)
            else:
                m=module('matched_clearance','run-free-clearance-navigation.py');query,state=m.make_planner(a,occ,domain,None)
        if torch is not None:torch.cuda.synchronize()
    except Exception:setup_error=traceback.format_exc()
    setup=dict(scene=args.scene,method=args.method,pid=os.getpid(),core=args.core,nice=os.nice(0),
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),setup_s=time.perf_counter()-started,error=setup_error,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        setup_peak_torch_allocated_bytes=torch.cuda.max_memory_allocated() if torch is not None else 0,
        setup_peak_torch_reserved_bytes=torch.cuda.max_memory_reserved() if torch is not None else 0,
        python=sys.version,numpy=np.__version__,torch=torch.__version__ if torch is not None else None,
        source_mesh_loaded=False,timeout_s=None if args.method.startswith('rrt') else 60.,max_iterations=None)
    if collision is not None and hasattr(collision,'kernel'):setup['kernel']=collision.kernel.metadata
    save(folder/'setup.json',setup);print(json.dumps(dict(ready=True,setup=setup)),file=protocol,flush=True)
    for line in sys.stdin:
        request=json.loads(line)
        if request.get('stop'):break
        seed,task_id=request['seed'],request['task'];task=tasks[task_id];a,b=np.array(task['start']),np.array(task['goal']);path=spans=None;details={};first=[]
        row=dict(scene=args.scene,method=args.method,seed=seed,task=task_id,warmup=request.get('warmup',False),solver_success=False,
                 failure=None,position=request.get('position'),straight_distance_m=float(np.linalg.norm(b[:3]-a[:3])))
        before=state.copy();gpu_before=collision.kernel.statistics() if hasattr(collision,'kernel') else {}
        if torch is not None:torch.manual_seed(seed);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        checks0=collision.calls if collision is not None else 0;subs0=collision.subdivisions if collision is not None else 0
        tick=time.perf_counter()
        try:
            if setup_error:raise RuntimeError(setup_error)
            if collision is not None:
                path,details=plan_se3(a,b,collision,domain,seed=seed,timeout=None,max_iterations=None,rotate=False,
                                     on_first_solution=lambda p,d:first.append((p,d)))
            else:
                with m.reference.deadline(60) if args.method=='splat_ground' else m.parent.reference.deadline(60):
                    path,spans,details=query(a,b)
            if torch is not None:torch.cuda.synchronize()
            row['solver_success']=True
        except Exception as exc:
            row.update(failure=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc())
        row.update(query_s=time.perf_counter()-tick,details=details,
            collision_calls=collision.calls-checks0 if collision is not None else None,
            collision_subdivisions=collision.subdivisions-subs0 if collision is not None else None,
            free_query={k:int(state[k])-int(before.get(k,0)) for k in ['corridor_hits','collision_set_calls','seed_nodes_before','seed_nodes_after'] if k in state},
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            peak_torch_allocated_bytes=torch.cuda.max_memory_allocated() if torch is not None else 0,
            peak_torch_reserved_bytes=torch.cuda.max_memory_reserved() if torch is not None else 0)
        if gpu_before:row['cuda_contacts']={k:v-gpu_before[k] for k,v in collision.kernel.statistics().items()}
        # Persistence and IPC are outside query time and explicitly timed.
        tick=time.perf_counter();stem='warmup' if row['warmup'] else f'query-{seed}-{task_id:02d}'
        if path is not None:
            np.savez_compressed(folder/(stem+'.npz'),path=path,spans=np.empty((0,0,0)) if spans is None else spans,
                first_path=first[0][0] if first else np.empty((0,7)))
            row['prediction_sha256']=sha(folder/(stem+'.npz'))
        row['persistence_s']=time.perf_counter()-tick;save(folder/(stem+'.json'),row)
        print(json.dumps(dict(result=True,row=row)),file=protocol,flush=True)
    # ru_maxrss is the kernel high-water mark: no polling thread in the timed
    # process. All sampled RSS/USS/PSS observations come from the external PID.
    resource_row=dict(observed_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        observed_peak_uss_bytes=0,observed_peak_pss_bytes=0,elapsed_s=time.perf_counter()-started,
        scope='isolated planner kernel ru_maxrss, no in-worker monitoring thread',trace=[])
    save(folder/'resources.json',resource_row)
    print(json.dumps(dict(stopped=True)),file=protocol,flush=True)


def scene_job(args,scene,gpu,core):
    folder=args.root/'scenes'/scene;folder.mkdir(parents=True,exist_ok=True);begin=time.perf_counter();workers={};logs=[]
    packet=json.loads((args.inputs/scene/'tasks.json').read_text());tasks=packet['tasks'][:args.tasks]
    try:
        for method in args.methods.split(','):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='' if method=='rrt_cpu' else gpu,PYTHONPATH=str(REPO/'src'),
                PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
            log=(folder/(method+'.log')).open('a');logs.append(log);tick=time.perf_counter()
            cmd=[sys.executable,__file__,'--mode','worker','--root',str(args.root),'--inputs',str(args.inputs),
                 '--scene',scene,'--method',method,'--core',str(core)]
            process=subprocess.Popen(cmd,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
            workers[method]=process;raw=process.stdout.readline()
            if not raw:raise RuntimeError('worker startup failed: '+method)
            ready=json.loads(raw);ready['process_start_to_ready_s']=time.perf_counter()-tick
            save(folder/(method+'-ready.json'),ready)
            if ready['setup']['error']:raise RuntimeError('planner setup failed: '+method+' '+ready['setup']['error'])
        # Heavy /proc/smaps reads MUST NOT run in idle planner processes on
        # the timed CPU core. Parent sampler does them on excluded cores.
        import psutil
        idle_start=time.perf_counter();cpu_before={m:sum(psutil.Process(p.pid).cpu_times()[:2]) for m,p in workers.items()}
        time.sleep(2.)
        idle_wall=time.perf_counter()-idle_start
        idle={m:(sum(psutil.Process(p.pid).cpu_times()[:2])-cpu_before[m])/idle_wall for m,p in workers.items()}
        save(folder/'idle_calibration.json',dict(wall_s=idle_wall,cpu_fraction=idle,limit_per_worker=.02))
        assert max(idle.values())<.02,'Resource instrumentation or idle backend consumes timed CPU core'
        def call(method,request):
            p=workers[method];tick=time.perf_counter();p.stdin.write(json.dumps(request)+'\n');p.stdin.flush();raw=p.stdout.readline()
            if not raw:raise RuntimeError('worker disappeared: '+method)
            row=json.loads(raw)['row'];row['service_wall_s']=time.perf_counter()-tick
            row.update(device_pair=gpu,cpu_core=core)
            stem='warmup' if request.get('warmup') else f"query-{request['seed']}-{request['task']:02d}"
            save(args.root/'workers'/scene/method/(stem+'.json'),row)
            return row
        methods=args.methods.split(',')
        for method in methods:call(method,dict(seed=0,task=tasks[0]['task'],warmup=True))
        completed=[]
        for index,(seed,task) in enumerate((s,t) for s in map(int,args.seeds.split(',')) for t in tasks):
            offset=index%len(methods)
            for position,method in enumerate(methods[offset:]+methods[:offset]):
                row=call(method,dict(seed=seed,task=task['task'],position=position));completed.append(row)
                save(folder/'progress.json',dict(completed=len(completed),expected=len(methods)*len(tasks)*len(args.seeds.split(',')),
                    last={k:row[k] for k in ['method','seed','task','query_s','solver_success']},elapsed_s=time.perf_counter()-begin))
        result=dict(scene=scene,queries=len(completed),errors=sum(not r['solver_success'] for r in completed),gpu=gpu,core=core)
    except Exception:
        result=dict(scene=scene,worker_error=traceback.format_exc(),gpu=gpu,core=core)
    finally:
        for method,p in workers.items():
            if p.poll() is None:
                try:p.stdin.write('{"stop":true}\n');p.stdin.flush();p.stdout.readline();p.wait()
                except (BrokenPipeError,OSError):pass
        for log in logs:log.close()
    result['scene_wall_s']=time.perf_counter()-begin;save(folder/'complete.json',result);print(json.dumps(result),flush=True);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['run','worker'],default='run');p.add_argument('--root',type=Path,required=True)
    p.add_argument('--inputs',type=Path,default=Path('/runs/navigation-ground-field-v1/inputs'));p.add_argument('--gpu-pairs',default='')
    p.add_argument('--cores',default='12,78');p.add_argument('--scenes',default='all');p.add_argument('--methods',default=','.join(METHODS))
    p.add_argument('--seeds',default='0,1,2');p.add_argument('--tasks',type=int,default=10);p.add_argument('--scene');p.add_argument('--method');p.add_argument('--core',type=int)
    p.add_argument('--gate',type=Path,default=Path('/runs/navigation-matched-gate-20261106/audit.json'));args=p.parse_args()
    args.root=args.root.resolve();args.inputs=args.inputs.resolve()
    if args.mode=='worker':worker(args);return
    gate=json.loads(args.gate.read_text());assert gate['passed'] and len(gate['tracks'])==8,'CPU/CUDA full path gate required'
    assert gate['kernel']['source_sha256']==sha(REPO/'src/gmmapro/navigation/contact_cuda.cu')
    devices=args.gpu_pairs.split(',');cores=list(map(int,args.cores.split(',')));assert 1<=len(devices)<=2 and len(devices)==len(cores)
    scenes=sorted(d.name for d in args.inputs.iterdir() if (d/'manifest.json').exists()) if args.scenes=='all' else args.scenes.split(',')
    sources=[Path(__file__).resolve(),*sorted((REPO/'src/gmmapro/navigation').glob('*.py')),*sorted((REPO/'src/gmmapro/navigation').glob('*.cu')),
             REPO/'src/gmmapro/navigation/contact_native.cpp',REPO/'scripts/run-free-clearance-navigation.py',
             REPO/'scripts/run-free-equations-navigation.py',REPO/'scripts/run-ground-splat.py',REPO/'configs/navigation/free_clearance_v2.json']
    contract=dict(protocol='fresh-matched-ground-sphere-v1',scenes=scenes,methods=args.methods.split(','),seeds=list(map(int,args.seeds.split(','))),tasks=args.tasks,
        devices=devices,cores=cores,radius_m=.23,occupied_sigma=2,free_sigma=3,rrt_timeout=None,rrt_iterations=None,splat_timeout_s=60,
        blas_threads=1,warmups_per_scene_method=1,query_order='cyclic rotation per seed/task; one active request per scene',
        resource_sampling='worker kernel ru_maxrss only; separate process RSS100ms / smaps1s, excluded CPU/SMT cores; idle CPU calibration2s <2%',
        map_scope='existing full native occupied/free, identical across methods; no mapping rerun',
        inputs={s:{n:sha(args.inputs/s/n) for n in ['tasks.json','occupied_geometry.npz','free_geometry.npz','mesh.npz','manifest.json']} for s in scenes},
        sources={str(f.relative_to(REPO)):sha(f) for f in sources},gate_sha256=sha(args.gate),
        official_splat_commit='e996e229daca4e25703a13243541371290a6f7f8',parameters=json.loads((REPO/'configs/navigation/free_clearance_v2.json').read_text()))
    args.root.mkdir(parents=True,exist_ok=True);manifest=args.root/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['contract']==contract,'frozen campaign source/config changed'
    else:save(manifest,dict(contract=contract,integration=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        git_status=subprocess.check_output(['git','status','--short'],cwd=REPO,text=True),python=sys.version,platform=platform.platform(),
        gpu_snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,utilization.gpu','--format=csv'],text=True)))
    excluded=set(cores)
    for core in cores:
        for chunk in Path(f'/sys/devices/system/cpu/cpu{core}/topology/thread_siblings_list').read_text().strip().split(','):
            if '-' in chunk:
                a,b=map(int,chunk.split('-'));excluded.update(range(a,b+1))
            else:excluded.add(int(chunk))
    monitor_cores=os.sched_getaffinity(0)-excluded;assert monitor_cores
    os.sched_setaffinity(0,monitor_cores)
    import multiprocessing as mp
    context=mp.get_context('fork');monitor_stop=context.Event()
    monitor=context.Process(target=external_memory_monitor,args=(os.getpid(),monitor_stop,args.root/'campaign_resources.json'))
    monitor.start();started=time.perf_counter();status=[]
    def shard(index):
        rows=[]
        for scene in scenes[index::len(devices)]:
            existing=args.root/'scenes'/scene/'complete.json'
            if existing.exists() and 'worker_error' not in json.loads(existing.read_text()):rows.append(json.loads(existing.read_text()));continue
            rows.append(scene_job(args,scene,devices[index],cores[index]))
        return rows
    try:
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            for f in as_completed([pool.submit(shard,i) for i in range(len(devices))]):status+=f.result();save(args.root/'status.json',status)
    finally:
        monitor_stop.set();monitor.join()
    assert monitor.exitcode==0,'Resource collector failed'
    save(args.root/'complete.json',dict(scenes=len(status),expected_scenes=len(scenes),queries=sum(r.get('queries',0) for r in status),
        failures=[r for r in status if r.get('worker_error') or r.get('errors')],wall_s=time.perf_counter()-started,
        note='Actual controlled planning campaign wall time. Includes serial setup, warmups, IPC, persistence and idle co-resident workers. GT validation is a separate stage.'))

if __name__=='__main__':main()
