"""Frozen two-scene development gate followed by 20-scene, three-seed transfer.

No training/mapping function receives GT packets. Completed five-baseline runs
are immutable references, not jobs in this queue. A failed gate blocks transfer.
"""
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from ..outdoor.field_replay import atomic_json,digest

ROOT=Path(__file__).resolve().parents[3]
BASE=Path('/runs/outdoor-baselines-full-v4-20260922')
DEV=('kitti360-0000','semantickitti-0008')
VARIANTS={'Q':('Q',.1),'R':('R',.1),'F':('F',.1),'D0':('D',0.),'D1':('D',.1),'D3':('D',.3),'O':('O',.1),'S':('S',.1)}
PROPOSALS={'kitti360-0000':'/runs/outdoor-unified-20260915/proposals-kitti360-r2',
           'semantickitti-0008':'/runs/deadline-20260912-outdoor-dev/fastsam-s-full/seq08'}
REFERENCE={'B7':'/runs/outdoor-u7-road-focus-20260922/full-',
           'B18':'/runs/outdoor-u18-road-odds-20260922/full-'}


def read(path):return json.loads(Path(path).read_text())
def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()


def implementation_files():
    paths=list((ROOT/'src/gmmapro').rglob('*.py'))
    paths+=list((ROOT/'scripts').glob('*outdoor-field*.py'))
    paths += [ROOT/'scripts/run-semantickitti-outdoor-benchmark.py',ROOT/'scripts/evaluate-outdoor-candidate-full.py',
              ROOT/'scripts/generate-outdoor-fastsam-proposals.py',ROOT/'scripts/evaluate-outdoor-full-baseline.py',
              ROOT/'configs/benchmark/outdoor_field_v1.json',ROOT/'configs/benchmark/outdoor_static_unified_v2.lock.json']
    paths+=list((ROOT/'configs/benchmark').glob('outdoor_unified*.json'))
    path=ROOT/read(ROOT/'configs/benchmark/outdoor_field_v1.json')['reference_config']
    while True:
        paths.append(path);parent=read(path).get('extends')
        if not parent:break
        path=path.parent/parent
    paths+=list((ROOT/'tests').glob('test_outdoor_field*.py'))+[ROOT/'tests/test_outdoor_candidate_eval.py']
    build=Path(read(ROOT/'configs/benchmark/outdoor_field_v1.json')['native_build'])
    paths+=list((build/'python').glob('gmmap_cpp*.so'))
    paths += [Path('/checkpoints/FastSAM/FastSAM-s.pt'),Path('/checkpoints/CLIP/ViT-B-16.pt')]
    model=Path('/checkpoints/huggingface/models--nvidia--segformer-b0-finetuned-cityscapes-1024-1024')
    paths += [p for p in model.glob('snapshots/*/*') if p.is_file()]
    paths += [p for p in model.glob('refs/*') if p.is_file()]
    return sorted(set(paths))


def check_sources(root):
    for path,sha in read(root/'source_lock.json')['files'].items():
        if digest(path)!=sha:raise RuntimeError('frozen implementation changed: '+path)


def prepare(root, engineering):
    root=Path(root)
    if (root/'plan.json').exists():check_sources(root);return
    proof=read(engineering)
    if proof.get('status')!='passed' or not proof.get('online_replay_parity_both_datasets'):
        raise ValueError('engineering readiness missing')
    expected={str(p) for p in implementation_files()}
    if set(proof.get('implementation_files',{}))!=expected or len(proof.get('artifacts',{}))<7 or proof.get('tests_passed',0)<1170:
        raise ValueError('readiness needs complete hashed source and actual test artifacts, not a boolean')
    for path,sha in proof['artifacts'].items():
        if digest(path)!=sha:raise ValueError('engineering artifact changed: '+path)
    for path,sha in proof['implementation_files'].items():
        if digest(path)!=sha:raise ValueError('engineering source changed: '+path)
    root.mkdir(parents=True,exist_ok=True)
    source=dict(commit=git('rev-parse','HEAD'),files={str(p):digest(p) for p in implementation_files()},
                engineering=dict(path=str(engineering),sha256=digest(engineering)),dirty=git('status','--short'))
    atomic_json(root/'source_lock.json',source)
    scenes=read(BASE/'plan.json')['scenes'];tasks=[]
    def task(name,op,scene=None,needs=(),resource='cpu',**params):
        t=dict(id=name,operation=op,scene=scene,needs=list(needs),resource=resource,params=params,status='pending',attempts=[])
        tasks.append(name);atomic_json(root/'tasks'/f'{name}.json',t)
    for scene in scenes:
        key=scene['key']
        for seed in (0,1,2):
            sensor={k:scene[k] for k in ('dataset','sequence','root','start','end','step','selected_frames','input_hash')}
            sensor.update(schema='outdoor_field_sensor_v1',seed=seed)
            atomic_json(root/'sensors'/f'{key}-s{seed}.json',sensor)
        if key not in DEV:
            task('proposal-'+key,'proposal',key,needs=['parity'],resource='gpu')
    for key in DEV:
        for base in REFERENCE:task('score-'+base+'-'+key,'score_reference',key,base=base)
        task('capture-'+key,'capture',key,resource='gpu')
        for variant in VARIANTS:
            task('replay-'+variant+'-'+key,'replay',key,needs=['capture-'+key],variant=variant)
            task('score-'+variant+'-'+key,'score',key,needs=['replay-'+variant+'-'+key],map_task='replay-'+variant+'-'+key,variant=variant)
    task('select','select',needs=['score-'+v+'-'+k for k in DEV for v in ('B18',*VARIANTS)])
    for key in DEV:task('online-'+key,'online',key,needs=['select'],resource='gpu')
    task('parity','parity',needs=['online-'+k for k in DEV])
    for seed in (0,1,2):
        for scene in scenes:
            key=scene['key'];name=f'map-{key}-s{seed}'
            needs=['parity']+(['proposal-'+key] if key not in DEV else [])
            task(name,'transfer',key,needs=needs,resource='gpu',seed=seed)
            task('score-'+name,'score',key,needs=[name],map_task=name,seed=seed,variant='selected')
    task('final-report','report',needs=['score-'+f'map-{s["key"]}-s{seed}' for seed in (0,1,2) for s in scenes])
    atomic_json(root/'plan.json',dict(schema='outdoor_field_suite_v1',tasks=tasks,scenes=scenes,
        development=list(DEV),variants=VARIANTS,seeds=[0,1,2],maximum_gpus=2,maximum_cpu_workers=2,
        note='cached FastSAM seed0 masks shared across mapping seeds; repeated deterministic results are reported, not invented variance',
        protocol=read(ROOT/'configs/benchmark/outdoor_baselines_full_v4.json'),created=time.time()))


@contextmanager
def lock(path,blocking=True):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|(0 if blocking else fcntl.LOCK_NB))
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)


def states(root):return {k:read(root/'tasks'/f'{k}.json') for k in read(root/'plan.json')['tasks']}
def output(root,name):return Path(read(root/'tasks'/f'{name}.json')['output'])


def gpu_ready(index):
    raw=subprocess.check_output(['nvidia-smi',f'--id={index}','--query-gpu=name,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    name,uuid,free,util=map(str.strip,raw.strip().split(','))
    return 'Blackwell' not in name and int(free)>=12000 and int(util)<=20,raw.strip()


def environment(gpu=None):
    env=os.environ.copy();env.update(PYTHONPATH=str(ROOT/'src'),CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
        CUDA_DEVICE_ORDER='PCI_BUS_ID',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1')
    return env


def execute(root,t,gpu,log):
    key=t['scene'];params=t['params'];op=t['operation'];dest=Path(t['output'])
    def run(command):
        with log.open('a') as f:
            f.write(json.dumps(list(map(str,command)))+'\n');f.flush()
            subprocess.run(list(map(str,command)),cwd=ROOT,env=environment(gpu),stdout=f,stderr=subprocess.STDOUT,check=True)
    python=sys.executable
    if op in ('select','parity','report'):
        if op=='select':select(root,dest)
        elif op=='parity':parity(root,dest)
        else:
            run([python,ROOT/'scripts/report-outdoor-field.py','--root',root,'--output',dest])
        return
    sensor=read(root/'sensors'/f'{key}-s0.json')
    if op=='proposal':
        run([python,ROOT/'scripts/generate-outdoor-fastsam-proposals.py','--output',dest,'--gpu',gpu,
             '--dataset',sensor['dataset'],'--dataset-root',sensor['root'],'--sequence',sensor['sequence'],
             '--start',sensor['start'],'--end',sensor['end'],'--step',sensor['step']]);return
    if op.startswith('score'):
        dest.mkdir(parents=True,exist_ok=True)
        job=read(BASE/'jobs'/f'{key}-OVI-s0.json');job.update(method=params.get('base',params.get('variant','selected')),seed=params.get('seed',0))
        atomic_json(dest/'job.json',job)
        surface=Path(REFERENCE[params['base']]+sensor['dataset'])/'raw_predictions/gmmap.npz' if op=='score_reference' else output(root,params['map_task'])/'raw_predictions/gmmap.npz'
        run([python,ROOT/'scripts/evaluate-outdoor-candidate-full.py','--job',dest/'job.json','--queries',BASE/'queries'/key,
             '--surface',surface,'--output',dest/'evaluation','--native-instances','--neighbor-cache',root/'shared-neighbors']);return
    if op=='replay':
        stage,strength=VARIANTS[params['variant']];reference=output(root,'capture-'+key)
        run([python,ROOT/'scripts/run-outdoor-field-candidate.py','--mode','replay','--dataset',sensor['dataset'],
             '--stage',stage,'--diffusion-lambda',strength,'--output',dest,'--replay',reference/'replay','--reference',reference]);return
    selected=read(output(root,'select')/'selection.json') if op in ('online','transfer') else None
    stage,strength=(selected['stage'],selected['diffusion_lambda']) if selected else ('F',.1)
    proposal=PROPOSALS.get(key) or str(output(root,'proposal-'+key))
    # Seed0 developer verification is already the exact full online run.
    if op=='transfer' and key in DEV and params['seed']==0:
        source=output(root,'online-'+key)
        t['output']=str(source);t['reused_online_verification']=True;return
    command=[python,ROOT/'scripts/run-outdoor-field-candidate.py','--mode','capture' if op=='capture' else 'online',
        '--dataset',sensor['dataset'],'--stage',stage,'--diffusion-lambda',strength,'--output',dest,
        '--gpu',gpu,'--proposals',proposal,'--sensor-job',root/'sensors'/f'{key}-s{params.get("seed",0)}.json']
    if op in ('capture','online'):command+=['--replay',dest/'replay','--capture-regions']
    run(command)


def primary(directory):
    q=read(directory/'evaluation/aggregate.json')['native-native-0.5m']['all']
    ap=read(directory/'evaluation/ap_aggregate.json')['native-native-0.5m']['all']['agnostic']
    return dict(semantic_miou=q['semantic']['miou'],ap50=ap['0.5'],
        fragment=q['diagnostics']['fragment_error_frame_mean'],merge=q['diagnostics']['merge_error_frame_mean'],
        unlabeled=q['diagnostics']['unlabeled_thing_frame_mean'])


def admissibility(base,candidate):
    if any(v is None for v in list(base.values())+list(candidate.values())):return False
    return all(candidate[k]>=base[k]-.01 for k in ('semantic_miou','ap50')) and all(candidate[k]<=base[k]+.01 for k in ('fragment','merge','unlabeled'))


def select(root,dest):
    base={k:primary(output(root,'score-B18-'+k)) for k in DEV};rows=[]
    for variant,(stage,strength) in VARIANTS.items():
        scores={k:primary(output(root,'score-'+variant+'-'+k)) for k in DEV}
        acceptable=all(admissibility(base[k],scores[k]) for k in DEV)
        gain=min((scores[k][m]-base[k][m])/.03 for k in DEV for m in ('semantic_miou','ap50'))
        sizes=[(output(root,'replay-'+variant+'-'+k)/'field_map/field_query.npz').stat().st_size for k in DEV]
        timing=[r['update_s'] for k in DEV for r in read(output(root,'replay-'+variant+'-'+k)/'frame_timing.json')]
        import numpy as np
        rows.append(dict(variant=variant,stage=stage,diffusion_lambda=strength,accepted=acceptable,
            worst_normalized_coprimary_delta=gain,query_bytes=sum(sizes),p95_s=float(np.percentile(timing,95)),scores=scores))
    candidates=[r for r in rows if r['accepted']]
    dest.mkdir(parents=True,exist_ok=True);atomic_json(dest/'development_gate.json',dict(base=base,variants=rows))
    if not candidates:raise RuntimeError('no unified candidate passed both development scenes; transfer blocked, no retuning here')
    chosen=min(candidates,key=lambda r:(-r['worst_normalized_coprimary_delta'],r['query_bytes'],r['p95_s'],list(VARIANTS).index(r['variant'])))
    atomic_json(dest/'selection.json',dict(chosen,status='frozen',configuration_sha256=digest(ROOT/'configs/benchmark/outdoor_field_v1.json'),
        limitation='development acceptance, not proof of outperforming baselines or realtime'))


def parity(root,dest):
    import numpy as np
    chosen=read(output(root,'select')/'selection.json')['variant'];rows=[]
    for key in DEV:
        live=output(root,'online-'+key);replay=output(root,'replay-'+chosen+'-'+key)
        a=read(live/'field_observations.json');b=read(replay/'decoded_label_signatures.json')
        equal=len(a)==len(b) and all(x['decoded_label_sha256']==y['labels_sha256'] for x,y in zip(a,b))
        with np.load(live/'raw_predictions/gmmap.npz') as x,np.load(replay/'raw_predictions/gmmap.npz') as y:
            surface=all(x[k].shape==y[k].shape and np.allclose(x[k],y[k],atol=1e-6,rtol=1e-5) for k in ('xyz','confidence'))
            labels=all(np.array_equal(x[k],y[k]) for k in ('labels','instance_ids'))
        rows.append(dict(scene=key,per_frame_identity_equal=equal,surface_equal=surface,exported_labels_equal=labels))
    dest.mkdir(parents=True,exist_ok=True);atomic_json(dest/'parity.json',rows)
    if not all(r['per_frame_identity_equal'] and r['surface_equal'] and r['exported_labels_equal'] for r in rows):
        raise RuntimeError('full online/replay mismatch: transfer blocked')


def run_queue(root,gpus,poll_seconds=30):
    """One orchestrator, <=2 GPU and <=2 CPU task subprocesses, durable receipt."""
    if len(gpus)>2 or len(set(gpus))!=len(gpus):raise ValueError('at most two distinct GPUs')
    with lock(root/'orchestrator.lock',False):
        check_sources(root);active={}
        # An orphan may still be running after loss of its controller. Never
        # relaunch it based on PID alone: record and stop for explicit recovery.
        if any(t['status']=='running' for t in states(root).values()):
            raise RuntimeError('orphan running state requires status/recovery, not duplicate launch')
        while True:
            current=states(root)
            for name,proc in list(active.items()):
                code=proc.poll()
                if code is None:continue
                t=read(root/'tasks'/f'{name}.json')
                if code and t['status']=='running':
                    t.update(status='failed',error='worker exited without completion receipt',returncode=code)
                    atomic_json(root/'tasks'/f'{name}.json',t)
                del active[name]
            current=states(root)
            for name,t in current.items():
                if t['status']=='pending' and any(current[d]['status'] in ('failed','blocked') for d in t['needs']):
                    t.update(status='blocked',reason='dependency failed');atomic_json(root/'tasks'/f'{name}.json',t)
            current=states(root)
            ready=[t for t in current.values() if t['status']=='pending' and all(current[d]['status']=='complete' for d in t['needs'])]
            occupied={current[n].get('gpu') for n in active if current[n]['resource']=='gpu'}
            cpu=sum(current[n]['resource']=='cpu' for n in active)
            for t in ready:
                gpu=None;device=None
                if t['resource']=='cpu':
                    if cpu>=2:continue
                else:
                    for g in gpus:
                        if g in occupied:continue
                        ok,description=gpu_ready(g)
                        if ok:gpu=g;device=description;break
                    if gpu is None:continue
                check_sources(root)
                attempt=len(t['attempts'])+1
                if attempt>2:
                    t.update(status='failed',error='bounded retry budget exhausted');atomic_json(root/'tasks'/f'{t["id"]}.json',t);continue
                t.update(status='running',gpu=gpu,device=device,started=time.time(),output=str(root/'attempts'/t['id']/f'a{attempt}'))
                t['attempts'].append(dict(number=attempt,started=t['started'],output=t['output']))
                atomic_json(root/'tasks'/f'{t["id"]}.json',t)
                log=root/'logs'/f'{t["id"]}-a{attempt}.log';log.parent.mkdir(parents=True,exist_ok=True)
                with log.open('a') as f:
                    proc=subprocess.Popen([sys.executable,ROOT/'scripts/run-outdoor-field-suite.py','worker','--root',root,'--task',t['id']],
                        cwd=ROOT,env=environment(gpu),stdout=f,stderr=subprocess.STDOUT)
                t['pid']=proc.pid;atomic_json(root/'tasks'/f'{t["id"]}.json',t);active[t['id']]=proc
                if gpu is None:cpu+=1
                else:occupied.add(gpu)
            counts=dict(Counter(t['status'] for t in states(root).values()))
            atomic_json(root/'status.json',dict(counts=counts,active=list(active),updated=time.time(),pid=os.getpid()))
            if not active and not counts.get('pending'):break
            time.sleep(poll_seconds)


def worker(root,name):
    path=root/'tasks'/f'{name}.json';t=read(path)
    # Controller writes PID before this worker publishes its final state.
    time.sleep(.2);t=read(path)
    try:
        check_sources(root)
        log=root/'logs'/f'{name}-a{len(t["attempts"])}.log'
        execute(root,t,t.get('gpu'),log)
        t.update(status='complete',finished=time.time())
    except BaseException as error:
        t.update(status='failed',finished=time.time(),error=repr(error),traceback=traceback.format_exc())
    finally:atomic_json(path,t)


def retry_failed(root):
    with lock(root/'orchestrator.lock',False):
        check_sources(root)
        for name,t in states(root).items():
            if t['status']=='running':
                pid=t.get('pid')
                try:os.kill(pid,0)
                except ProcessLookupError:t['status']='failed'
                else:raise RuntimeError('worker still alive; do not duplicate: '+name)
            if t['status']=='failed' and len(t['attempts'])<2:t['status']='pending'
            elif t['status']=='blocked':t['status']='pending'
            atomic_json(root/'tasks'/f'{name}.json',t)
