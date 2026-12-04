#!/usr/bin/env python3
"""Durable, bounded-concurrency full baseline suite; no algorithm tuning.

prepare -> launch --detach -> status. Workers do not depend on an agent turn.
Failed attempts are retained; restart reclaims only demonstrably dead workers.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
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
import zipfile

from gmmapro.evaluation.outdoor_full import ROOT, METHOD_ENCODERS, digest, load_dataset, write_json

CONFIG=ROOT/'configs/benchmark/outdoor_baselines_full_v4.json'
OLD=Path('/runs/outdoor-fullscene-baselines-20260914')
PILOT=Path('/runs/outdoor-static-matched-export-v3-20260922')
DEFAULT=Path('/runs/outdoor-baselines-full-v4-20260922')
SELF=Path(__file__).resolve()

def read(path):return json.loads(Path(path).read_text())
def sha_object(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
def git(repo,*args):return subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
def alive(pid):
    try:os.kill(int(pid),0);return True
    except ProcessLookupError:return False
    except PermissionError:return True

@contextmanager
def lock(path,blocking=True):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)

def environment(gpu=None):
    e=os.environ.copy()
    e.update(PYTHONPATH=os.pathsep.join(map(str,[ROOT/'src','/data/external/kitti360Scripts'])),
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='6',CUDA_DEVICE_ORDER='PCI_BUS_ID',
             CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
             TORCH_HOME='/checkpoints/torch-hub',PYTHONUNBUFFERED='1')
    # OVI and RADIO use the established cache; ConceptFusion selects its own
    # existing checkpoint cache in its adapter before importing HF libraries.
    e.pop('HF_HOME',None)
    return e

def source_lock():
    # Freeze local code, including uncommitted adapters; do not freeze reports/logs.
    paths=list((ROOT/'src/gmmapro').rglob('*.py'))
    paths += [ROOT/'scripts'/n for n in [SELF.name,'evaluate-outdoor-full-baseline.py',
        'report-outdoor-baselines-full.py','export-ovi-full-baseline.py','run-outdoor-rayfronts-static-baseline.py',
        'run-ovi-outdoor-fullscene.py','prepare-kitti360-ovi-cache.py','prepare-semantickitti-ovi-cache.py',
        'generate-cropformer-masks.py','export-outdoor-static-metrics.py',
        'run-kitti360-rayfronts-baseline.py','run-semantickitti-rayfronts-baseline.py']]
    paths += [CONFIG,ROOT/'configs/benchmark/outdoor_static_matched_export_v3.json',ROOT/'configs/benchmark/outdoor_static_matched_export_v3_1.json',ROOT/'configs/benchmark/outdoor_static_unified_v2.lock.json']
    upstream={}
    for repo in [ROOT/'third_party/OVI-MAP',Path('/data/external/RayFronts'),Path('/data/external/Entity')]:
        upstream[str(repo)]=dict(commit=git(repo,'rev-parse','HEAD'),diff_sha256=hashlib.sha256(git(repo,'diff','HEAD','--').encode()).hexdigest())
    return dict(files={str(p):digest(p) for p in sorted(set(paths))},upstream=upstream)

def check_lock(root):
    frozen=read(root/'source_lock.json')
    for p,sha in frozen['files'].items():
        if digest(p)!=sha:raise RuntimeError('frozen source changed: '+p)
    for p,state in frozen['upstream'].items():
        if git(p,'rev-parse','HEAD')!=state['commit'] or hashlib.sha256(git(p,'diff','HEAD','--').encode()).hexdigest()!=state['diff_sha256']:
            raise RuntimeError('frozen upstream changed: '+p)

def prepare(root):
    from gmmapro.evaluation.kitti360 import discover_windows
    cfg=read(CONFIG);root.mkdir(parents=True,exist_ok=True)
    if (root/'plan.json').exists():check_lock(root);return
    scenes=[];failures=[]
    ranges=read(ROOT/cfg['kitti360_ranges_from'])['protocol']['selected_frame_ranges']
    for dataset,seqs in [('kitti360',cfg['kitti360_sequences']),('semantickitti',cfg['semantickitti_sequences'])]:
        for seq in seqs:
            key=f'{dataset}-{seq:04d}';path=root/'scenes'/f'{key}.json'
            if path.exists():scenes.append(read(path));continue
            try:
                base=Path('/data/datasets/kitti360' if dataset=='kitti360' else '/data/datasets/semantic_kitti')
                bounds=ranges[str(seq)] if dataset=='kitti360' else dict(start=0,end=len(list((base/f'dataset/sequences/{seq:02d}/velodyne').glob('*.bin'))),step=1)
                scene=dict(dataset=dataset,sequence=seq,root=str(base),**bounds,key=key)
                data=load_dataset(scene);frames=list(map(int,data.selected_indices()))
                if not frames:raise ValueError('no selected input frames')
                if dataset=='semantickitti' and frames!=list(range(bounds['end'])):raise ValueError('missing SK sensor frames')
                scene['selected_frames']=frames;scene['excluded_queries']=[];queries=[];inputs=[]
                if dataset=='kitti360':
                    member=f'data_3d_bboxes/train/2013_05_28_drive_{seq:04d}_sync.xml';xml=base/member
                    if not xml.exists():
                        with zipfile.ZipFile(base/'zips/data_3d_bboxes.zip') as z:
                            xml.parent.mkdir(parents=True,exist_ok=True)
                            # Fixed member, no untrusted archive extraction paths.
                            with xml.open('xb') as out,z.open(member) as inp:
                                import shutil;shutil.copyfileobj(inp,out)
                    scene['bbox_xml']=str(xml)
                    windows=[w for w in discover_windows(base,seq) if w.kind=='static']
                    inputs += [xml]+list(data.calibration_dir.glob('*.txt'))+list(data.pose_dir.glob('*.txt'))
                else:inputs += [data.sequence_dir/'calib.txt',data.sequence_dir/'poses.txt']
                for frame in frames:
                    rgb=data._image_path(frame) if dataset=='kitti360' else data.image_path(frame)
                    scan=data._velodyne_path(frame) if dataset=='kitti360' else data.velodyne_path(frame)
                    for p in [rgb,scan]:
                        if not p.is_file():raise FileNotFoundError(p)
                    inputs += [rgb,scan]
                    if dataset=='kitti360':has_gt=any(w.start_frame<=frame<=w.end_frame for w in windows)
                    else:
                        label=data.label_path(frame);has_gt=label.is_file()
                        if has_gt:inputs.append(label)
                    if has_gt:queries.append(frame)
                    else:scene['excluded_queries'].append(dict(frame=frame,reason='no public native GT at registered input frame'))
                if not queries:raise ValueError('no GT query frames')
                def entry(p):return dict(path=str(p),bytes=p.stat().st_size,sha256=digest(p))
                print('hash inputs',key,len(inputs),'files',flush=True)
                with ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(entry,sorted(set(inputs))))
                inv=root/'input_inventory'/f'{key}.json';write_json(inv,records)
                scene.update(query_frames=queries,input_inventory=str(inv),input_hash=sha_object(records),
                    split=('official-validation' if seq==8 else 'official-training') if dataset=='semantickitti' else 'public-trainval; not official sequence-level split')
                write_json(path,scene);scenes.append(scene)
                write_json(root/'prepare_progress.json',dict(scenes=len(scenes),failures=failures))
            except Exception as e:
                failures.append(dict(key=key,error=repr(e),traceback=traceback.format_exc()));write_json(root/'prepare_progress.json',dict(scenes=len(scenes),failures=failures))
    if failures:raise RuntimeError('preflight failed: see prepare_progress.json; no sequence silently excluded')
    # First complete seed 0 coverage, then independent repetitions. Two existing
    # full maps are re-queried first as end-to-end validation/reuse opportunities.
    scenes.sort(key=lambda s:(s['sequence']!=(0 if s['dataset']=='kitti360' else 8),s['dataset'],s['sequence']))
    tasks=[]
    for s in scenes:tasks.append(dict(id='query-'+s['key'],kind='query',scene=s['key'],job=str(root/'scenes'/f"{s['key']}.json")))
    for seed in cfg['seeds']:
        for s in scenes:
            for method in cfg['methods']:
                job=dict(s,method=method,seed=seed);name=f"{s['key']}-{method}-s{seed}";p=root/'jobs'/f'{name}.json';write_json(p,job)
                tasks.append(dict(id=name,kind='mapping',scene=s['key'],job=str(p),method=method,seed=seed))
                tasks.append(dict(id='eval-'+name,kind='evaluation',scene=s['key'],job=str(p),depends=name))
    for task in tasks:write_json(root/'tasks'/f"{task['id']}.json",dict(task,status='pending',attempts=0))
    write_json(root/'source_lock.json',source_lock());write_json(root/'resolved_config.json',cfg)
    write_json(root/'plan.json',dict(config_sha256=digest(CONFIG),scenes=scenes,tasks=[t['id'] for t in tasks],
        prepared_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),integration_commit=git(ROOT,'rev-parse','HEAD'),
        integration_dirty=git(ROOT,'status','--short'),counts=dict(scenes=len(scenes),mapping=300,queries=sum(len(s['query_frames']) for s in scenes)),failures=[]))

def run(command,log,gpu=None):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as f:
        f.write(json.dumps(list(map(str,command)))+'\n');f.flush()
        subprocess.run(list(map(str,command)),cwd=ROOT,env=environment(gpu),stdout=f,stderr=subprocess.STDOUT,check=True)

def gpu_ready(gpu,minimum):
    raw=subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    name,free,util=map(str.strip,raw.strip().split(','))
    return 'Blackwell' not in name and int(free)>=minimum and int(util)<=20

def claim(root,kind,gpu):
    with lock(root/'queue.lock'):
        plan=read(root/'plan.json');states={n:read(root/'tasks'/f'{n}.json') for n in plan['tasks']}
        candidates=[]
        for name in plan['tasks']:
            t=states[name]
            if t['status']!='pending':continue
            if kind=='gpu' and t['kind']=='mapping':candidates.append(t)
            if kind=='cpu' and t['kind']=='query':candidates.append(t)
            if kind=='cpu' and t['kind']=='evaluation' and states[t['depends']]['status']=='complete' and states['query-'+t['scene']]['status']=='complete':candidates.append(t)
        # CPU evaluations of already completed maps precede later scene queries.
        if kind=='cpu':candidates.sort(key=lambda t:t['kind']!='evaluation')
        for t in candidates:
            if kind=='gpu' and not gpu_ready(gpu,35000 if t['method']=='ConceptFusion' else 28000):continue
            t.update(status='running',pid=os.getpid(),gpu=gpu,started=time.time(),attempts=t['attempts']+1)
            write_json(root/'tasks'/f"{t['id']}.json",t);return t
    return None

def reuse_ray(job):
    if job['seed'] or job['sequence']!=(0 if job['dataset']=='kitti360' else 8):return None
    prefix={'RayFronts':'ray','NACLIP-3D':'naclip','Trident-3D':'trident','ConceptFusion':'conceptfusion'}[job['method']]
    name=prefix+'-'+job['dataset']+('-r2' if prefix=='naclip' and job['dataset']=='semantickitti' else '')
    prior=PILOT/name;manifest=prior/'manifest.json'
    if not manifest.exists():return None
    value=read(manifest)
    if value.get('status')!='complete' or value['selected_frames']!=job['selected_frames']:return None
    model=prior/'map.pt'
    if not model.exists():
        rec=value.get('reused_map',{});model=Path(rec.get('path','/nonexistent'))
        if model.exists() and digest(model)!=rec['sha256']:raise ValueError('changed reusable map')
    return (model,manifest) if model.is_file() else None

def mapping(root,task,gpu):
    check_lock(root);job=read(task['job']);attempt=root/'mapping'/task['id']/f"attempt-{task['attempts']}";attempt.mkdir(parents=True,exist_ok=False)
    log=attempt/'worker.log';py=sys.executable
    # Reuse this suite's validated full-map exports too, not only the older
    # feature maps. Validation scored one query, but exported the entire map.
    if job['dataset']=='kitti360' and job['sequence']==0 and job['seed']==0 and job['method'] in ['OVI','RayFronts']:
        candidate=root/'validation'/('ovi-confidence' if job['method']=='OVI' else 'ray-confidence-r2')
        mp=candidate/'manifest.json'
        if mp.is_file():
            prior=read(mp);jrec=prior.get('job',prior.get('full_job',{}));srec=prior.get('surface',{})
            if prior.get('status')=='complete' and jrec.get('sha256')==digest(task['job']) and Path(srec.get('path','/nonexistent')).is_file() and digest(srec['path'])==srec['sha256']:
                result=dict(surface=srec['path'],manifest=str(mp),source_runtime=str(OLD/'ovi-kitti360-runtime' if job['method']=='OVI' else candidate))
                write_json(attempt/'validated_reuse.json',result);return result
    if job['method']!='OVI':
        output=attempt/'native';cmd=[py,ROOT/'scripts/run-outdoor-rayfronts-static-baseline.py','--dataset',job['dataset'],'--encoder',METHOD_ENCODERS[job['method']],'--gpu',gpu,'--output',output,'--full-job',task['job']]
        reuse=reuse_ray(job)
        if reuse:cmd+=['--reuse-map',reuse[0],'--reuse-manifest',reuse[1]]
        run(cmd,log,gpu);manifest=read(output/'manifest.json')
        if manifest['status']!='complete':raise RuntimeError('mapping incomplete')
        return dict(surface=str(output/'surface.npz'),manifest=str(output/'manifest.json'),source_runtime=str(output))
    # Per-scene sensor/mask cache shared across seeds, protected from writers.
    scene=f"seq{job['sequence']:04d}" if job['dataset']=='kitti360' else f"seq{job['sequence']:02d}"
    oldscope=job['sequence']==(0 if job['dataset']=='kitti360' else 8)
    cache=OLD/('ovi-'+job['dataset']+'-cache') if oldscope else root/'ovi-input'/job['key']
    masks=OLD/('ovi-'+job['dataset']+'-cropformer') if oldscope else root/'ovi-masks'/job['key']
    with lock(root/'cache-locks'/f"{job['key']}.lock"):
        marker=cache/scene/'ovi_adapter_manifest.json'
        if not marker.exists():
            script='prepare-kitti360-ovi-cache.py' if job['dataset']=='kitti360' else 'prepare-semantickitti-ovi-cache.py'
            cmd=[py,ROOT/'scripts'/script,'--output',cache,'--scene',scene,'--sequence',job['sequence'],'--start',job['start'],'--end',job['end']]
            cmd+=['--step',job['step']] if job['dataset']=='kitti360' else ['--full-job',task['job']]
            run(cmd,log,None)
        meta=read(marker)
        if meta['source_frame_ids']!=job['selected_frames'] or meta['semantic_or_instance_ground_truth_exported']:raise ValueError('OVI cache input mismatch')
        # Every reused image/depth/pose verified against producer checksums.
        for r in meta['records']:
            for key,folder,ext in [('color','color','jpg'),('depth','depth','png'),('pose','pose','txt')]:
                if digest(cache/scene/folder/f"{r['ovi_index']}.{ext}")!=r[key+'_sha256']:raise ValueError('mutated OVI input cache')
        if not (masks/'cropformer_manifest.json').exists():
            run([py,ROOT/'scripts/generate-cropformer-masks.py','--input',cache/scene/'color/*.jpg','--output',masks,'--resume'],log,gpu)
    native=attempt/'native'
    if oldscope and job['seed']==0:
        native=OLD/('ovi-'+job['dataset']+'-runtime');prior=read(native/'fullscene_manifest.json')
        if prior['status']!='mapped' or prior['selected_frames']!=job['selected_frames'] or prior['seed']!=0:raise ValueError('OVI native reuse mismatch')
        if digest(marker)!=prior['source']['sha256'] or digest(masks/'cropformer_manifest.json')!=prior['masks']['sha256']:raise ValueError('OVI reused frontend lineage changed')
    else:
        run([py,ROOT/'scripts/run-ovi-outdoor-fullscene.py','--cache-root',cache,'--cropformer-cache',masks,'--scene',scene,'--output',native,'--gpu',gpu,'--full-job',task['job']],log,gpu)
    output=attempt/'export'
    run([py,ROOT/'scripts/export-ovi-full-baseline.py','--job',task['job'],'--run',native,'--output',output,'--gpu',gpu],log,gpu)
    return dict(surface=str(output/'surface.npz'),manifest=str(output/'manifest.json'),source_runtime=str(native))

def execute(root,t,gpu):
    check_lock(root)
    if t['kind']=='mapping':return mapping(root,t,gpu)
    command=[sys.executable,ROOT/'scripts/evaluate-outdoor-full-baseline.py','--job',t['job'],'--queries',root/'queries'/t['scene']]
    if t['kind']=='query':command+=['--queries-only'];output=root/'queries'/t['scene']
    else:
        parent=read(root/'tasks'/f"{t['depends']}.json")
        output=root/'evaluation'/t['depends'];command+=['--surface',parent['result']['surface'],'--output',output]
    run(command,root/'logs'/f"{t['id']}-attempt-{t['attempts']}.log",None)
    if read(output/'manifest.json')['status']!='complete':raise RuntimeError('incomplete scoring output')
    return dict(output=str(output),manifest=str(output/'manifest.json'))

def worker(root,kind,gpu):
    while True:
        if (root/'STOP').exists():return
        task=claim(root,kind,gpu)
        if task is None:
            states=[read(p) for p in (root/'tasks').glob('*.json')]
            if not any(t['status'] in ['pending','running'] for t in states):return
            if kind=='gpu' and not any(t['kind']=='mapping' and t['status'] in ['pending','running'] for t in states):return
            time.sleep(30);continue
        try:
            task['result']=execute(root,task,gpu);task['status']='complete'
        except Exception as e:task.update(status='failed',error=repr(e),traceback=traceback.format_exc())
        task['finished']=time.time();write_json(root/'tasks'/f"{task['id']}.json",task)

def status(root):
    tasks=[read(p) for p in (root/'tasks').glob('*.json')]
    return dict(counts=dict(Counter(t['status'] for t in tasks)),
        running=[{k:t.get(k) for k in ['id','gpu','started','pid']} for t in tasks if t['status']=='running'],
        failures=[{k:t.get(k) for k in ['id','error']} for t in tasks if t['status'] in ['failed','blocked']])

def supervise(root,gpus):
    with lock(root/'supervisor.lock',False):
        check_lock(root)
        if len(gpus)>3 or len(set(gpus))!=len(gpus):raise ValueError('at most three distinct GPUs')
        # Recover crashed ownership, never interrupt or duplicate a live worker.
        with lock(root/'queue.lock'):
            for p in (root/'tasks').glob('*.json'):
                t=read(p)
                if t['status']=='running' and not alive(t['pid']):
                    t.update(status='failed',error='worker exited before recording completion; retry explicitly');write_json(p,t)
        children=[]
        for kind,device in [('gpu',g) for g in gpus]+[('cpu',None)]*2:
            cmd=[sys.executable,SELF,'worker','--root',root,'--kind',kind]
            if device is not None:cmd+=['--gpu',device]
            log=(root/f'worker-{kind}-{device if device is not None else len(children)}.log').open('a')
            children.append(subprocess.Popen(list(map(str,cmd)),env=environment(),stdout=log,stderr=subprocess.STDOUT));log.close()
        while any(c.poll() is None for c in children):
            state=status(root);write_json(root/'status.json',dict(state,heartbeat=time.time(),pid=os.getpid()))
            with lock(root/'queue.lock'):
                for p in (root/'tasks').glob('*.json'):
                    t=read(p)
                    if t['status']=='running' and not alive(t['pid']):
                        t.update(status='failed',error='worker died; logs retained; explicit retry required');write_json(p,t)
                    if t['kind']=='evaluation' and t['status']=='pending':
                        deps=[read(root/'tasks'/f"{t['depends']}.json"),read(root/'tasks'/f"query-{t['scene']}.json")]
                        if any(d['status'] in ['failed','blocked'] for d in deps):
                            t.update(status='blocked',error='dependency failed; source failure retained');write_json(p,t)
            try:run([sys.executable,ROOT/'scripts/report-outdoor-baselines-full.py','--root',root],root/'report.log')
            except subprocess.CalledProcessError as e:write_json(root/'report_error.json',dict(error=repr(e),time=time.time()))
            time.sleep(30)
        write_json(root/'status.json',dict(status(root),finished=time.time(),worker_exit_codes=[c.returncode for c in children]))
        run([sys.executable,ROOT/'scripts/report-outdoor-baselines-full.py','--root',root],root/'report.log')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','launch','worker','status','retry-failed','freeze-pending'])
    p.add_argument('--root',type=Path,default=DEFAULT);p.add_argument('--gpus',default='1,2,7');p.add_argument('--detach',action='store_true');p.add_argument('--kind',choices=['cpu','gpu']);p.add_argument('--gpu',type=int)
    a=p.parse_args()
    if a.action=='prepare':prepare(a.root)
    elif a.action=='freeze-pending':
        with lock(a.root/'queue.lock'):
            states=[read(f) for f in (a.root/'tasks').glob('*.json')]
            if not states or any(t['status']!='pending' or t['attempts'] for t in states):raise ValueError('cannot change frozen source after any suite attempt')
            write_json(a.root/'source_lock.json',source_lock())
    elif a.action=='status':print(json.dumps(status(a.root),indent=2))
    elif a.action=='worker':worker(a.root,a.kind,a.gpu)
    elif a.action=='retry-failed':
        check_lock(a.root)
        with lock(a.root/'queue.lock'):
            for path in (a.root/'tasks').glob('*.json'):
                t=read(path)
                if t['status'] in ['failed','blocked']:
                    write_json(a.root/'failure_history'/f"{t['id']}-{t['attempts']}.json",t)
                    t.update(status='pending');write_json(path,t)
    elif a.detach:
        a.root.mkdir(parents=True,exist_ok=True)
        with (a.root/'supervisor.log').open('a') as log:
            child=subprocess.Popen([sys.executable,str(SELF),'launch','--root',str(a.root),'--gpus',a.gpus],cwd=ROOT,env=environment(),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write_json(a.root/'supervisor_pid.json',dict(pid=child.pid));print(child.pid)
    else:supervise(a.root,[int(g) for g in a.gpus.split(',')])

if __name__=='__main__':main()
