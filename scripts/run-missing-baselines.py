#!/usr/bin/env python3
"""Durable missing-baseline queue: prepare, launch, status, retry-failed.

GPU mapping and CPU scoring are independently bounded. Only new /runs outputs
are written. Source fingerprints, frame lists and evaluation contracts freeze
before mapping. A STOP file stops new launches but never kills a worker.
"""
import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from gmmapro.evaluation.outdoor_full import digest,write_json
from gmmapro.outdoor.findanything_gt_input import record

SELF=Path(__file__).resolve()
DEFAULT=Path('/runs/missing-baselines-unified-20260930')
PY311='/opt/conda/envs/ovo/bin/python'
PY38='/opt/conda/envs/gmmappro/bin/python'
RF=Path('/data/external/RayFronts')
FAMILY=('NACLIP-3D','Trident-3D','ConceptFusion')
OLDOUT=Path('/runs/outdoor-baselines-full-v4-20260922')
FILES=['scripts/run-missing-baselines.py','scripts/run-indoor-semantic-baseline.py',
       'scripts/evaluate-indoor-semantic-baseline.py','scripts/run-outdoor-ovo-static-baseline.py',
       'scripts/evaluate-outdoor-full-baseline.py','scripts/evaluate-ovi-scene.py',
       'scripts/evaluate-rayfronts-surface.py','src/gmmapro/evaluation/outdoor_full.py',
       'src/gmmapro/evaluation/outdoor_static.py','src/gmmapro/evaluation/matched_export.py']


def read(path):return json.loads(Path(path).read_text())
def sha_object(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def prepare(root):
    import yaml
    import numpy as np
    sys.path.insert(0,str(ROOT/'third_party/OVI-MAP'))
    from scripts.utils.mesh_postprocess_utils import init_label_colormap
    if (root/'plan.json').exists():raise FileExistsError('plan exists; use status/launch, not overwrite')
    root.mkdir(parents=True,exist_ok=True)
    original=read(ROOT/'reports/latest/indoor_ovi_protocol_v25/scene_wise.json')
    ovi_scenes=[]
    for dataset,methods in original.items():
        for row in methods['indoor_online_v25']:
            if row['seed']!=0:continue
            cfgpath=Path(row['source']).parent/'config.resolved.yaml'
            config=yaml.safe_load(cfgpath.read_text())
            task='Replica' if dataset=='replica' else 'NYU40'
            _,names,_,ids=init_label_colormap(task)
            d='replica' if dataset=='replica' else 'scannet'
            ovi_scenes.append(dict(dataset=d,scene=row['scene'],task=task,
                                   protocol='ovi8' if d=='replica' else 'ovi18_nyu40',
                                   data_root='/data/Replica' if d=='replica' else '/data/ScanNet/processed',
                                   step=config['arguments']['step'] if 'arguments' in config else config['args']['step'],
                                   selected_frames=config['derived']['frame_ids'],reference=record(cfgpath),
                                   gt_instance=row['inputs']['gt_instance'],gt_semantic=row['inputs']['gt_semantic'],
                                   vocabularies={'all':{'names':list(names[1:]),'ids':list(map(int,ids[1:]))}}))
    # Official RF-12 uses frame_skip=10 (step=11), not OVI's ~200 selection.
    exp=load('exports',ROOT/'scripts/export-scannet-ovi-to-rayfronts.py')
    rf=load('rf',ROOT/'scripts/run-rayfronts-scannet-benchmark.py')
    extra=[]
    for source in ovi_scenes:
        if source['scene'] not in rf.SCENES:continue
        scene=source['scene'];directory=Path(source['data_root'])/scene
        frames=sorted(int(p.stem) for p in (directory/'color').glob('*.jpg'))
        item=dict(source,protocol='rayfronts12',step=11,selected_frames=[f for f in frames if f%11==0])
        item['vocabularies']=dict(source['vocabularies']);item['rf_gt']={}
        for condition,ignored in [('without_structure',exp.DEFAULT_IGNORED),('with_structure',exp.WITH_STRUCTURE_IGNORED)]:
            names,ids,_=exp.rayfronts_nyu_mapping(Path('/data/ScanNet/scannetv2-labels.combined.tsv'),ignored)
            item['vocabularies'][condition]={'names':[names[i] for i in ids if i], 'ids':[i for i in ids if i]}
            if condition=='without_structure':
                p=Path('/runs/scannet-dual-protocol-v1/rayfronts-official/rayfronts_naradio')/scene/'seed-0/ScanNetDataset'/scene/'semseg_gt.pt'
                choices=[p] if p.is_file() else []
            else:
                choices=sorted(Path('/runs/scannet-rayfronts12-with-structure-v1').glob('official-shard-*/rayfronts_naradio_with_structure/'+scene+'/seed-0/ScanNetDataset/'+scene+'/semseg_gt.pt'))
            if len(choices)!=1:raise ValueError('RF GT cache missing/ambiguous '+scene+' '+condition)
            item['rf_gt'][condition]=record(choices[0])
        extra.append(item)
    tasks=[];jobs=[]
    for seed in (0,1,2):
        for scene in ovi_scenes+extra:
            # RGB/depth/pose hashes shared once across methods/seeds.
            key=scene['protocol']+'-'+scene['scene']
            inv=root/'input_inventory'/(key+'.json')
            if not inv.exists():
                directory=Path(scene['data_root'])/scene['scene'];paths=[]
                for fid in scene['selected_frames']:
                    if scene['dataset']=='replica':
                        paths += [directory/'results'/('frame%06d.jpg'%fid),directory/'results'/('depth%06d.png'%fid)]
                    else:paths += [directory/'color'/(str(fid)+'.jpg'),directory/'depth'/(str(fid)+'.png'),directory/'pose'/(str(fid)+'.txt')]
                paths += [directory/'traj.txt',Path(scene['data_root'])/'cam_params.json'] if scene['dataset']=='replica' else [directory/'intrinsic/intrinsic_depth.txt']
                write_json(inv,dict(files=[record(p) for p in paths],selected_frames=scene['selected_frames']))
            for method in FAMILY:
                jid=key+'-'+method+'-s'+str(seed)
                job=dict(scene,method=method,seed=seed,key=key,input_hash=digest(inv),input_inventory=str(inv))
                path=root/'jobs'/(jid+'.json');write_json(path,job);jobs.append(str(path))
                tasks.extend([dict(id='map-'+jid,kind='map',job=str(path),family='indoor',dependencies=[]),
                              dict(id='eval-'+jid,kind='eval',job=str(path),family='indoor',dependencies=['map-'+jid])])
        for scene in read(OLDOUT/'plan.json')['scenes']:
            key=scene['key'];prior=OLDOUT/'jobs'/(key+'-OVI-s'+str(seed)+'.json')
            job=dict(read(prior),method='OVO-SLAM');jid=key+'-OVO-SLAM-s'+str(seed)
            path=root/'jobs'/(jid+'.json');write_json(path,job);jobs.append(str(path))
            reuse=None
            if seed==0 and key in ('kitti360-0000','semantickitti-0008'):
                candidate=Path('/runs/outdoor-static-matched-export-v3-20260922')/('ovo-'+scene['dataset']+'-sparse-fp32')
                if read(candidate/'manifest.json')['status']=='complete':reuse=str(candidate)
            tasks.extend([dict(id='map-'+jid,kind='map',family='outdoor',job=str(path),dependencies=[],reuse_run=reuse),
                          dict(id='eval-'+jid,kind='eval',family='outdoor',job=str(path),dependencies=['map-'+jid])])
    lock={str(ROOT/p):digest(ROOT/p) for p in FILES}
    lock.update({p:digest(p) for p in jobs})
    write_json(root/'source_lock.json',dict(files=lock,upstream={str(p):subprocess.check_output(['git','rev-parse','HEAD'],cwd=p,text=True).strip() for p in [RF,Path('/data/external/OVO'),ROOT/'third_party/OVI-MAP']}))
    plan=dict(schema_version=1,tasks=tasks,counts=dict(Counter((x['family']+'-'+x['kind']) for x in tasks)),
              seeds=[0,1,2],maximum_gpu_devices=3,maximum_cpu_scorers=3,created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
              scope='missing indoor family OVI8/18 + RF12 both class sets; OVO20 full v4; original results never overwritten',
              cpu_scorer_environment='OMP_NUM_THREADS=2; OPENBLAS_NUM_THREADS=1; explicit no CUDA')
    write_json(root/'plan.json',plan)
    for t in tasks:write_json(root/'tasks'/(t['id']+'.json'),dict(status='pending',attempts=[]))
    print(json.dumps(plan['counts']))


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def gpu_states():
    output=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    result={}
    for line in output.splitlines():
        i,u,m,v=[x.strip() for x in line.split(',')];result[int(i)]=dict(index=int(i),uuid=u,free_mib=int(m),utilization=int(v))
    return result


def needs_gpu(task):
    # Released RF kNN scorer calls Tensor.cuda() even when its input is CPU.
    # Reserve a full queue slot rather than changing that frozen scorer.
    return task['kind']=='map' or (task['family']=='indoor' and read(task['job'])['protocol']=='rayfronts12')


def command(root,task,output,gpu):
    job=read(task['job'])
    if task['kind']=='map':
        if task['family']=='indoor':
            cmd=[PY311,str(ROOT/'scripts/run-indoor-semantic-baseline.py'),'--job',task['job'],'--output',str(output),'--gpu',str(gpu)]
            if job['protocol']=='rayfronts12':
                # Some OVI-18 selections are exactly step11. Reuse only when
                # every selected input hash, method and seed is identical.
                prior_id='map-ovi18_nyu40-'+job['scene']+'-'+job['method']+'-s'+str(job['seed'])
                receipt=root/'tasks'/(prior_id+'.json')
                prior_job=root/'jobs'/('ovi18_nyu40-'+job['scene']+'-'+job['method']+'-s'+str(job['seed'])+'.json')
                if receipt.exists() and prior_job.exists():
                    state=read(receipt);other=read(prior_job)
                    if state['status']=='complete' and other['input_hash']==job['input_hash'] and other['selected_frames']==job['selected_frames']:
                        cmd+=['--reuse-map',str(Path(state['output'])/'map.pt')]
            return cmd
        cmd=[PY311,str(ROOT/'scripts/run-outdoor-ovo-static-baseline.py'),'--full-job',task['job'],'--dataset',job['dataset'],'--output',str(output),'--gpu',str(gpu),'--sparse-depth-adapter']
        if task.get('reuse_run'):cmd+=['--reuse-run',task['reuse_run']]
        return cmd
    previous=read(root/'tasks'/(task['dependencies'][0]+'.json'))['output']
    if task['family']=='outdoor':
        return [PY38,str(ROOT/'scripts/evaluate-outdoor-full-baseline.py'),'--job',task['job'],'--queries',str(OLDOUT/'queries'/job['key']),'--surface',str(Path(previous)/'surface.npz'),'--output',str(output)]
    if job['protocol']=='rayfronts12':
        return [PY311,str(SELF),'rf-score','--root',str(root),'--job',task['job'],'--mapping',previous,'--output',str(output)]
    return [PY38,str(ROOT/'scripts/evaluate-indoor-semantic-baseline.py'),'--job',task['job'],'--mapping',previous,'--output',str(output)]


def rf_score(job_path,mapping,output):
    import numpy as np
    job=read(job_path);output.mkdir(parents=True,exist_ok=False);reports={}
    for condition,gt in job['rf_gt'].items():
        if digest(gt['path'])!=gt['sha256']:raise ValueError('GT cache changed')
        source=mapping/('surface_'+condition+'.npz')
        ids=[0]+job['vocabularies'][condition]['ids'];lut=np.zeros(41,np.int64);lut[ids]=np.arange(len(ids))
        with np.load(source) as z:xyz=z['xyz'];labels=lut[z['labels']]
        converted=output/('prediction_'+condition+'.npz');np.savez_compressed(converted,xyz=xyz,labels=labels)
        sub=output/condition
        subprocess.run([PY311,str(ROOT/'scripts/evaluate-rayfronts-surface.py'),'--ground-truth',gt['path'],'--prediction',str(converted),'--output',str(sub),'--xyz-key','xyz','--label-key','labels','--voxel-m','0.05','--knn-k','5','--class-count',str(len(ids))],cwd=ROOT,check=True)
        reports[condition]=record(sub/'summary.json')
    write_json(output/'manifest.json',dict(status='complete',job=record(job_path),summaries=reports))


def verify_sources(root):
    lock=read(root/'source_lock.json')
    for path,sha in lock['files'].items():
        if digest(path)!=sha:raise ValueError('frozen source changed: '+path)
    for path,commit in lock['upstream'].items():
        current=subprocess.check_output(['git','rev-parse','HEAD'],cwd=path,text=True).strip()
        if current!=commit:raise ValueError('frozen upstream changed: '+path)


def run_queue(root,gpus,cpu_workers):
    root.mkdir(parents=True,exist_ok=True)
    with (root/'scheduler.lock').open('a') as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify_sources(root);plan=read(root/'plan.json');live={}
        # Never adopt/kill unknown processes. A running receipt requires manual audit.
        for t in plan['tasks']:
            state=read(root/'tasks'/(t['id']+'.json'))
            if state['status']=='running':raise RuntimeError('existing running receipt needs audit: '+t['id'])
        while True:
            for key,(proc,task,state,log) in list(live.items()):
                rc=proc.poll()
                if rc is None:continue
                log.close();output=Path(state['output']);manifest=output/'manifest.json'
                ok=rc==0 and manifest.is_file() and read(manifest)['status']=='complete'
                state['status']='complete' if ok else 'failed';state['returncode']=rc;state['finished_utc']=time.time()
                state['attempts'][-1].update(status=state['status'],returncode=rc)
                if ok:state['manifest']=record(manifest)
                write_json(root/'tasks'/(key+'.json'),state);del live[key]
            states={t['id']:read(root/'tasks'/(t['id']+'.json')) for t in plan['tasks']}
            counts=Counter(x['status'] for x in states.values())
            write_json(root/'status.json',dict(counts=dict(counts),running=[dict(id=k,pid=p.pid,output=s['output'],gpu=s.get('gpu')) for k,(p,t,s,l) in live.items()],updated_utc=time.time()))
            if not counts.get('pending') and not live:break
            if (root/'STOP').exists():
                if not live:break
                time.sleep(15);continue
            used={s.get('gpu') for p,t,s,l in live.values() if needs_gpu(t)}
            cpu=sum(not needs_gpu(t) for p,t,s,l in live.values())
            gpu_info=gpu_states()
            for task in plan['tasks']:
                state=states[task['id']]
                if state['status']!='pending':continue
                deps=[states[d]['status'] for d in task['dependencies']]
                if any(d in ('failed','blocked') for d in deps):
                    state['status']='blocked';state['reason']='dependency failed; retained';write_json(root/'tasks'/(task['id']+'.json'),state);continue
                if any(d!='complete' for d in deps):continue
                gpu=None
                if needs_gpu(task):
                    minimum=26000 if task['kind']=='map' else 4000
                    available=[i for i in gpus if i not in used and gpu_info[i]['free_mib']>=minimum and gpu_info[i]['utilization']<=20]
                    if not available:continue
                    gpu=available[0];used.add(gpu)
                elif cpu>=cpu_workers:continue
                else:cpu+=1
                output=root/'attempts'/task['id']/('a'+str(len(state['attempts'])+1))
                output.parent.mkdir(parents=True,exist_ok=True)
                cmd=command(root,task,output,gpu)
                logpath=output.with_suffix('.log');log=logpath.open('ab')
                env=os.environ.copy();env.update(PYTHONPATH=':'.join([str(ROOT/'src'),str(RF),str(RF/'scripts'),'/runs/rayfronts-py311-deps']),
                    OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME='/checkpoints/huggingface',TORCH_HOME='/checkpoints/torch-hub',DISABLE_WANDB='true')
                if cmd[0]==PY38:env['PYTHONPATH']=str(ROOT/'src')
                if gpu is None:env['CUDA_VISIBLE_DEVICES']=''
                else:env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(gpu))
                proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                attempt=dict(pid=proc.pid,command=cmd,output=str(output),log=str(logpath),started_utc=time.time(),gpu=gpu,gpu_preflight=gpu_info.get(gpu))
                state.update(status='running',output=str(output),gpu=gpu);state['attempts'].append(attempt)
                write_json(root/'tasks'/(task['id']+'.json'),state);live[task['id']]=(proc,task,state,log)
            time.sleep(15)
        print(json.dumps(read(root/'status.json')))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','launch','status','retry-failed','rf-score'])
    p.add_argument('--root',type=Path,default=DEFAULT);p.add_argument('--gpus',default='3,6,7');p.add_argument('--cpu-workers',type=int,default=3);p.add_argument('--detach',action='store_true')
    p.add_argument('--job',type=Path);p.add_argument('--mapping',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.action=='prepare':prepare(a.root)
    elif a.action=='status':print(json.dumps(read(a.root/'status.json'),indent=2))
    elif a.action=='rf-score':rf_score(a.job,a.mapping,a.output)
    elif a.action=='retry-failed':
        with (a.root/'scheduler.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for t in read(a.root/'plan.json')['tasks']:
                path=a.root/'tasks'/(t['id']+'.json');state=read(path)
                if state['status'] in ('failed','blocked'):state['status']='pending';write_json(path,state)
    elif a.detach:
        cmd=[sys.executable,str(SELF),'launch','--root',str(a.root),'--gpus',a.gpus,'--cpu-workers',str(a.cpu_workers)]
        with (a.root/'scheduler.log').open('ab') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write_json(a.root/'scheduler.json',dict(pid=proc.pid,command=cmd));print('scheduler pid',proc.pid)
    else:
        devices=list(map(int,a.gpus.split(',')))
        if not 1<=len(set(devices))<=3 or not 1<=a.cpu_workers<=3:raise ValueError('at most 3 GPUs / 3 CPU scorers')
        run_queue(a.root,devices,a.cpu_workers)


if __name__=='__main__':main()
