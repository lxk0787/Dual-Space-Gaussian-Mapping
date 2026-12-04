#!/usr/bin/env python3
"""Run existing best domain pipelines on one verified robot trajectory.

No dataset GT or benchmark scorer is created. Large intermediates stay /runs.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from gmmapro.real_capture.io import atomic_json,sha256

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--profiles',type=Path,required=True)
    p.add_argument('--domain',choices=['indoor','outdoor'],required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--reuse-frontend-from',type=Path,help='Prior domain output, accepted only after all selected RGB-D hashes match')
    p.add_argument('--reuse-frontend-profiles',type=Path,help='Explicit original profile manifest when its mapping is still running')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    profiles=json.loads(a.profiles.read_text());profile=profiles['profiles'][a.domain]
    n=len(profile['frames']);env=os.environ.copy();env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(a.gpu),
        OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1',
        PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'third_party/OVI-MAP')+':'+str(ROOT/'third_party/OVI-MAP/scripts'))
    native=Path('/runs/gmmap-build-shape-coherent-v1-cuda');devel=ROOT/'third_party/OVI-MAP/mapping_ros_ws/devel/lib'
    env['PYTHONPATH']+=':'+str(native/'python')+':'+str(devel)
    env['LD_LIBRARY_PATH']=str(devel)+':'+env.get('LD_LIBRARY_PATH','')
    stages=[]
    if a.reuse_frontend_from is not None:
        import shutil
        old=json.loads((a.reuse_frontend_from/'pipeline.json').read_text())
        if a.reuse_frontend_profiles is not None:old_profiles=a.reuse_frontend_profiles
        else:
            prior_command=next(s['command'] for s in old['stages'] if s['stage']=='mapping')
            if a.domain=='indoor':old_profiles=Path(prior_command[prior_command.index('--sensor-only-scene-manifest')+1])
            else:old_profiles=Path(prior_command[prior_command.index('--profiles')+1])
        if old['source_sha256']!=sha256(old_profiles):raise ValueError('Wrong frontend source manifest')
        previous=json.loads(old_profiles.read_text())['profiles'][a.domain]
        if len(previous['frames'])!=n:raise ValueError('Changed selected frame grid')
        for x,y in zip(previous['frames'],profile['frames']):
            if x['source_frame_id']!=y['source_frame_id'] or any(sha256(x[k])!=sha256(y[k]) for k in ['rgb','depth','quality_mask']):
                raise ValueError('Frontend cache reuse requires identical selected sensor pixels')
        kind='cache' if a.domain=='indoor' else 'proposals'
        if not (a.output/kind).exists():shutil.copytree(a.reuse_frontend_from/kind,a.output/kind)
        atomic_json(a.output/'frontend_reuse.json',dict(parent=str(a.reuse_frontend_from),parent_profiles_sha256=sha256(old_profiles),
            new_profiles_sha256=sha256(a.profiles),rgb_depth_quality_hashes_verified=True,pose_dependent_mapping_and_vlm_reused=False))
    def run(name,command):
        record=dict(stage=name,command=list(map(str,command)),gpu=a.gpu)
        with (a.output/(name+'.log')).open('w') as log:
            result=subprocess.run(record['command'],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        record['returncode']=result.returncode;stages.append(record)
        atomic_json(a.output/'pipeline.json',dict(domain=a.domain,frames=n,source_sha256=sha256(a.profiles),
            stages=stages,status='failed' if result.returncode else 'running',gt_metrics_measured=False))
        if result.returncode:raise RuntimeError(name+' failed; see '+str(a.output/(name+'.log')))
    if a.domain=='indoor':
        cache=a.output/'cache';masks=cache/'cropformer/scannet/indoor';geometry=cache/'depth_segments/scannet/indoor'
        run('cropformer',[sys.executable,ROOT/'scripts/generate-cropformer-masks.py','--input',str(Path(profile['root'])/'color/*.jpg'),
            '--output',masks,'--start','0','--end',str(n),'--step','1','--resume'])
        run('depth_segments',[sys.executable,ROOT/'scripts/generate-depth-segments.py','--dataset','scannet_nyu',
            '--data-root',Path(profile['root']).parent,'--scene','indoor','--output',geometry,'--start','0','--end',str(n),'--step','1','--resume'])
        run('mapping',[sys.executable,ROOT/'scripts/run-replica-benchmark.py','--dataset','scannet_nyu',
            '--data-root',Path(profile['root']).parent,'--cache-root',cache,'--runs-root',a.output/'mapping',
            '--scenes','indoor','--seeds','0','--methods','gmmap_ovi_instance_gmm','--start','0','--end',str(n),
            '--step','1','--gpu',str(a.gpu),'--allow-shared-gpu','--minimum-free-gpu-mib','16000',
            '--num-threads','4','--gmmap-cuda','--gmmap-native-build-dir',native,
            '--gmmap-config-preset','three_branch_indoor_v1','--stop-after','mapping',
            '--sensor-only-scene-manifest',a.profiles])
    else:
        proposals=a.output/'proposals'
        if not (proposals/'manifest.json').exists():
            run('fastsam',[sys.executable,ROOT/'scripts/run-real-capture.py','--stage','proposals','--source',profiles['source'],
                '--profiles',a.profiles,'--output',proposals])
        run('mapping',[sys.executable,ROOT/'scripts/run-real-capture.py','--stage','outdoor-map','--source',profiles['source'],
            '--profiles',a.profiles,'--proposals',proposals,'--output',a.output/'mapping','--gpu',str(a.gpu)])
    atomic_json(a.output/'pipeline.json',dict(domain=a.domain,frames=n,source_sha256=sha256(a.profiles),stages=stages,
        status='complete',gt_metrics_measured=False,real_robot_control_executed=False))


if __name__=='__main__':main()
