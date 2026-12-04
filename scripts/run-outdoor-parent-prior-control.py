#!/usr/bin/env python3
"""Sequentially evaluate one frozen semantic readout control on both dev scenes."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from gmmapro.evaluation.field_suite import ROOT, BASE, DEV, states, check_sources
from gmmapro.outdoor.field_replay import atomic_json, digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--detach',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    if a.detach:
        receipt=a.output/'controller.json'
        if receipt.exists():raise ValueError('controller already recorded; inspect instead of duplicate launch')
        with (a.output/'controller.log').open('xb') as log:
            command=[sys.executable,str(Path(__file__).resolve()),'--source-root',str(a.source_root),'--output',str(a.output)]
            worker=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL,start_new_session=True)
        atomic_json(receipt,dict(pid=worker.pid,command=command));print(worker.pid);return
    with (a.output/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        paths=[Path(__file__).resolve(),ROOT/'scripts/export-outdoor-parent-prior-semantics.py',
               ROOT/'src/gmmapro/outdoor/coverage_field_readout.py',a.source_root/'source_lock.json']
        frozen={str(path):digest(path) for path in paths}
        atomic_json(a.output/'plan.json',dict(scenes=list(DEV),seeds=[0],backoff_active_unknown=False,
            automatic_transfer=False,source_hashes=frozen,scope='semantic-only readout development control'))
        pending=list(DEV)
        while pending:
            scene=pending[0];task_states=states(a.source_root)
            required=['capture-'+scene,'replay-O-'+scene,'replay-R-'+scene]
            if any(task_states[k]['status'] in ('failed','blocked') for k in required):
                atomic_json(a.output/'status.json',dict(status='blocked',scene=scene,dependencies=required));return
            if not all(task_states[k]['status']=='complete' for k in required):
                atomic_json(a.output/'status.json',dict(status='waiting',scene=scene,pending=pending));time.sleep(30);continue
            check_sources(a.source_root)
            if any(digest(path)!=sha for path,sha in frozen.items()):raise ValueError('changed control source')
            source={k:Path(task_states[k]['output']) for k in required};dest=a.output/scene
            atomic_json(a.output/'status.json',dict(status='running',scene=scene,pending=pending))
            try:
                with (a.output/(scene+'.log')).open('a') as log:
                    def run(cmd):
                        cmd=list(map(str,cmd));log.write(json.dumps(cmd)+'\n');log.flush()
                        subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                    if not (dest/'manifest.json').exists():
                        run([sys.executable,ROOT/'scripts/export-outdoor-parent-prior-semantics.py',
                            '--field-run',source['replay-O-'+scene],'--hard-control',source['replay-R-'+scene],
                            '--cache',source['capture-'+scene]/'replay','--output',dest])
                    publication=json.loads((dest/'manifest.json').read_text())
                    if (publication['status']!='complete' or not publication['same_surface_and_R_identity']
                        or digest(dest/'raw_predictions/gmmap.npz')!=publication['prediction_sha256']):
                        raise ValueError('invalid readout publication')
                    for path,sha in publication['sources'].items():
                        if digest(path)!=sha:raise ValueError('mutated control input: '+path)
                    job=json.loads((BASE/'jobs'/(scene+'-OVI-s0.json')).read_text());job.update(method='Field-parent-prior',seed=0)
                    atomic_json(dest/'job.json',job)
                    run([sys.executable,ROOT/'scripts/evaluate-outdoor-candidate-full.py','--job',dest/'job.json',
                        '--queries',BASE/'queries'/scene,'--surface',dest/'raw_predictions/gmmap.npz',
                        '--output',dest/'evaluation','--native-instances','--neighbor-cache',a.source_root/'shared-neighbors'])
                    done=json.loads((dest/'evaluation/manifest.json').read_text())
                    if done['status']!='complete':raise ValueError('incomplete scoring')
                    for key in ('aggregate','ap','surface','ap_availability'):
                        if digest(done[key]['path'])!=done[key]['sha256']:raise ValueError('changed scoring output')
                pending.pop(0)
            except Exception as error:
                atomic_json(a.output/'status.json',dict(status='failed',scene=scene,error=repr(error)));raise
        atomic_json(a.output/'status.json',dict(status='complete',scenes=list(DEV),automatic_transfer=False))


if __name__=='__main__':main()
