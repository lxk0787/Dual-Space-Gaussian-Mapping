#!/usr/bin/env python3
"""Replace historical 90 s / two-thread reuse with this matrix's 60 s / one thread.

Old outputs are MOVED to a clearly labelled reference directory, not erased.
Run only after all 90 cached workers have been materialized by the parent queue.
"""
import argparse,json,os,subprocess,sys,time,signal
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from gmmapro.navigation.ompl_common import save

ROOT=Path('/root/gmmappro');RUN=Path('/runs/navigation-narrow-v1/full')
OLD=Path('/runs/navigation-narrow-v1/legacy90-reference')
def read(p):return json.loads(p.read_text())

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);p.add_argument('--drain-supervisor',type=int);a=p.parse_args()
    if a.drain_supervisor:
        command=(Path('/proc')/str(a.drain_supervisor)/'cmdline').read_bytes().decode().split('\0')
        assert any(x.endswith('/refresh-narrow-splat-baseline.py') or x=='scripts/refresh-narrow-splat-baseline.py' for x in command)
        os.kill(a.drain_supervisor,signal.SIGTERM)
        # Do not terminate active trials: drain this exact run/method, then
        # resume the pending queue at a larger concurrency. No duplicate workers.
        while True:
            active=[]
            for proc in Path('/proc').iterdir():
                if not proc.name.isdigit():continue
                try:cmd=(proc/'cmdline').read_bytes().decode().split('\0')
                except (FileNotFoundError,PermissionError,ProcessLookupError):continue
                if str(RUN) in cmd and 'splat_so3' in cmd and any(x.endswith('/run-narrow-navigation.py') for x in cmd):active.append(proc.name)
            if not active:break
            time.sleep(5)
    scenes=read(Path('/runs/navigation-narrow-v1/retained_inventory.json'))['retained']
    statuses=read(RUN/'status.json')
    assert sum(x.get('reused',False) for x in statuses)==90, 'wait for parent cached baseline stage'
    def run(job):
        s,k=job;folder=RUN/s/'splat_so3'/f'seed-{k}';result=folder/'results.json'
        if result.exists() and read(result)['manifest'].get('reused_from'):
            target=OLD/s/'splat_so3'/f'seed-{k}'/'results.json';target.parent.mkdir(parents=True,exist_ok=True)
            assert not target.exists(), 'never overwrite historical reference'
            result.replace(target)
        command=[sys.executable,str(ROOT/'scripts/run-narrow-navigation.py'),'--root',str(RUN),'--scene',s,'--method','splat_so3','--seed',str(k)]
        with (folder/'rerun60.log').open('a') as log:
            r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
        return dict(scene=s,seed=k,returncode=r.returncode)
    done=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for f in as_completed([pool.submit(run,(s,k)) for s in scenes for k in [0,1,2]]):
            done.append(f.result());save(RUN/'baseline_refresh_status.json',done);print(len(done),90,done[-1],flush=True)
    save(RUN/'baseline_refresh_complete.json',dict(workers=90,failed=[x for x in done if x['returncode']],reason='same 60-second wall budget and single CPU thread; previous 90-second / two-thread results retained outside main table'))

if __name__=='__main__':main()
