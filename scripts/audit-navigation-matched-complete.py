#!/usr/bin/env python3
"""Independent accounting of the frozen fresh campaign; no planner execution."""
import argparse,collections,json,math
from pathlib import Path
import numpy as np
from gmmapro.navigation.ompl_common import save,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--report',type=Path,required=True);args=p.parse_args()
    repo=Path(__file__).resolve().parents[1];contract=json.loads((args.root/'manifest.json').read_text())['contract']
    release=json.loads((args.report/'validation.json').read_text())
    for name,digest in release['artifacts'].items():assert sha(args.report/name)==digest,name
    supplement=args.report/'supplement_validation.json'
    if supplement.exists():
        extra=json.loads(supplement.read_text())
        assert extra['primary_validation_sha256']==sha(args.report/'validation.json')
        for name,digest in extra['artifacts'].items():assert sha(args.report/name)==digest,name
    for name,digest in contract['sources'].items():assert sha(repo/name)==digest,name
    inputs=Path('/runs/navigation-ground-field-v1/inputs');input_files=0
    for scene,files in contract['inputs'].items():
        for name,digest in files.items():
            assert sha(inputs/scene/name)==digest
            input_files+=1
    aggregate={(r['group'],r['method']):r for r in json.loads((args.report/'aggregate.json').read_text())}
    rows=[];setups=[];pairs=0
    for scene in contract['scenes']:
        complete=json.loads((args.root/'scenes'/scene/'complete.json').read_text());assert 'worker_error' not in complete
        idle=json.loads((args.root/'scenes'/scene/'idle_calibration.json').read_text())
        assert max(idle['cpu_fraction'].values())<idle['limit_per_worker']
        for method in contract['methods']:
            folder=args.root/'workers'/scene/method;setup=json.loads((folder/'setup.json').read_text());setups.append(setup)
            assert setup['error'] is None and setup['source_mesh_loaded'] is False
            assert setup['core']==complete['core'] and setup['nice']==0
            assert setup['cuda_visible_devices']==('' if method=='rrt_cpu' else complete['gpu'])
            assert setup['timeout_s']==(None if method.startswith('rrt') else 60.)
            order=[]
            for seed in contract['seeds']:
                for task in range(contract['tasks']):
                    path=folder/f'query-{seed}-{task:02d}.json';raw=json.loads(path.read_text());row=json.loads((args.root/'evaluated'/scene/method/path.name).read_text())
                    assert row['raw_json_sha256']==sha(path)
                    assert all(math.isfinite(raw[k]) and raw[k]>=0 for k in ['query_s','service_wall_s','persistence_s'])
                    assert raw['service_wall_s']+1e-4>=raw['query_s']+raw['persistence_s']
                    assert (raw['scene'],raw['method'],raw['seed'],raw['task'])==(scene,method,seed,task)
                    if raw['solver_success']:
                        assert sha(path.with_suffix('.npz'))==raw['prediction_sha256']
                        assert row['success']==bool(row['physical_validation']['valid'])
                    order.append(raw['position']);rows.append(row)
                    if method.startswith('rrt') and raw['solver_success']:
                        assert raw['details']['first_solution_s']>=0 and raw['details']['shortcut_s']>=0
                        assert raw['details']['first_solution_s']+raw['details']['shortcut_s']<=raw['query_s']+.05
                        if method=='rrt_cuda':
                            cpu=np.load(args.root/'workers'/scene/'rrt_cpu'/path.with_suffix('.npz').name)['path']
                            gpu=np.load(path.with_suffix('.npz'))['path'];np.testing.assert_array_equal(cpu,gpu);pairs+=1
            assert collections.Counter(order)=={k:6 for k in range(5)},(scene,method,order)
    assert len(rows)==4500
    assert pairs==sum(r['method']=='rrt_cpu' and r['solver_success'] for r in rows)
    assert len({(r['scene'],r['method'],r['seed'],r['task']) for r in rows})==4500
    for group in ['all','easy','medium','hard']:
        for method in contract['methods']:
            rr=[r for r in rows if r['method']==method and (group=='all' or r['scene'].startswith(group+'_'))];a=aggregate[group,method]
            assert a['requests']==len(rr) and a['successes']==sum(r['success'] for r in rr)
            times=[r['query_s'] for r in rr]
            assert abs(a['query_mean_s']-np.mean(times))<1e-12 and abs(a['query_p95_s']-np.percentile(times,95))<1e-12
    batch=json.loads((args.root/'complete.json').read_text());assert batch['queries']==4500
    memory=json.loads((args.root/'campaign_resources.json').read_text());assert memory['rss_samples']>0 and memory['full_samples']>0
    save(args.report/'independent_audit.json',dict(valid=True,records=len(rows),fresh_planner_processes=len(setups),
        exact_rrt_path_pairs=pairs,input_files_rehashed=input_files,all_five_cyclic_positions_balanced=True,
        cpu_and_gpu_rrt_timing_present=True,all20_group_latency_distributions_recomputed=True,
        report_validation_sha256=sha(args.report/'validation.json'),source_sha256=sha(__file__),
        supplemental_validation_sha256=sha(supplement) if supplement.exists() else None,
        solver_failures=sum(not r['solver_success'] for r in rows),
        note='Solver failures and physical rejections are counted, never dropped. PSS/USS are simultaneous sampled peaks, not sums of individual maxima.'))
    print('Independent frozen campaign audit passed:',len(rows),'queries;',pairs,'exact CPU/CUDA RRT pairs')

if __name__=='__main__':main()
