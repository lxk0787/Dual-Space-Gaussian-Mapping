#!/usr/bin/env python3
"""Independent lightweight release checks for the completed RRT rerun."""
import argparse,json
from pathlib import Path
import numpy as np
from gmmapro.navigation.ompl_common import sha,save


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('/root/gmmappro/reports/latest/navigation_rrt_uncapped_20261029'));a=p.parse_args()
    out=a.out;read=lambda p:json.loads(Path(p).read_text());resolved=read(out/'resolved.json');cfg=resolved['contract']
    assert cfg['timeout_s'] is None and cfg['max_iterations'] is None and cfg['seeds']==[0,1,2]
    assert len(cfg['scenes'])==30 and cfg['tasks']==10
    rows=read(out/'scene_wise.json');agg=read(out/'aggregate.json');sources=read(out/'sources.json');first=read(out/'first_sources.json')
    assert len(rows)==120 and len(sources)==3600 and len(first)==900
    raw=[]
    for entry in sources:
        path=Path(entry['path']);assert path.exists()
        if path.parent.name=='ground_rrt_uncapped':
            assert sha(path)==entry['sha256'];r=read(path);raw.append(r)
            assert r['timeout_s'] is None and r['max_iterations'] is None
            if r['success']:assert r['physical_validation']['valid'] and r['ground_valid']
    assert len(raw)==900 and len({(r['scene'],r['seed'],r['task']) for r in raw})==900
    rr=next(r for r in agg if r['method']=='ground_rrt_uncapped' and r['group']=='all')
    assert rr['successes']==sum(r['success'] for r in raw)
    assert rr['solver_successes']==sum(r['solver_success'] for r in raw)
    assert rr['model_valid_routes']==sum(r['model_valid'] for r in raw)
    assert abs(rr['query_mean_s']-np.mean([r['query_s'] for r in raw]))<1e-12
    assert abs(rr['query_p95_s']-np.percentile([r['query_s'] for r in raw],95))<1e-12
    for s in cfg['scenes']:
        sr=next(r for r in rows if r['scene']==s and r['method']=='ground_rrt_uncapped')
        subset=[r for r in raw if r['scene']==s];assert len(subset)==30
        assert sr['successes']==sum(r['success'] for r in subset)
    assert len(list((out/'visual_gallery').glob('*.jpg')))==30
    assert (out/'rrt_uncapped.pdf').stat().st_size>100000
    validation=read(out/'validation.json');assert validation['missing']==0 and not validation['worker_errors']
    assert sha(Path(__file__).with_name('report-ground-rrt-uncapped.py'))==validation['report_source_sha256']
    audit=read(out/'kernel_equivalence.json');assert audit['contact_decision_mismatches']==0
    assert sum(r['swept_edges'] for r in audit['scenes'])==400
    assert all(r['first_path_bitwise_equal'] and not r['swept_decision_mismatches'] for r in audit['scenes'])
    result=dict(valid=True,rrt_requests=900,comparison_requests=3600,scenes=30,visual_scenes=30,
        missing=0,worker_errors=0,solver_successes=rr['solver_successes'],physical_successes=rr['successes'],
        no_deadline=True,no_total_iteration_limit=True,validator_source_sha256=sha(__file__),
        report_source_sha256=validation['report_source_sha256'],source_manifest_sha256=validation['manifest_sha256'])
    save(out/'release_validation.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
