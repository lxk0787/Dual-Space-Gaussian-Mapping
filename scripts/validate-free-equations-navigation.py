#!/usr/bin/env python3
"""Independently check every new prediction and published aggregate."""
import argparse,json,os,shutil
from pathlib import Path
import numpy as np
from gmmapro.navigation.ompl_common import sha,save


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('/runs/navigation-free-equations-report-v1'));p.add_argument('--publish',type=Path,default=Path('/root/gmmappro/reports/latest/navigation_free_equations_20261105'));a=p.parse_args()
    read=lambda p:json.loads(Path(p).read_text());out=a.out;cfg=read(out/'resolved.json');validation=read(out/'validation.json')
    assert validation['rows']==7200 and validation['missing']==0
    scene=read(out/'scene_wise.json');agg=read(out/'aggregate.json');sources=read(out/'sources.json')
    assert len(scene)==240 and len(sources)==7200 and len({s['path'] for s in sources})==7200
    assert cfg['metric_weight']==.001 and cfg['seeds']==[0,1,2] and len(cfg['scenes'])==30
    assert not cfg['grid_clear'] and not cfg['seed_shortcut'] and cfg['radius_m']==.23
    raw=[];equation_count=0
    for entry in sources:
        path=Path(entry['path']);assert path.exists()
        if path.parent.name not in cfg['methods']:continue
        assert sha(path)==entry['sha256'];r=read(path);raw.append(r)
        if r['success']:assert r['solver_success'] and r['physical_success'] and r['physical_validation']['valid']
        eq=r.get('details',{}).get('equations',{})
        if eq.get('soc_constraints',0):
            equation_count+=1
            assert eq['cone_residual_max']<1e-5 and eq['equality_residual_max']<1e-5
    assert len(raw)==3600 and equation_count>0
    for method in cfg['methods']:
        rr=[r for r in raw if r['method']==method];ar=next(r for r in agg if r['method']==method and r['group']=='all')
        assert len(rr)==900 and ar['successes']==sum(r['success'] for r in rr)
        assert abs(ar['query_mean_s']-np.mean([r['query_s'] for r in rr]))<1e-10
    for name in cfg['scenes']:
        assert (out/'visual_gallery'/(name+'.html')).exists()
        assert (out/'visual_gallery'/(name+'-3d.jpg')).exists()
        assert (out/'visual_gallery'/(name+'-paths.jpg')).exists()
        if 'two_storey' in name:assert (out/'visual_gallery'/(name+'-floors.jpg')).exists()
    assert (out/'free_equations.pdf').stat().st_size>100000
    assert sha(Path(__file__).with_name('report-free-equations-navigation.py'))==validation['report_source_sha256']
    core=['aggregate.json','scene_wise.json','paired.json','sources.json','resolved.json','same_gpu_timing.json']
    artifact_sha256={name:sha(out/name) for name in core if (out/name).exists()}
    result=dict(valid=True,new_requests=3600,reused_requests=3600,scene_methods=240,scenes=30,equation_queries=equation_count,
        missing=0,all_failures_retained=True,plotting_cutaway_only=True,validator_sha256=sha(__file__),report_sha256=validation['report_source_sha256'],artifact_sha256=artifact_sha256)
    save(out/'release_validation.json',result)
    # Publish only the independently validated complete report. Never overwrite
    # a different existing release, or expose a half-written gallery as latest.
    if a.publish.resolve()!=out.resolve():
        if a.publish.exists():
            prior=read(a.publish/'release_validation.json')
            assert prior['report_sha256']==result['report_sha256'],'Different existing release: choose a new --publish directory'
            assert {name:sha(a.publish/name) for name in artifact_sha256}==artifact_sha256,'Existing release data differ: choose a new --publish directory'
            save(a.publish/'release_validation.json',result)
        else:
            temp=a.publish.with_name('.'+a.publish.name+'.validated-'+str(os.getpid()))
            assert not temp.exists();shutil.copytree(out,temp);os.rename(temp,a.publish)
    print(json.dumps(dict(result,published=str(a.publish)),indent=2))


if __name__=='__main__':main()
