import importlib.util
from pathlib import Path
import pytest
from gmmapro.navigation.ompl_common import AXES,sha


@pytest.fixture
def report():
    p=Path(__file__).resolve().parents[1]/'scripts/report-certified-free-comparison.py'
    spec=importlib.util.spec_from_file_location('cert_report',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


def test_common_success_timing_excludes_fast_failure(report):
    def row(t,ok,seconds):return dict(task=t,seed=0,success=ok,query_s=seconds,validation={'path_length':4.})
    g={'base':[row(0,True,1),row(1,False,.001)],'new':[row(0,True,.5),row(1,True,2)]}
    d=report.pairs(g,'base','new')
    assert d['recovered']==1 and d['lost']==0
    assert d['common_success']==1 and d['common_query_delta']['mean']==-.5


def test_missing_seed_and_changed_input_rejected(report,tmp_path):
    (tmp_path/'map').write_text('frozen geometry')
    cfg=dict(code={'a':'b'},limit=2)
    d=dict(complete=True,contract=dict(code=cfg['code'],seed=0,method='splat',limit=2,input_hashes={'map':sha(tmp_path/'map')}),
        rows=[dict(seed=0,task=0),dict(seed=0,task=1)],
        manifest=dict(robot_axes=AXES.tolist(),goal_tolerance=.1,protocol='same_native_gmmap_occupied_2sigma_fixed_yaw_v2'))
    assert len(report.verified_rows(d,tmp_path,cfg,'splat',0))==2
    with pytest.raises(AssertionError):report.verified_rows(d,tmp_path,cfg,'splat',1)
    (tmp_path/'map').write_text('different geometry')
    with pytest.raises(AssertionError):report.verified_rows(d,tmp_path,cfg,'splat',0)


def test_complete_report_applies_gridfix_to_whole_method_not_best_scene(report,tmp_path,monkeypatch):
    import json
    import sys
    from gmmapro.navigation.ompl_common import save
    root=tmp_path/'original';fixed=tmp_path/'fixed';inputs=tmp_path/'inputs';out=tmp_path/'report'
    methods=list(report.LABELS)
    cfg=dict(scenes=['Apartment','Easy'],methods=methods,seeds=[0],limit=2,
        input_root=str(inputs),code={'base':'abc'},development_scenes=['Apartment','Easy'])
    fixcfg=dict(cfg,methods=['sfc1','sfc2','nerfnav_gmm'],code={'base':'abc','wrapper':'def'})
    save(root/'config.resolved.json',cfg);save(fixed/'config.resolved.json',fixcfg)
    for scene in cfg['scenes']:
        source=inputs/scene;source.mkdir(parents=True)
        (source/'map').write_text('map')
        save(source/'manifest.json',dict(source_sha256=scene))
        for destination,config in [(root,cfg),(fixed,fixcfg)]:
            for method in config['methods']:
                ok=destination==root  # Repaired result is intentionally WORSE.
                rows=[dict(seed=0,task=i,success=ok,solver_success=ok,query_s=.1,validation_s=.01,
                    samples=[[0,0,0],[1,0,0]],validation=dict(valid=ok,reason='ok' if ok else 'collision',
                    path_length=1.,goal_error=0.,start_error=0.,minimum_clearance_lower_bound=.1)) for i in range(2)]
                manifest=dict(robot_axes=AXES.tolist(),goal_tolerance=.1,
                    protocol='same_native_gmmap_occupied_2sigma_fixed_yaw_v2',build_s=.5,
                    adaptations=['test'],initialization_error=None,baseline_grid_fix=destination==fixed)
                save(destination/scene/method/'seed-0/results.json',dict(complete=True,
                    contract=dict(code=config['code'],seed=0,method=method,limit=2,input_hashes={'map':sha(source/'map')}),
                    manifest=manifest,rows=rows,peak_rss_bytes=100))
    monkeypatch.setattr(sys,'argv',['report','--root',str(root),'--baseline-rerun',str(fixed),'--out',str(out),'--no-figures'])
    report.main()
    aggregate=json.loads((out/'aggregate.json').read_text())
    assert aggregate['complete']
    assert aggregate['methods']['sfc1']['pooled']['successes']==0
    assert aggregate['methods']['splat']['pooled']['successes']==4
    audit=json.loads((out/'baseline_gridfix_audit.json').read_text())
    assert len(audit)==6
    assert all(row['paired']['lost']==2 for row in audit)
