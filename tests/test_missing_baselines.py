import importlib.util
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def module(filename):
    spec=importlib.util.spec_from_file_location(filename,ROOT/'scripts'/filename)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_indoor_projection_never_fills_unsupported_points():
    m=module('evaluate-indoor-semantic-baseline.py')
    sem,ids=m.project(np.array([[0.,0.,0.]]),np.array([3]),np.array([7]),np.array([[.049,0,0],[.05,0,0],[.4,0,0]]))
    np.testing.assert_array_equal(sem,[3,0,0]);np.testing.assert_array_equal(ids,[7,0,0])


def test_indoor_cc26_generated_without_gt_and_one_id_for_connected_semantics():
    from gmmapro.evaluation.outdoor_full import cc26
    xyz=np.array([[0,0,0],[.05,.05,0],[.1,.1,0],[.25,0,0]])
    labels=np.array([3,3,4,3]);ids=cc26(xyz,labels,[3,4],grid=.05)
    assert ids[0]==ids[1]>0 and ids[2]!=ids[1] and ids[3]!=ids[0]


def test_outdoor_ovo_runs_frozen_sensor_adapter_and_exact_job(tmp_path):
    m=module('run-missing-baselines.py')
    p=tmp_path/'job.json';p.write_text(json.dumps(dict(dataset='semantickitti',method='OVO-SLAM')))
    task=dict(kind='map',family='outdoor',job=str(p),reuse_run='/runs/prior')
    cmd=m.command(tmp_path,task,tmp_path/'new',6)
    assert '--sparse-depth-adapter' in cmd and '--full-job' in cmd
    assert cmd[cmd.index('--gpu')+1]=='6' and cmd[cmd.index('--reuse-run')+1]=='/runs/prior'


def test_full_scorer_exposes_native_for_ovo_without_changing_existing_methods():
    # Explicit route addition, no relabeling OVO as OVI to enable native scoring.
    source=(ROOT/'scripts/evaluate-outdoor-full-baseline.py').read_text()
    assert "job['method'] in ('OVI','OVO-SLAM')" in source


def test_missing_baseline_scope_has_three_distinct_official_encoders():
    m=module('run-missing-baselines.py')
    assert m.FAMILY==('NACLIP-3D','Trident-3D','ConceptFusion')
    assert 'scripts/evaluate-outdoor-full-baseline.py' in m.FILES


def test_rf_scorer_reserves_gpu_but_ovi_and_outdoor_score_on_cpu(tmp_path):
    m=module('run-missing-baselines.py')
    path=tmp_path/'rf.json';path.write_text(json.dumps({'protocol':'rayfronts12'}))
    assert m.needs_gpu(dict(kind='eval',family='indoor',job=str(path)))
    path.write_text(json.dumps({'protocol':'ovi8'}))
    assert not m.needs_gpu(dict(kind='eval',family='indoor',job=str(path)))
    assert not m.needs_gpu(dict(kind='eval',family='outdoor',job=str(path)))


def test_bounded_cosine_retains_rowwise_values_and_full_denoising_window():
    import torch
    m=module('run-indoor-semantic-baseline.py')
    def official(a,b,softmax=False):
        a=a/a.norm(dim=-1,keepdim=True);b=b/b.norm(dim=-1,keepdim=True)
        out=(a.reshape(1,len(a),1,-1)@b.reshape(len(b),1,-1,1)).reshape(len(b),len(a))
        return torch.softmax(100*out,dim=-1) if softmax else out
    torch.manual_seed(7);a=torch.randn(17,32);b=torch.randn(101,32)
    full=official(a,b,True);bounded=m.bounded_cosine(official,torch,13)(a,b,True)
    assert torch.equal(full,bounded)
    def decode(sim):
        sim=sim.clone();sim[:,sim.max(dim=0).values<.5]=-torch.inf
        score,ids=sim.max(dim=1);return torch.where(score<.1,0,ids+1)
    assert torch.equal(decode(full),decode(bounded))
