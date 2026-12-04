import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest


def module():
    path=Path(__file__).resolve().parents[1]/'scripts/outdoor-consensus-kitti-official.py'
    s=importlib.util.spec_from_file_location('adapter',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


@pytest.mark.parametrize('weighting',['uniform','confidence'])
def test_official_adapter_uses_frozen_projection_without_gt(tmp_path,monkeypatch,weighting):
    m=module();xyz=np.array([[.1,0,0],[.2,0,0],[2.,0,0]],np.float32)
    labels=np.array([26,11,26]);conf=np.array([.9,.1,.8])
    config=dict(gmmap=dict(official_surface_projection='protocol_voxel_centers',official_surface_weighting=weighting),
        evaluation=dict(voxel_m=1.,hierarchical_ellipsoid=dict(core_radius_by_label={'11':2.,'26':1.})))
    e=dict(is_free=np.array([False]),means=np.zeros((1,3)),covariances=np.eye(3)[None],semantic_labels=np.array([26]),
        appearance_mean=np.zeros((1,3)),appearance_variance=np.ones((1,3)),appearance_weight=np.ones(1))
    monkeypatch.setattr(m,'cluster_surface_instances_hierarchical_ellipsoid',lambda xyz,*args,**kwargs:(np.arange(len(xyz))+1,{}))
    monkeypatch.setattr(m,'merge_instance_cores_by_entity_evidence',lambda ids,*args:ids)
    mapper=SimpleNamespace(assign_occupied_component_ids=lambda xyz:np.zeros(len(xyz),int))
    graph=SimpleNamespace(decode=lambda ids:ids)
    m.prepare(tmp_path,mapper,graph,config,xyz,labels,conf,e)
    expected=m.aggregate_rayfronts_voxel_labels(xyz,labels,conf if weighting=='confidence' else np.ones(3),1.)
    with np.load(tmp_path/'official_surface.npz') as z:
        for key,arr in zip(('xyz','labels','confidence'),expected):np.testing.assert_array_equal(z[key],arr)


def test_official_window_mismatch_refused_before_prediction_export(tmp_path,monkeypatch):
    import gmmapro.evaluation.kitti360 as k
    monkeypatch.setattr(k,'discover_windows',lambda *args:[])
    (tmp_path/'manifest.json').write_text(json.dumps(dict(dataset_root='/data/datasets/kitti360',official_eval_windows=['missing.ply'])))
    with pytest.raises(ValueError,match='window set mismatch'):module().evaluate(tmp_path,tmp_path)


def test_diagnostic_json_nonfinite_is_null_and_arrays_unchanged(tmp_path):
    path=Path(__file__).resolve().parents[1]/'scripts/run-outdoor-consensus-gate.py'
    s=importlib.util.spec_from_file_location('gate',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    diagnostic=np.array([np.nan,np.inf,.5]);target=tmp_path/'manifest.json'
    m.write(target,{'bridge':diagnostic,'count':np.int64(2)})
    assert json.loads(target.read_text())=={'bridge':[None,None,.5],'count':2}
    assert np.isnan(diagnostic[0]) and np.isinf(diagnostic[1])
    assert not Path(str(target)+'.tmp').exists()


def test_nonfinite_prediction_geometry_is_not_sanitized(tmp_path):
    with pytest.raises(ValueError,match='nonfinite prediction geometry'):
        module().prepare(tmp_path,None,None,{},np.array([[np.nan,0,0]]),np.array([26]),np.ones(1),
                         {'means':np.zeros((1,3)),'covariances':np.eye(3)[None]})
