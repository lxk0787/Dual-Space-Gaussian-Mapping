"""Objective ablation checks; no large scene assets or GPU required."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('dgmm_ablation', ROOT/'scripts/run-dgmm-free-socp-ablation.py')
ablation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ablation)


def test_isotropic_metric_matches_mean_strength_in_active_dimension():
    shape = np.diag([.4, 2., .7])
    metric = np.linalg.inv(shape)
    horizontal = np.linalg.inv(ablation.isotropic_shape(shape, True))
    np.testing.assert_allclose(horizontal[:2,:2], np.eye(2)*np.trace(metric[:2,:2])/2)
    assert horizontal[2,2] == metric[2,2]
    np.testing.assert_allclose(np.linalg.inv(ablation.isotropic_shape(shape,False)),np.eye(3)*np.trace(metric)/3)


def test_bezier_endpoints_exact():
    data=ablation.basis_endpoints(6)
    expected=np.array([[-120,360,-360,120,0,0,0],[0,0,0,-120,360,-360,120]]).T
    # Third derivative endpoints are the only nonzero coefficients involved.
    assert data['ddd_time_pts'].dtype==np.float32
    np.testing.assert_array_equal(data['ddd_time_pts'],expected)
    np.testing.assert_array_equal(data['time_pts'][:,0], [1,0,0,0,0,0,0])
    np.testing.assert_array_equal(data['time_pts'][:,1], [0,0,0,0,0,0,1])


def test_replay_domain_hard_constraints_fixed_between_objectives():
    pytest.importorskip('clarabel')
    from gmmapro.navigation.free_conic_splat import ConicFreeCell
    A=np.vstack([np.eye(3),-np.eye(3)]).astype(np.float32);b=np.ones(6,np.float32)
    center=np.zeros(3);shape=np.diag([1.,.5,.7]);M=np.linalg.inv(np.linalg.cholesky(shape))
    cell=ConicFreeCell(10,center,shape,M,shape,-np.ones(3),np.ones(3),A,b,np.arange(6))
    polytopes=[(A,b),(A.copy(),b.copy())];records={id(a):(a,v,cell) for a,v in polytopes}
    occupied={id(a):(np.arange(6),center) for a,_ in polytopes}
    path=np.array([[-.4,0,0],[.4,0,0]], dtype=np.float32)
    cfg={'metric_weight':.001,'clearance_target_m':.023,'clearance_weight':100.}
    recovered=(path,polytopes,records,occupied,[cell,cell],'same-immutable-domain')
    for method in ablation.VARIANTS:
        spans,meta=ablation.solve(recovered,method,cfg,False)
        assert meta['solver_success'] and meta['free_component_ids']==[10,10]
        assert meta['soc_constraints']==14 and meta['domain_sha256']=='same-immutable-domain'
        assert (np.linalg.norm(spans[:,:,:3]@M.T,axis=2)<=1+1e-7).all()
        assert ((spans[:,:,:3]@A.T-b)<=1e-7).all()
        if method=='no_metric':assert meta['metric_segments']==0
        if method=='no_clearance':assert meta['clearance_auxiliaries']==0
