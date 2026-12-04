import importlib.util
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('rep',ROOT/'scripts/run-representation-ablation-3d.py')
rep=importlib.util.module_from_spec(spec); spec.loader.exec_module(rep)


def test_support_grid_uses_covariance_extent_not_only_center():
    means=np.array([[.5,.5,.5]])
    cov=np.array([np.diag([.2**2,.1**2,.1**2])])
    g=rep.support_grid(means,cov,np.zeros(3),np.ones(3)*.1,np.array([10,10,10]),sigma=2.)
    assert int(g.sum()) > 1


def test_astar_rejects_inflated_start_and_goal():
    b=np.zeros((5,5,5),bool); b[2,2,2]=True
    assert rep._astar(b,np.zeros_like(b,float),(2,2,2),(4,4,4)) is None
