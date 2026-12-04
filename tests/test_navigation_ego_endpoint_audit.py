import importlib.util
from pathlib import Path
import numpy as np
import pytest


def test_endpoint_audit_uses_robot_radius_and_complete_candidate_filter():
    pytest.importorskip('torch')
    if not Path('/data/external/navigation_references/splatnav/ellipsoids/intersection_utils.py').exists():
        pytest.skip('Pinned Splat-Nav source unavailable')
    path=Path(__file__).resolve().parents[1]/'scripts/report-ego-navigation-details.py'
    spec=importlib.util.spec_from_file_location('ego_audit',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    means=np.zeros((1,3));cov=np.array([np.diag([1.,.25,.0625])])
    # Inside, center outside but body touching, separated candidate, and no AABB candidate.
    points=np.array([[0,0,0],[0,.55,0],[0,.7,0],[5,5,5]])
    assert module.sphere_endpoint_clearance(means,cov,points).tolist()==[False,False,True,True]
