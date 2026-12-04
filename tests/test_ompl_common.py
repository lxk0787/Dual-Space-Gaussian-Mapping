import numpy as np
import pytest

from gmmapro.navigation.ompl_common import astar


def test_astar_exact_endpoints_anisotropic_metric():
    blocked=np.zeros((5,5,5),bool)
    start=np.array([.1,.1,.1]);goal=np.array([3.7,7.5,3.7])
    path=astar(blocked,np.zeros(3),np.array([1.,2.,1.]),start,goal)
    np.testing.assert_array_equal(path[0],start)
    np.testing.assert_array_equal(path[-1],goal)
    blocked[0,0,0]=True
    assert astar(blocked,np.zeros(3),np.array([1.,2.,1.]),start,goal) is None


def wall():
    return np.array([[[0,-10,-10],[0,10,-10],[0,10,10]],[[0,-10,-10],[0,10,10],[0,-10,10]]],float)


def test_mesh_collision_not_affected_by_goal_tolerance():
    pytest.importorskip('open3d')
    from gmmapro.navigation.ompl_common import MeshValidator
    validator=MeshValidator(wall(),[-101,-20,-20],[101,20,20],np.ones(3)*.1)
    path=np.array([[-100.,0,0],[100.,0,0]])
    for tolerance in [.1,10.]:
        r=validator.validate(path,path[0],path[-1],goal_tolerance=tolerance)
        assert not r['valid']
        assert r['reason']=='mesh_contact_or_unresolved_margin'
        assert r['samples_checked']>64


def test_mesh_start_goal_and_finite_checks():
    pytest.importorskip('open3d')
    from gmmapro.navigation.ompl_common import MeshValidator
    validator=MeshValidator(wall(),[-10,-20,-20],[10,20,20])
    path=np.array([[2.,0,0],[4.,0,0]])
    assert validator.validate(path,path[0],path[-1])['valid']
    assert validator.validate(path,[3.,0,0],path[-1])['reason']=='start_error'
    assert validator.validate(path,path[0],[5.,0,0])['reason']=='goal_error'
    path[0,0]=np.nan
    assert not validator.validate(path,[2.,0,0],[4.,0,0])['valid']


def test_covariance_ply_roundtrip(tmp_path):
    from gmmapro.navigation.ompl_common import gaussian_ply
    from plyfile import PlyData
    from scipy.spatial.transform import Rotation
    v=Rotation.from_rotvec([.4,.2,-.3]).as_matrix()
    cov=v@np.diag([.002,.03,.4])@v.T
    path=tmp_path/'test.ply';gaussian_ply(np.ones((1,3)),cov[None],path)
    d=PlyData.read(str(path))['vertex']
    quat=np.array([d['rot_'+str(i)][0] for i in [1,2,3,0]])
    rot=Rotation.from_quat(quat).as_matrix()
    scales=np.exp([d['scale_'+str(i)][0] for i in range(3)])
    np.testing.assert_allclose(rot@np.diag(scales**2)@rot.T,cov,atol=1e-6)
