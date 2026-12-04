import numpy as np
import pytest
from gmmapro.navigation.paper_task_contract import exact_grid_endpoints, adapt_foci_solver, adapt_foci_planner
from gmmapro.navigation.native_free_seed import GridSegmentCheck


def test_exact_endpoints_are_not_snapped():
    check=GridSegmentCheck(np.zeros((4,4,4),bool),np.ones(3)*.5,np.ones(3))
    a=np.array([.2,.3,.4]);b=np.array([2.3,2.1,2.2])
    p=exact_grid_endpoints([[.5,.5,.5],[2.5,2.5,2.5]],a,b,check)
    np.testing.assert_array_equal(p[0],a);np.testing.assert_array_equal(p[-1],b)


def test_endpoint_cannot_teleport_through_blocked_voxel():
    field=np.zeros((5,5,5),bool);field[1,:,:]=True
    check=GridSegmentCheck(field,np.ones(3)*.5,np.ones(3))
    with pytest.raises(ValueError,match='connector'):
        exact_grid_endpoints([[2.5,.5,.5],[3.5,.5,.5]],[.5,.5,.5],[4.5,.5,.5],check)


def test_foci_constraints_linear_not_singular_squared_zero():
    s=adapt_foci_solver('    # start start pose contraint\nold\n    # Position constraints\ntail')
    assert 'curve[-1,:3].T-end_pos[:3]' in s
    assert 'np.zeros(6)' in s and '** 2' not in s
    p=adapt_foci_planner('self.ubg[-1] = astar_length * 1.0\nnum_samples=num_samples, z_range=BENCH_BOUNDS[2]')
    assert 'self.ubg[-1] =' not in p
    assert 'x_range=BENCH_BOUNDS[0]' in p


def test_free_segment_must_share_one_ellipsoid():
    from gmmapro.navigation.paper_task_contract import SplatSeedContract
    from scipy.spatial import cKDTree
    helper=object.__new__(SplatSeedContract)
    helper.means=np.array([[0.,0.,0.],[4.,0.,0.]])
    helper.inverse=np.repeat(np.eye(3)[None],2,axis=0)
    helper.radius=1.;helper.tree=cKDTree(helper.means)
    assert helper.supported(np.array([-.5,0,0]),np.array([.5,0,0]))
    assert not helper.supported(np.array([0.,0,0]),np.array([4.,0,0]))


def test_voxel_rejects_unrecorded_intrinsics_at_new_resolution():
    from gmmapro.navigation.paired_navigation import VoxelOccupancy
    with pytest.raises(ValueError,match='intrinsics'):
        VoxelOccupancy.from_depth(np.zeros((1,120,160)),np.eye(4)[None],np.zeros(3),np.ones(3),4)
    m=VoxelOccupancy.from_depth(np.zeros((1,120,160)),np.eye(4)[None],np.zeros(3),np.ones(3),4,
        dict(fx=80,fy=80,cx=79.5,cy=59.5))
    assert np.all(m.logodds==0)


def test_splat_contract_preserves_upstream_tensor_dtype():
    torch=pytest.importorskip('torch')
    from gmmapro.navigation.paper_task_contract import SplatSeedContract
    class Voxel:
        cell_sizes=torch.ones(3)
        grid_centers=torch.tensor(np.stack(np.meshgrid(*([np.arange(4)+.5]*3),indexing='ij'),-1),dtype=torch.float32)
        non_navigable_grid=torch.zeros((4,4,4),dtype=torch.bool)
        def create_path(self,a,b):return np.array([[.5,.5,.5],[2.5,2.5,2.5]],np.float32)
    helper=SplatSeedContract(Voxel())
    path=helper(torch.tensor([.2,.3,.4]),torch.tensor([2.1,2.2,2.3]))
    assert path.dtype==np.float32


def test_splat_qp_corridor_enforces_workspace_not_just_grid():
    torch=pytest.importorskip('torch')
    from gmmapro.navigation.paper_task_contract import install_splat_workspace
    class Planner:
        def get_polytope_from_outputs(self,d):return torch.zeros((0,3)),torch.zeros(0)
    p=Planner();install_splat_workspace(p,np.zeros(3),np.array([1.,2.,3.]))
    a,b=p.get_polytope_from_outputs(None)
    assert torch.all(a@torch.tensor([.5,1.,2.])<=b)
    assert not torch.all(a@torch.tensor([1.1,1.,2.])<=b)
    assert not torch.all(a@torch.tensor([.5,-.1,2.])<=b)
