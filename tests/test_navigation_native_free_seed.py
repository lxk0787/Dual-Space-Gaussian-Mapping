import numpy as np
import pytest
from gmmapro.navigation.native_free_seed import GridSegmentCheck,NativeFreeSeed


def test_closed_voxel_intersection_not_sparse_point_sampling():
    blocked=np.zeros((10,10,10),bool);blocked[5,5,5]=True
    c=GridSegmentCheck(blocked,np.zeros(3),np.ones(3))
    assert not c([0,5,5],[9,5,5])
    assert not c([0,4.5,5],[9,4.5,5]) # tangent contact rejected
    assert c([0,4.49,5],[9,4.49,5])
    assert not c([5,5,5],[5,5,5])
    assert not c([-1,0,0],[0,0,0])
    assert not c([np.nan,0,0],[0,0,0])


def test_native_free_cannot_overrule_official_occupied_wall():
    torch=pytest.importorskip('torch')
    class Voxel:
        def __init__(self):
            self.grid_centers=torch.tensor(np.stack(np.meshgrid(*([np.arange(10)*.02]*3),indexing='ij'),-1),dtype=torch.float32)
            self.non_navigable_grid=torch.zeros((10,10,10),dtype=torch.bool)
            self.non_navigable_grid[5,:,:]=True
            self.cell_sizes=torch.tensor([.02]*3);self.calls=0
        def get_indices(self,p):return torch.round(p/self.cell_sizes).long()
        def create_path(self,a,b):self.calls+=1;return None # official says disconnected
    for _ in range(2):
        v=Voxel();seed=NativeFreeSeed(v,np.array([[.02,.08,.08],[.16,.08,.08]]),np.tile(np.eye(3)*.001,(2,1,1)))
        assert seed(torch.tensor([.02,.08,.08]),torch.tensor([.16,.08,.08])) is None
        assert seed.hits==0 and seed.fallbacks==1 and v.calls==1


def test_empty_native_geometry_falls_back_to_original():
    torch=pytest.importorskip('torch')
    class Voxel:
        grid_centers=torch.zeros((1,1,1,3));non_navigable_grid=torch.zeros((1,1,1),dtype=torch.bool)
        cell_sizes=torch.ones(3)
        def get_indices(self,p):return torch.zeros(3,dtype=torch.long)
        def create_path(self,a,b):return 'official'
    seed=NativeFreeSeed(Voxel(),np.empty((0,3)),np.empty((0,3,3)))
    assert seed(torch.zeros(3),torch.zeros(3))=='official'
