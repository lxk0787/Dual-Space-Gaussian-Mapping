import numpy as np
from gmmapro.navigation.free_grid_seed import inscribed_grid_spheres,FreeGridSeed


def test_free_spheres_do_not_cross_blocked_cells_or_bounds():
    shape=(18,19,20);cell=np.array([.1,.2,.3])
    grid=np.stack(np.meshgrid(*[np.arange(n) for n in shape],indexing='ij'),axis=-1)*cell+cell/2
    blocked=np.zeros(shape,bool);blocked[8:10,5:14,2:17]=True
    centers,radii=inscribed_grid_spheres(blocked,grid,cell,stride=2,limit=50)
    a,b=inscribed_grid_spheres(blocked,grid,cell,stride=2,limit=50)
    np.testing.assert_array_equal(a,centers);np.testing.assert_array_equal(b,radii)
    occupied=grid[blocked]
    for c,r in zip(centers,radii):
        separation=np.maximum(np.abs(occupied-c)-cell/2,0)
        assert np.linalg.norm(separation,axis=1).min()>r
        assert np.minimum(c,np.array(shape)*cell-c).min()>r


def test_seed_path_preserves_official_float32_interface():
    import torch
    from types import SimpleNamespace
    shape=(18,18,18);cell=torch.tensor([.1,.1,.1])
    grid=torch.stack(torch.meshgrid(*[torch.arange(n) for n in shape],indexing='ij'),dim=-1)*cell+cell/2
    def fallback(a,b):raise AssertionError('test endpoints must have sphere coverage')
    voxel=SimpleNamespace(non_navigable_grid=torch.zeros(shape,dtype=torch.bool),grid_centers=grid,
        cell_sizes=cell,create_path=fallback,get_indices=lambda p:torch.floor(p/cell).to(torch.int64))
    seed=FreeGridSeed(voxel);a=torch.tensor([.35,.35,.35]);b=torch.tensor([.45,.35,.35])
    path=seed(a,b)
    assert path.dtype==np.float32 and seed.hits==1
    np.testing.assert_allclose(path[0],a,atol=1e-6)
