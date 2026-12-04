from dataclasses import replace
import numpy as np
import pytest
from gmmapro.outdoor.surface_sampling import centered_tangent_offsets
from gmmapro.outdoor.semantic_map import GaussianSemanticConfig,GaussianSemanticMap
from test_outdoor_semantic_map import FakeNativeMap


def test_old_even_short_axis_erases_long_axis_and_centered_grid_repairs_it():
    component=dict(mean=np.zeros(3),covariance=np.diag([25.,.0001,1e-8]),component_id=10,is_free=False)
    cfg=GaussianSemanticConfig(surface_max_samples_per_mode=25,surface_sample_spacing_m=.5)
    legacy=GaussianSemanticMap(FakeNativeMap(),cfg)._sample_native_component(component)
    # Native 2sigma major extent is +/-10m, but every surviving old point is x=0.
    assert np.max(np.abs(legacy[:,0]))==0
    new=GaussianSemanticMap(FakeNativeMap(),replace(cfg,surface_sampling_lattice='centered_anisotropic'))._sample_native_component(component)
    assert len(new)<=25 and np.max(new[:,0])==10 and np.min(new[:,0])==-10
    assert np.any(np.all(new==0,axis=1))
    assert np.linalg.matrix_rank(new)<=2


@pytest.mark.parametrize('budget',[1,2,3,9,25,49])
def test_budget_degenerate_ellipse_center_support_and_determinism(budget):
    rng=np.random.RandomState(23)
    for radii in [np.zeros(2),np.array([10.,0.]),np.array([.1,.1]),*rng.uniform(.01,30,(15,2))]:
        points=centered_tangent_offsets(radii,.5,budget)
        assert 1<=len(points)<=budget
        assert np.sum(np.all(points==0,axis=1))==1
        norm=np.divide(points,radii,out=np.zeros_like(points),where=radii>0)
        assert np.all(np.sum(norm*norm,axis=1)<=1+1e-12)
        np.testing.assert_array_equal(points,centered_tangent_offsets(radii,.5,budget))


def test_sampling_rejects_invalid_scales_and_is_opt_in():
    assert GaussianSemanticConfig().surface_sampling_lattice=='legacy_capped_grid'
    with pytest.raises(ValueError):GaussianSemanticConfig(surface_sampling_lattice='other')
    for radii,spacing,budget in [([-1.,1.],.5,25),([1.,np.nan],.5,25),([1.,1.],0,25),([1.,1.],.5,2.5)]:
        with pytest.raises(ValueError):centered_tangent_offsets(radii,spacing,budget)
