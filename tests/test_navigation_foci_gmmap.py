from pathlib import Path
import numpy as np
import pytest
from gmmapro.navigation.foci_gmmap import adapted_solver_source, fit_controls, smooth_outside


def test_free_penalty_is_nonnegative_and_cannot_cancel_occupied():
    q=np.linspace(0,100,1000);v=smooth_outside(q)
    assert (v>=0).all() and (np.diff(v)>0).all()
    assert smooth_outside(.1)<smooth_outside(2.)


def test_free_penalty_chain_derivative_matches_difference():
    x=np.array([1.,.4,-.2]);A=np.diag([2.,1.,3.]);q=x@A@x;z=q-1
    analytic=.5*(1+z/np.sqrt(z*z+1e-6))*2*A@x
    numeric=np.array([(smooth_outside((x+e)@A@(x+e))-smooth_outside((x-e)@A@(x-e)))/(2e-6)
                      for e in np.eye(3)*1e-6])
    np.testing.assert_allclose(analytic,numeric,rtol=1e-6)


def test_endpoint_constrained_seed_fit_is_deterministic():
    rng=np.random.default_rng(7);basis=rng.random((40,10));basis/=basis.sum(1,keepdims=True)
    path=np.array([[0.,0,0],[1.,2.,1.],[4.,3.,2.]])
    a=fit_controls(path,basis);b=fit_controls(path,basis)
    np.testing.assert_allclose((basis@a)[[0,-1]],path[[0,-1]],atol=1e-9)
    np.testing.assert_array_equal(a,b)


def test_common_adaptation_preserves_official_overlap_and_derivative_bounds():
    p=Path('/data/external/navigation_references/foci/foci/optim/solvers.py')
    if not p.exists():pytest.skip('pinned FOCI unavailable')
    s=adapted_solver_source(p.read_text())
    compile(s,'adapter','exec')
    assert 'curve[-1,:].T-end_pos' in s and 'ma27' not in s
    assert 'ConvolutionFunctorWarp(' in s and 'for hull in acc_hulls:' in s
    assert 'FREE_WEIGHT * .5*' in s
    with pytest.raises(ValueError):adapted_solver_source('different upstream')
