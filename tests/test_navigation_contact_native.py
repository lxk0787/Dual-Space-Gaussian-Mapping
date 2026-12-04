import numpy as np
import pytest
from gmmapro.navigation.contact_native import load_contact
from gmmapro.navigation.ellipsoid_constraints import optimized_contact


def test_contact_values_and_decisions_near_common_margin():
    native=load_contact();rng=np.random.default_rng(2910)
    for i in range(160):
        x=rng.normal(size=(3,3));y=rng.normal(size=(3,3));a=x@x.T+.002*np.eye(3);b=y@y.T+.002*np.eye(3)
        d=rng.normal(size=3);ref=optimized_contact(d,a,b)
        d*=np.sqrt((1+1e-8+[-1e-7,1e-7][i%2])/ref['value'])
        ref=optimized_contact(d,a,b);new=native(d,a,b)
        assert new['value']==pytest.approx(ref['value'],rel=2e-10,abs=2e-11)
        assert (new['value']>1+1e-8)==(ref['value']>1+1e-8)
        np.testing.assert_allclose(new['translation_gradient'],ref['translation_gradient'],rtol=2e-6,atol=2e-8)


def test_native_sphere_and_invalid_inputs():
    f=load_contact();a=np.eye(3)*.23**2;b=np.eye(3)*.7**2;d=np.array([1.,.3,.2])
    assert f(d,a,b)['value']==pytest.approx(d@d/(.23+.7)**2,rel=1e-12)
    with pytest.raises(ValueError):f(d,-a,b)
    with pytest.raises(ValueError):f(d[:2],a,b)
