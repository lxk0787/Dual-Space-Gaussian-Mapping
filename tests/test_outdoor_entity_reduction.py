import numpy as np
import pytest

from gmmapro.outdoor.entity_reduction import entity_component_sums


def reference(e, c, w):
    result=[]
    for eid in sorted(np.unique(e)):
        keep=(e==eid)&(c>0)
        if not np.any(keep):continue
        ids,inverse=np.unique(c[keep],return_inverse=True)
        sums=np.zeros(len(ids),np.float64)
        np.add.at(sums,inverse,w[keep])
        result.append((int(eid),ids,sums))
    return tuple(result)


@pytest.mark.parametrize("n", [0,1,100,300000])
def test_single_sort_is_bitwise_reference_on_adversarial_weights_and_large_ids(n):
    rng=np.random.RandomState(8)
    e=rng.randint(1,101,n)
    c=rng.randint(0,1200,n).astype(np.uint64)
    c[c>0]+=np.uint64(2**63)
    w=np.power(10.,rng.uniform(-16,16,n))
    actual=entity_component_sums(e,c,w);expected=reference(e,c,w)
    assert len(actual)==len(expected)
    for a,b in zip(actual,expected):
        assert a[0]==b[0]
        np.testing.assert_array_equal(a[1],b[1])
        np.testing.assert_array_equal(a[2],b[2])


def test_zero_mass_pairs_and_shape_errors():
    result=entity_component_sums(np.array([1,2]),np.array([0,9]),np.zeros(2))
    assert len(result)==1 and result[0][0]==2 and result[0][2][0]==0
    with pytest.raises(ValueError):entity_component_sums(np.ones((2,1)),np.ones(2),np.ones(2))
