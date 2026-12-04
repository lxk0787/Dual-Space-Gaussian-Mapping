import numpy as np
import pytest
from scipy.sparse import csr_matrix
from gmmapro.core.causal_exclusion import CausalExclusion
from gmmapro.core.object_responsibility import ObjectQuery


def test_exclusion_preserves_uncertainty_without_cross_object_leakage():
    query=ObjectQuery(np.array([2,3,4]),csr_matrix([[.2,.7,.1],[.2,.7,.1],[0,0,0]]),np.array([0,0,1]))
    rule=CausalExclusion([2,0],{2:{1,2},3:{2,3},4:{5}})
    result=rule.apply(query,[0,1,-1])
    np.testing.assert_allclose(result.probabilities.toarray(),[[.2,0,.1],[0,0,0],[0,0,0]])
    np.testing.assert_allclose(result.unknown,[.7,1,1])
    assert result.labels().tolist()==[2,0,0]
    assert query.labels().tolist()==[3,3,0]  # input untouched


def test_unobserved_entity_pair_is_not_invented_cannot_link():
    query=ObjectQuery(np.array([2,3]),csr_matrix([[.2,.8]]),np.zeros(1))
    assert CausalExclusion([2],{2:{1},3:{2}}).apply(query,[0]).labels().tolist()==[3]
    with pytest.raises(ValueError,match='owner index'):
        CausalExclusion([2],{}).apply(query,[1])
