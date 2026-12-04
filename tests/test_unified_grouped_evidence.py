import numpy as np
import pytest
from scipy.sparse import csr_matrix
from gmmapro.core.object_responsibility import ObjectQuery, grouped_object_mass
from gmmapro.outdoor.ellipsoid_instances import merge_instance_cores_by_entity_evidence as merge


def test_ambiguous_pixel_majority_cannot_become_certain_core_merge():
    query=ObjectQuery(np.array([1,2]),csr_matrix(np.tile([.51,.49],(20,1))),np.zeros(20))
    cores=np.repeat([10,20],10);labels=np.ones(20,int)
    # Argmax throws away ambiguity and turns 51% support into 100% purity.
    assert len(np.unique(merge(cores,labels,query.labels())))==1
    soft=grouped_object_mass(query,cores)
    np.testing.assert_array_equal(merge(cores,labels,query.labels(),core_entity_mass=soft),cores)
    np.testing.assert_allclose(list(soft[10].values()),[5.1,4.9])


def test_one_hot_group_mass_is_exact_hard_vote_control():
    cores=np.repeat([10,20],10);labels=np.ones(20,int);ids=np.ones(20,int)
    query=ObjectQuery(np.array([1]),csr_matrix(np.ones((20,1))),np.zeros(20))
    np.testing.assert_array_equal(merge(cores,labels,ids),
        merge(cores,labels,ids,core_entity_mass=grouped_object_mass(query,cores)))


def test_unknown_mass_not_promoted_to_unit_support():
    query=ObjectQuery(np.array([1]),csr_matrix(np.full((20,1),.01)),np.full(20,.99))
    cores=np.repeat([10,20],10)
    np.testing.assert_array_equal(merge(cores,np.ones(20,int),query.labels(),
        core_entity_mass=grouped_object_mass(query,cores)),cores)
    with pytest.raises(ValueError,match='duplicates physical mass'):
        merge(cores,np.ones(20,int),query.labels(),core_entity_mass={10:{1:11.}})
    with pytest.raises(ValueError,match='aligned nonnegative'):
        grouped_object_mass(query,[-1]*20)
