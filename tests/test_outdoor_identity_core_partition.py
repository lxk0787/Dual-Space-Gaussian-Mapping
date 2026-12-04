from dataclasses import replace
import numpy as np
import pytest

from gmmapro.outdoor.identity_core_partition import (
    IdentityCorePartitionConfig,partition_identity_cores,decode_identity_cores)
from gmmapro.outdoor.ellipsoid_instances import merge_instance_cores_by_entity_evidence


def data():
    x=np.linspace(0,10,41)
    p=np.column_stack([x,np.zeros((len(x),2))])
    c=np.ones(len(x),np.int64);s=c*10
    e=np.where(x<2,7,np.where(x>8,9,0))
    g=np.arange(len(x),dtype=np.uint64)+2**63
    return p,c,s,e,g


def run(values=None,config=None):
    return partition_identity_cores(*(data() if values is None else values),radius_by_label={10:1.},
        config=config or IdentityCorePartitionConfig(enabled=True))


def test_default_exact_legacy_and_no_input_mutation():
    p,c,s,e,g=data();copies=[a.copy() for a in (p,c,s,e,g)]
    old,diag=merge_instance_cores_by_entity_evidence(c,s,e,return_diagnostics=True)
    new,newdiag=decode_identity_cores(p,c,s,e,g,graph_mapping={},radius_by_label={10:1.})
    np.testing.assert_array_equal(new,old);assert newdiag==diag
    for a,b in zip((p,c,s,e,g),copies):np.testing.assert_array_equal(a,b)


def test_splits_two_seeds_but_never_expands_through_unsupported_gap():
    p,c,s,e,g=data();out,d=run()
    assert d['split_cores']==1 and d['children']==2
    assert len(np.unique(out[e==7]))==1 and len(np.unique(out[e==9]))==1
    assert out[0]!=out[-1]
    assert np.all(out[(p[:,0]>4)&(p[:,0]<6)]==1)


def test_component_votes_not_multiplied_by_sampling_density():
    values=data();out,d=run(values)
    # Repeat one component 100 times: independent component votes unchanged.
    dense=tuple(np.concatenate([v,np.repeat(v[:1],100,axis=0)]) for v in values)
    other,od=run(dense)
    np.testing.assert_array_equal(other[:len(out)],out)
    assert od['records'][0]['components']==d['records'][0]['components']


def test_ties_weak_competitors_and_zero_support_do_not_get_swallowed():
    p,c,s,e,g=data();p[20]=[5,0,0]
    out,_=partition_identity_cores(p,c,s,e,g,radius_by_label={10:10},
        config=IdentityCorePartitionConfig(enabled=True))
    assert out[20]==1
    e[20]=99
    out,_=run((p,c,s,e,g));assert out[20]==1
    g[0]=0
    with pytest.raises(ValueError,match='occupied'):run((p,c,s,e,g))


def test_determinism_sparse_modes_and_configuration_validation():
    first,_=run();second,_=run();np.testing.assert_array_equal(first,second)
    p,c,s,e,g=data();e[:]=7;e[-1]=9
    out,d=run((p,c,s,e,g));np.testing.assert_array_equal(out,c);assert not d['split_cores']
    with pytest.raises(ValueError):IdentityCorePartitionConfig(minimum_components=1)
    with pytest.raises(ValueError):IdentityCorePartitionConfig(relative_distance_margin=float('nan'))


def test_unlabeled_points_are_not_given_instances_and_semantics_unchanged():
    p,c,s,e,g=data();c[20]=0
    out,_=run((p,c,s,e,g));assert out[20]==0
    np.testing.assert_array_equal(s,np.full(len(s),10))


def test_conflicting_component_identity_rejected_instead_of_first_row_wins():
    p,c,s,e,g=data();g[-1]=g[0]
    with pytest.raises(ValueError,match='inconsistent'):run((p,c,s,e,g))


def test_frozen_candidate_presets_share_exact_partition_policy():
    import json
    from pathlib import Path
    from gmmapro.outdoor import load_extended_benchmark_json
    root=Path(__file__).parents[1]/'configs/benchmark'
    registered=json.loads((root/'outdoor_identity_core_partition_v1.json').read_text())['core_partition']
    for path in ('outdoor_unified_u11_identity_partition_v1.json','outdoor_unified_u12_sampling_partition_v1.json'):
        assert load_extended_benchmark_json(root/path)['evaluation']['online_instance_graph']['core_partition']==registered
