import numpy as np
import pytest

from gmmapro.outdoor import GaussianSemanticConfig, GaussianSemanticMap, SemanticPrediction
from test_outdoor_semantic_map import FakeNativeMap, frame


def mapper(policy='complete_geometry', stride=1):
    return GaussianSemanticMap(FakeNativeMap(), GaussianSemanticConfig(
        semantic_stride=stride, candidate_components=1, support_sigma=3,
        entity_evidence_cache_policy=policy))


def entities():
    return np.tile(np.array([7,7,8,8],np.uint16),(4,1))


def snapshot(m,f,e):
    weights,occupied=m.component_entity_evidence(f,e)
    spatial=m.component_entity_spatial_evidence(f,e)
    return (weights,occupied), [(x.component_id,x.entity_id,x.points_world) for x in spatial]


def test_complete_geometry_entity_support_is_independent_of_semantic_mask_and_stride():
    e=entities();f=frame();outputs=[]
    for stride in (1,2):
        for labels in (np.ones((4,4),np.uint16),(e==7).astype(np.uint16),np.zeros((4,4),np.uint16)):
            m=mapper(stride=stride);m.integrate(f,SemanticPrediction(labels,np.ones((4,4))))
            before=m.native_map.query_calls;outputs.append(snapshot(m,f,e))
            assert m.native_map.query_calls==before+1  # both identity consumers share one query
            assert m._entity_geometry_cache_hits==1
            assert [x.entity_id for x in outputs[-1][0][0]]==[7,8]
            assert outputs[-1][0][1]==(10,)  # never free ID 99
    for out in outputs[1:]:
        assert out[0]==outputs[0][0]
        for x,y in zip(out[1],outputs[0][1]):
            assert x[:2]==y[:2];np.testing.assert_array_equal(x[2],y[2])


def test_legacy_negative_control_reproduces_semantic_subset_dependency():
    # Retain the historical frozen condition; this is a documented defect,
    # not desired behavior or evidence of full-scenario quality improvement.
    e=entities();m=mapper('legacy_semantic_subset');f=frame()
    m.integrate(f,SemanticPrediction((e==7).astype(np.uint16),np.ones((4,4))))
    assert [x.entity_id for x in m.component_entity_evidence(f,e)[0]]==[7]


def test_geometry_cache_content_and_lineage_invalidation():
    e=entities();m=mapper();f=frame();labels=np.ones((4,4),np.uint16)
    m.integrate(f,SemanticPrediction(labels,np.ones((4,4))))
    snapshot(m,f,e);queries=m.native_map.query_calls
    e[0,0]=9
    assert 9 in [x.entity_id for x in snapshot(m,f,e)[0][0]]
    assert m.native_map.query_calls==queries+1
    f.depth_m[0,0]=np.nan
    assert 9 not in [x.entity_id for x in snapshot(m,f,e)[0][0]]
    assert m.native_map.query_calls==queries+2
    m.native_map.components[0]=dict(m.native_map.components[0],component_id=20)
    m.native_map.events.append(dict(kind='occupied',op='fuse',result_id=20,sources=({'component_id':10},)))
    m._consume_lineage()
    assert snapshot(m,f,e)[0][1]==(20,)
    assert all(not a.flags.writeable for a in m._entity_geometry_cache[1])
    m.native_map.components=[]
    m.native_map.events.append(dict(kind='occupied',op='remove',result_id=0,sources=({'component_id':20},)))
    m._consume_lineage()
    assert snapshot(m,f,e)==(((),()),[])


def test_geometry_cache_rejects_free_candidates_and_accounts_transient_bytes():
    m=mapper();f=frame();e=entities()
    m.native_map.components += m.native_map.free  # defend against an adapter mistake
    _,occupied=m.component_entity_evidence(f,e)
    assert occupied==(10,)
    assert m.memory_bytes()['entity_geometry_transient_cache']==16*(3*8+8+8+8)
    with pytest.raises(ValueError,match='entity evidence cache'):
        GaussianSemanticConfig(entity_evidence_cache_policy='anything')
