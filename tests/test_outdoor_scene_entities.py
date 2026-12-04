from dataclasses import replace
import numpy as np
import pytest
from gmmapro.outdoor.scene_entities import (SceneEntityConfig, SceneEntityTracker,
    SceneEntityMap, overlapping_regions, _QueryBank)
from gmmapro.outdoor.parallel_entities import ParallelEntityConfig
from gmmapro.outdoor.instance_tracks import OutdoorTrackConfig, OutdoorTrackObservation
from gmmapro.outdoor.object_language_bank import TrackLanguageBank, TrackLanguageObservation
from gmmapro.outdoor.semantic_map import GaussianSemanticMap, GaussianSemanticConfig
from gmmapro.outdoor.ellipsoid_instances import OnlineEllipsoidInstanceGraph
from test_outdoor_parallel_entities import FakeEncoder
from test_outdoor_semantic_map import FakeNativeMap, frame


def points(x=0):
    return np.array([[x,0,1],[x+.3,0,1],[x,.3,1]],np.float32)


def test_overlap_preserved_but_residual_is_disjoint_and_no_invalid_birth():
    masks=np.zeros((2,8,8),bool)
    masks[0,:6,:6]=True; masks[1,2:4,2:4]=True
    regions,sources=overlapping_regions(masks,np.ones((8,8)),ParallelEntityConfig(residual_patch_pixels=4))
    assert sources[:2]==['proposal','proposal']
    assert np.count_nonzero(regions[0]&regions[1])==4
    assert not np.any(regions[2:] & regions[:2].any(axis=0))
    assert regions.any(axis=0).all()
    assert not len(overlapping_regions(masks,np.zeros((8,8)),ParallelEntityConfig())[0])


def test_context_and_proposal_cannot_share_identity_or_merge():
    t=SceneEntityTracker(OutdoorTrackConfig())
    t.sources={1:'proposal',2:'residual_patch'}
    for f in range(2):
        assignments=t.update(f,[OutdoorTrackObservation(i,points()) for i in (1,2)],None)
    assert [a.track_id for a in assignments]==[1,2]
    _,ids,stats=t.support()
    assert set(ids)=={1,2}
    assert [r['role'] for r in stats['records']]==['proposal','context']


def replay_reid(feature=(1.,0.), displacement=0):
    t=SceneEntityTracker(OutdoorTrackConfig(maximum_missed_frames=1))
    bank=TrackLanguageBank(minimum_observations=1)
    t.sources={1:'proposal'}
    for f in (0,1,5,6,7):
        a=t.update(f,[OutdoorTrackObservation(1,points(displacement if f>=5 else 0))],None)[0]
        bank.update_frame(f,[TrackLanguageObservation(a.track_id,np.array(feature if f>=5 else (1.,0.)))])
        t.reconcile(bank,f)
        if f==6: assert not t.aliases  # only first multi-view confirmation
    return t,bank


def test_reappearance_requires_geometry_visual_and_independent_confirmations():
    t,bank=replay_reid()
    assert t.aliases=={3:1} and t.statistics()['merges']==1
    assert [r['track_id'] for r in _QueryBank(bank,t).records(stable_only=False)]==[1]
    assert len(bank.records())==2  # additive moments retained for rollback
    assert not replay_reid(feature=(0.,1.))[0].aliases
    assert not replay_reid(displacement=2.)[0].aliases
    t2,_=replay_reid()
    assert t.state()==t2.state()


def test_same_frame_cannot_link_and_transitive_bridge_rejected():
    t=SceneEntityTracker(OutdoorTrackConfig())
    bank=TrackLanguageBank(minimum_observations=1)
    t.sources={1:'proposal',2:'proposal'}
    for f in range(5):
        aa=t.update(f,[OutdoorTrackObservation(i,points()) for i in (1,2)],None)
        bank.update_frame(f,[TrackLanguageObservation(a.track_id,np.array([1.,0.])) for a in aa])
        t.reconcile(bank,f)
    assert not t.aliases
    # A later co-visible fragment invalidates the complete transitive group.
    t.aliases={3:1,5:3}
    records={1:dict(first=0,last=2),3:dict(first=4,last=8),5:dict(first=7,last=10)}
    t._invalidate_conflicts(records,10)
    assert not t.aliases and t.statistics()['rollbacks']==2


def test_reversible_query_uses_additive_moments_not_average_of_unit_vectors():
    bank=TrackLanguageBank(minimum_observations=1)
    bank.update_frame(0,[TrackLanguageObservation(1,np.array([1.,0.]))])
    bank.update_frame(1,[TrackLanguageObservation(1,np.array([0.,1.]))])
    bank.update_frame(2,[TrackLanguageObservation(3,np.array([1.,0.]))])
    t=SceneEntityTracker(OutdoorTrackConfig());t.aliases={3:1}
    q=_QueryBank(bank,t).records(stable_only=False)
    np.testing.assert_allclose(q[0]['prototype'],np.array([2.,1.])/np.sqrt(5),atol=1e-7)
    t.aliases.clear()
    assert len(_QueryBank(bank,t).records(stable_only=False))==2


def test_context_has_semantics_not_instance_and_vocabulary_never_changes_map():
    geometry=GaussianSemanticMap(FakeNativeMap(),GaussianSemanticConfig(
        geometry_bounds_from_depth=True,entity_evidence_cache_policy='complete_geometry',semantic_stride=1))
    backend=SceneEntityMap(geometry,SceneEntityTracker(OutdoorTrackConfig()),OnlineEllipsoidInstanceGraph(),
        TrackLanguageBank(minimum_observations=2),FakeEncoder(),ParallelEntityConfig(language_stride=1))
    for i in range(3):
        backend.integrate(replace(frame(),frame_id=i),np.empty((0,4,4),bool),i)
    surface,_=backend.identity_surface()
    assert surface['entity_ids'].any() and not surface['instance_ids'].any()
    a=backend.query_surface(surface,np.eye(2),[1,2])
    b=backend.query_surface(surface,np.eye(2),[8,7])
    assert a['labels'].any() and b['labels'].any()
    np.testing.assert_array_equal(a['xyz'],b['xyz'])
    np.testing.assert_array_equal(a['instance_ids'],b['instance_ids'])
    assert geometry._evidence=={} and 99 not in backend.graph._positive
    with pytest.raises(ValueError,match='GT'):
        backend.integrate(frame(np.ones((4,4))),np.empty((0,4,4),bool),4)


@pytest.mark.parametrize('kwargs',[dict(reid_radius_m=float('nan')),dict(reid_minimum_overlap=2),dict(reid_confirmations=0)])
def test_configuration_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError): SceneEntityConfig(**kwargs)
