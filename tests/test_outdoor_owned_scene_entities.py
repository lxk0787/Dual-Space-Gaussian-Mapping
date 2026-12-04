from dataclasses import replace
import numpy as np
import pytest
from gmmapro.outdoor.owned_scene_entities import OwnedSupport,OwnedSceneEntityMap
from gmmapro.outdoor.scene_entities import SceneEntityTracker
from gmmapro.outdoor.instance_tracks import OutdoorTrackConfig
from gmmapro.outdoor.parallel_entities import ParallelEntityConfig
from gmmapro.outdoor.semantic_map import GaussianSemanticMap,GaussianSemanticConfig,depth_to_world
from gmmapro.outdoor.ellipsoid_instances import OnlineEllipsoidInstanceGraph
from gmmapro.outdoor.object_language_bank import TrackLanguageBank
from test_outdoor_semantic_map import FakeNativeMap,frame
from test_outdoor_parallel_entities import FakeEncoder


def test_coreset_preserves_owner_ids_and_multiview_gate():
    s=OwnedSupport(.01,8)
    xyz=np.array([[0,0,1],[.1,0,1],[.2,0,1],[1,0,1],[1.1,0,1],[1.2,0,1]],np.float32)
    s.update(0,xyz,[1,1,1,3,3,3])
    assert not len(s.support()[0])
    s.update(1,xyz,[1,1,1,3,3,3])
    points,ids=s.support()
    assert np.all(points[ids==1,0]<.5) and np.all(points[ids==3,0]>.5)
    with pytest.raises(ValueError):s.update(1,xyz,[1]*6)


def test_full_parent_tracks_hole_but_owned_decode_support_does_not_fill_it():
    cfg=OutdoorTrackConfig(coreset_voxel_m=.001)
    geometry=GaussianSemanticMap(FakeNativeMap(),GaussianSemanticConfig(
        geometry_bounds_from_depth=True,entity_evidence_cache_policy='complete_geometry',semantic_stride=1))
    backend=OwnedSceneEntityMap(geometry,SceneEntityTracker(cfg),OnlineEllipsoidInstanceGraph(),
        TrackLanguageBank(minimum_observations=1),FakeEncoder(),ParallelEntityConfig(language_stride=1))
    masks=np.ones((2,4,4),bool);masks[1]=False;masks[1,1:3,1:3]=True
    f=frame()
    for i in range(2):backend.integrate(replace(f,frame_id=i),masks,i)
    records=backend.tracker.spatial_records()
    assert len(records[3]['points'])==16  # full outer proposal retained for tracking
    support,ids=backend.published_support()
    assert np.sum(ids==3)==12 and np.sum(ids==1)==4
    center=depth_to_world(f)[1:3,1:3].reshape(-1,3)
    assert not any(np.array_equal(a,b) for a in support[ids==3] for b in center)
    assert geometry._evidence=={} and 99 not in backend.graph._positive


def test_context_support_remains_semantic_only():
    s=OwnedSupport()
    xyz=np.array([[0,0,1],[.3,0,1],[0,.3,1]])
    for i in range(2):s.update(i,xyz,[2]*3)
    assert set(s.support()[1])=={2}
    assert not np.any(np.where(s.support()[1]%2,s.support()[1],0))
