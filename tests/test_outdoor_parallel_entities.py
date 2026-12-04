from dataclasses import replace
import copy
import numpy as np
import pytest
from gmmapro.outdoor.semantic_map import GaussianSemanticMap, GaussianSemanticConfig, SemanticPrediction, GeometryView
from gmmapro.outdoor.parallel_entities import (ParallelEntityConfig, ParallelEntityMap,
    entity_regions, decode_local_entities, query_track_labels, reattach_observed_tracks)
from gmmapro.outdoor.instance_tracks import CausalOutdoorInstanceTracker, OutdoorTrackConfig
from gmmapro.outdoor.ellipsoid_instances import OnlineEllipsoidInstanceGraph, OnlineEllipsoidInstanceGraphConfig
from gmmapro.outdoor.object_language_bank import TrackLanguageBank, TrackLanguageObservation
from test_outdoor_semantic_map import FakeNativeMap, frame


def test_geometry_bounds_survive_no_language_and_non_camera_geometry():
    f = frame()
    shifted = np.eye(4, dtype=np.float32)
    shifted[0, 3] = 100
    f = replace(f, geometry_views=(GeometryView(f.depth_m, shifted, f.intrinsics),))
    pred = SemanticPrediction(np.zeros((4,4), np.uint16), np.zeros((4,4), np.float32))
    old = GaussianSemanticMap(FakeNativeMap(), GaussianSemanticConfig())
    old.integrate(f, pred)
    assert len(old.occupied_surface()[0]) == 0  # baseline remains opt-in
    new = GaussianSemanticMap(FakeNativeMap(), GaussianSemanticConfig(geometry_bounds_from_depth=True))
    new.integrate(f, pred)
    xyz, parents = new.occupied_surface()
    assert len(xyz) and set(parents) == {10}
    assert new._map_min[0] > 99 and new._map_max[0] > 100
    assert new._evidence == {} and 99 not in parents


def test_disjoint_small_mask_priority_residual_ground_and_invalid_depth():
    masks = np.ones((2,8,8), bool)
    masks[1] = False
    masks[1,2:4,2:4] = True
    regions, source = entity_regions(masks, np.ones((8,8)), ParallelEntityConfig(maximum_proposals=1, residual_patch_pixels=4))
    assert np.array_equal(regions[0], masks[1])
    assert np.all(regions.sum(axis=0) == 1) and source.count('residual_patch') == 4
    empty, _ = entity_regions(masks, np.zeros((8,8)))
    assert empty.shape == (0,8,8)


def test_big_parent_can_decode_two_objects_without_crossing_empty_gap():
    xyz = np.array([[-2.,0,0], [0,0,0], [2.,0,0]])
    parents = np.full(3, 2**63+15, np.uint64)
    rows = [(int(parents[0]), 1, .5), (int(parents[0]), 2, .5)]
    support = xyz[[0,2]]
    expected = [1,0,2]
    a = decode_local_entities(xyz, parents, rows, support, [1,2], .5)
    b = decode_local_entities(xyz, parents, rows[::-1], support, [1,2], .5)
    np.testing.assert_array_equal(a[0], expected)
    for x,y in zip(a,b): np.testing.assert_array_equal(x,y)
    assert not decode_local_entities(xyz, parents, [], support, [1,2], .5)[0].any()


def test_query_vocabulary_does_not_mutate_identity_language_or_geometry():
    bank = TrackLanguageBank(minimum_observations=1)
    bank.update_frame(0, [TrackLanguageObservation(7,np.array([1.,0.]))])
    before = copy.deepcopy(bank.records())
    assert query_track_labels(bank, np.eye(2), [4,9])[7][0] == 4
    assert query_track_labels(bank, np.eye(2), [10,2])[7][0] == 10
    for old,new in zip(before, bank.records()):
        np.testing.assert_array_equal(old['prototype'], new['prototype'])
    with pytest.raises(ValueError): query_track_labels(bank, np.zeros((2,2)), [1,2])


def test_spatial_hypotheses_do_not_annihilate_and_obey_rollback_free_allowlist():
    from gmmapro.outdoor.ellipsoid_instances import ComponentEntityEvidence
    graph = OnlineEllipsoidInstanceGraph()
    obs = [ComponentEntityEvidence(entity_id=i,component_weights=((10,1.),)) for i in (1,2)]
    for frame_id in (0,1): graph.update(frame_id, obs, occupied_component_ids=[10])
    assert graph.committed_support_rows([10],[1,2]) == []
    assert graph.spatial_support_rows([10],[1,2]) == [(10,1,.5),(10,2,.5)]
    assert graph.spatial_support_rows([99],[1,2]) == []
    graph.rollback(1)
    assert graph.spatial_support_rows([10],[1,2]) == []
    graph.update(2, obs, occupied_component_ids=[10])
    graph.migrate_lineage(20,[10])
    assert graph.spatial_support_rows([10,20],[1,2]) == [(20,1,.5),(20,2,.5)]
    graph.migrate_lineage(0,[20],removed=True)
    assert graph.spatial_support_rows([10,20],[1,2]) == []


class FakeEncoder:
    def encode_regions(self, rgb, masks):
        return np.tile([1.,0.], (len(masks),1)), np.arange(len(masks))


def test_online_backend_no_classes_no_free_evidence_and_repeat_determinism():
    def run():
        geometry = GaussianSemanticMap(FakeNativeMap(), GaussianSemanticConfig(
            geometry_bounds_from_depth=True, entity_evidence_cache_policy='complete_geometry', semantic_stride=1))
        backend = ParallelEntityMap(geometry, CausalOutdoorInstanceTracker(OutdoorTrackConfig()),
            OnlineEllipsoidInstanceGraph(OnlineEllipsoidInstanceGraphConfig()),
            TrackLanguageBank(minimum_observations=1), FakeEncoder(), ParallelEntityConfig(language_stride=1))
        for i in range(3):
            backend.integrate(replace(frame(), frame_id=i), np.ones((1,4,4), bool), i)
            observed,_=backend.observed_identity_surface()
            if i==0:assert not observed['instance_ids'].any()
            else:assert observed['instance_ids'].any()
        identity, _ = backend.identity_surface()
        a = backend.query_surface(identity, np.eye(2), [1,2])
        b = backend.query_surface(identity, np.eye(2), [4,7])
        np.testing.assert_array_equal(a['instance_ids'], b['instance_ids'])
        np.testing.assert_array_equal(a['xyz'], b['xyz'])
        assert geometry._evidence == {} and 99 not in backend.graph._positive
        assert np.any(a['instance_ids']) and set(a['labels']) <= {0,1}
        queried=backend.query_surface(observed,np.eye(2),[1,2],stable_language_only=False,supported_only=True)
        assert np.all(queried['labels']>0) and np.all(queried['instance_ids']>0)
        np.testing.assert_array_equal(observed['xyz'],geometry.occupied_surface()[0])
        with pytest.raises(ValueError, match='GT'): backend.integrate(frame(np.ones((4,4))), np.ones((1,4,4), bool), 4)
        return a
    for key, value in run().items(): np.testing.assert_array_equal(value, run()[key])


def test_text_free_region_features_equal_legacy_joint_pooling_without_reading_text():
    import torch
    from gmmapro.outdoor.native_local_clip import NativeNACLIPLocalEncoder
    class Encoder:
        def encode_image_to_feat_map(self, image):
            return torch.nn.functional.adaptive_avg_pool2d(image+0.1,(4,4))
    def make(text):
        enc = object.__new__(NativeNACLIPLocalEncoder)
        enc.encoder, enc.text, enc.device, enc.sliding = Encoder(), text, 'cpu', True
        return enc
    rgb = np.random.RandomState(0).randint(0,256,(230,260,3),dtype=np.uint8)
    masks = np.ones((2,230,260),bool)
    masks[1,:,:130] = False
    _, expected, indices = make(torch.eye(3)).encode_joint(rgb,masks)
    actual, actual_indices = make(None).encode_regions(rgb,masks)
    np.testing.assert_allclose(actual, expected.numpy(), atol=1e-7)
    np.testing.assert_array_equal(actual_indices, indices)


def test_reattachment_radius_ties_and_canonical_support_order():
    p=np.array([[0.,0,0],[.5,0,0],[5,0,0]])
    s=np.array([[0.,0,0],[0.,0,0],[1.,0,0]])
    a=reattach_observed_tracks(p,s,[7,3,9],radius=1.,chunk_size=1)
    b=reattach_observed_tracks(p,s[::-1],[9,3,7],radius=1.,chunk_size=2)
    np.testing.assert_array_equal(a[0],[3,3,0])
    for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
    assert not reattach_observed_tracks(p,np.empty((0,3)),[],1.)[0].any()


def test_one_valid_language_sample_is_queryable_without_claiming_stable_identity():
    bank=TrackLanguageBank(minimum_observations=2)
    bank.update_frame(0,[TrackLanguageObservation(1,np.array([1.,0.]))])
    assert query_track_labels(bank,np.eye(2),[2,3]) == {}
    assert query_track_labels(bank,np.eye(2),[2,3],stable_language_only=False)[1][0] == 2
    assert bank.statistics()['tracks_stable']==0  # no forged observation count


def test_kitti_instance_format_keeps_contiguous_ids_after_unknown_language_track():
    from gmmapro.evaluation.kitti360 import align_surface_instances_to_window
    points=np.array([[0,0,0],[2,0,0],[4,0,0]],np.float32)
    masks,rows=align_surface_instances_to_window(points,[1,2,3],[0,26,11],points,k=1,max_distance_m=.1)
    np.testing.assert_array_equal(masks,[0,1,2])
    assert [row['raw_instance_id'] for row in rows]==[2,3]
    assert [row['mask_id'] for row in rows]==[1,2]
    assert [row['label_id'] for row in rows]==[26,11]
