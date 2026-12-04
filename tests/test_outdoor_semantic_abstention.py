from dataclasses import replace

import numpy as np
import pytest

from gmmapro.outdoor.semantic_map import SemanticFrame, SemanticPrediction
from gmmapro.outdoor.semantic_abstention import RecentFineSupport
from gmmapro.outdoor.segmentation import CachedSemanticProvider


def frame(i=0, depth=10., shift=0.):
    pose = np.eye(4)
    pose[0, 3] = shift
    return SemanticFrame(i, np.zeros((3, 5, 3), np.uint8), np.full((3, 5), depth),
                         pose, np.array([[10., 0, 2], [0, 10., 1], [0, 0, 1]]))


def prediction(fine=False):
    labels = np.full((3, 5), 70, np.uint16)
    if fine:
        labels[1, 2] = 71
    return SemanticPrediction(labels, np.ones((3, 5), np.float32))


def test_abstain_preserves_identity_labels_and_appearance_confidence():
    memory = RecentFineSupport({71: [70]}, pixel_radius=0)
    first = memory.apply(frame(), prediction(True), fresh=True)
    assert not first.semantic_abstain.any()
    before = prediction()
    after = memory.apply(frame(1), before, fresh=False)
    assert after.labels is before.labels and after.confidence is before.confidence
    assert after.semantic_abstain.sum() == 1
    labels, weights = after.evidence(np.ones((3, 5), bool))
    assert labels[7, 0] == 70 and weights[7, 0] == 0
    assert weights.sum() == 14
    expired = memory.apply(frame(2), prediction(), fresh=False)
    assert not expired.semantic_abstain.any() and len(memory.xyz) == 0


@pytest.mark.parametrize('depth,shift', [(5., 0.), (15., 0.), (10., 100.), (0., 0.), (np.nan, 0.)])
def test_occlusion_missing_depth_and_out_of_view_do_not_abstain(depth, shift):
    memory = RecentFineSupport({71: [70]})
    memory.apply(frame(), prediction(True), fresh=True)
    assert not memory.apply(frame(1, depth, shift), prediction(), fresh=False).semantic_abstain.any()


def test_fresh_empty_evidence_clears_buffer_and_thing_labels_are_protected():
    memory = RecentFineSupport({71: [70]}, pixel_radius=0)
    memory.apply(frame(), prediction(True), fresh=True)
    p = prediction()
    p.labels[1, 2] = 10
    assert not memory.apply(frame(1), p, fresh=False).semantic_abstain.any()
    memory.apply(frame(2), prediction(), fresh=True)
    assert not memory.apply(frame(3), prediction(), fresh=False).semantic_abstain.any()
    assert memory.labels.size == 0


def test_reprojection_uses_current_pose_and_never_gt():
    memory = RecentFineSupport({71: [70]}, pixel_radius=0)
    memory.apply(frame(), prediction(True), fresh=True)
    current = replace(frame(1, shift=1.), ground_truth_labels=np.full((3, 5), 999))
    result = memory.apply(current, prediction(), fresh=False)
    assert result.semantic_abstain[1, 1] and result.semantic_abstain.sum() == 1
    with pytest.raises(ValueError, match='increasing'):
        memory.apply(current, prediction(), fresh=False)


def test_topk_abstention_and_cache_roundtrip(tmp_path):
    p = prediction()
    mask = np.zeros((3, 5), bool)
    mask[1, 2] = True
    p = replace(p, topk_labels=np.stack((p.labels, p.labels+1), -1),
                topk_confidence=np.ones((3, 5, 2)), semantic_abstain=mask)
    np.savez_compressed(tmp_path/'000000.npz', **p.cache_arrays())
    restored = CachedSemanticProvider(tmp_path, evidence_top_k=2).predict(frame())
    valid = np.ones((3, 5), bool)
    np.testing.assert_array_equal(restored.evidence(valid)[1], p.evidence(valid)[1])
    assert not restored.evidence(valid)[1][7].any()
    assert restored.confidence[1, 2] == 1  # appearance confidence untouched
    with pytest.raises(ValueError, match='boolean'):
        replace(p, semantic_abstain=mask.astype(float))
    np.savez_compressed(tmp_path/'000001.npz', **prediction().cache_arrays())
    assert CachedSemanticProvider(tmp_path).predict(frame(1)).semantic_abstain is None


def test_buffer_cap_determinism_and_validation():
    p = prediction()
    p.labels[:] = 71
    memories = [RecentFineSupport({71: [70]}, max_points=4) for _ in range(2)]
    for m in memories:
        m.apply(frame(), p, fresh=True)
        assert len(m.xyz) == 4 and m.stats['peak_buffer_bytes'] == 104
    np.testing.assert_array_equal(memories[0].xyz, memories[1].xyz)
    for options in ({'max_age': 2}, {'depth_absolute_m': np.nan}, {'max_points': 0}):
        with pytest.raises(ValueError):
            RecentFineSupport({71: [70]}, **options)
