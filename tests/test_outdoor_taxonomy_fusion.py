from types import SimpleNamespace

import numpy as np
import pytest

from gmmapro.outdoor.proposals import OutdoorProposalFrame, save_proposal_frame
from gmmapro.outdoor.segmentation import (
    CityscapesSegFormerProvider,
    HybridLightweightSemanticProvider,
    KeyframeSemanticProvider,
    ProposalCLIPSemanticProvider,
    RegionClassEvidence,
)
from gmmapro.outdoor.semantic_map import SemanticPrediction


TARGET_NAMES = ("road", "parking", "trunk", "car")
TARGET_IDS = np.asarray((40, 44, 71, 10), np.uint16)


def test_cityscapes_reachable_vocabulary_exposes_taxonomy_gaps():
    semantic_kitti_names = (
        "car", "bicycle", "motorcycle", "truck", "other vehicle", "person",
        "bicyclist", "motorcyclist", "road", "parking", "sidewalk",
        "other ground", "building", "fence", "vegetation", "trunk",
        "terrain", "pole", "traffic sign",
    )
    reachable = set(
        CityscapesSegFormerProvider._reachable_target_class_names(
            semantic_kitti_names
        )
    )
    assert {"parking", "trunk", "other ground"}.isdisjoint(reachable)
    assert {"road", "vegetation", "car", "bicyclist"} <= reachable


def region(entity_id, mask, logits, confidence=0.8, passes=True):
    return RegionClassEvidence(
        entity_id=entity_id,
        mask=np.asarray(mask, bool),
        class_logits=np.asarray(logits, np.float32),
        proposal_quality=1.0,
        quality_adjusted_confidence=confidence,
        passes_quality_gate=passes,
    )


class StructureProvider:
    reachable_class_names = ("road", "car")

    def __init__(self, labels, confidence):
        self.labels = np.asarray(labels, np.uint16)
        self.confidence = np.asarray(confidence, np.float32)

    def predict(self, _frame):
        return SemanticPrediction(self.labels.copy(), self.confidence.copy())


class ProposalProvider:
    target_class_names = TARGET_NAMES
    target_label_ids = TARGET_IDS
    retain_region_class_scores = True
    minimum_confidence = 0.1

    def __init__(self, evidence, labels=None, confidence=None):
        self.evidence = tuple(evidence)
        shape = self.evidence[0].mask.shape if self.evidence else (2, 2)
        self.labels = np.zeros(shape, np.uint16) if labels is None else np.asarray(labels, np.uint16)
        self.confidence = np.zeros(shape, np.float32) if confidence is None else np.asarray(confidence, np.float32)
        self.last_region_features = ()
        self.last_region_class_evidence = ()

    def predict(self, _frame):
        self.last_region_class_evidence = self.evidence
        return SemanticPrediction(self.labels.copy(), self.confidence.copy())


def taxonomy_hybrid(base, evidence, threshold=np.log(2.0)):
    return HybridLightweightSemanticProvider(
        base,
        ProposalProvider(evidence),
        proposal_label_ids=(10,),
        fusion_policy="taxonomy_likelihood_ratio",
        minimum_log_likelihood_ratio=threshold,
    )


def completion_hybrid(
    base, evidence, *, labels=None, confidence=None, threshold=np.log(2.0)
):
    return HybridLightweightSemanticProvider(
        base,
        ProposalProvider(evidence, labels=labels, confidence=confidence),
        proposal_label_ids=(10,),
        fusion_policy="taxonomy_completion_likelihood_ratio",
        minimum_log_likelihood_ratio=threshold,
        require_unique_region_winner=True,
    )


def test_dense_missing_taxonomy_class_becomes_region_reachable():
    mask = np.asarray([[True, True, False], [False, False, False]])
    base = StructureProvider(
        np.full((2, 3), 40, np.uint16),
        np.full((2, 3), 0.99, np.float32),
    )
    provider = taxonomy_hybrid(base, [region(7, mask, [0.0, 1.0, -2.0, -3.0])])
    prediction = provider.predict(None)

    np.testing.assert_array_equal(
        prediction.labels,
        [[44, 44, 40], [40, 40, 40]],
    )
    taxonomy = provider.reachable_taxonomy()
    assert taxonomy["dense_missing_class_names"] == ["parking", "trunk"]
    assert taxonomy["proposal_routable_class_names"] == [
        "parking", "trunk", "car"
    ]
    assert taxonomy["hybrid_reachable_class_names"] == list(TARGET_NAMES)
    stats = provider.routing_statistics()
    assert stats["regions_seen"] == 1
    assert stats["regions_quality_accepted"] == 1
    assert stats["pixels_routed"] == 2
    assert stats["pixels_routed_by_label_id"] == {"44": 2}


def test_unique_region_gate_rejects_close_alternative_not_just_base_label():
    base = StructureProvider([[40]], [[.9]])
    evidence = [region(1, [[True]], [-2., 1., .9, -3.])]
    legacy = taxonomy_hybrid(base, evidence)
    guarded = taxonomy_hybrid(base, evidence)
    guarded.require_unique_region_winner = True
    assert legacy.predict(None).labels.item() == 44
    assert guarded.predict(None).labels.item() == 40
    assert guarded.routing_statistics()["ambiguous_regions_rejected"] == 1


def test_unique_region_gate_keeps_a_separated_candidate_and_frozen_threshold():
    base = StructureProvider([[40]], [[.9]])
    provider = taxonomy_hybrid(base, [region(1, [[True]], [-2., 1., 0., -3.])])
    provider.require_unique_region_winner = True
    assert provider.predict(None).labels.item() == 44
    assert provider.routing_statistics()["minimum_log_likelihood_ratio"] == np.log(2.)
    assert provider.routing_statistics()["ambiguous_regions_rejected"] == 0


def test_completion_without_accepted_missing_evidence_is_bit_exact_legacy():
    base = StructureProvider([[40, 0, 40]], [[0.8, 0.0, 0.9]])
    proposal_labels = np.asarray([[10, 10, 44]], np.uint16)
    proposal_confidence = np.asarray([[0.95, 0.05, 1.0]], np.float32)
    rejected_missing = region(
        9, [[False, True, True]], [0.0, 0.5, 0.4, -3.0]
    )
    legacy = HybridLightweightSemanticProvider(
        base,
        ProposalProvider(
            [rejected_missing],
            labels=proposal_labels,
            confidence=proposal_confidence,
        ),
        proposal_label_ids=(10,),
        override_margin=0.1,
    ).predict(None)
    completion = completion_hybrid(
        base,
        [rejected_missing],
        labels=proposal_labels,
        confidence=proposal_confidence,
    ).predict(None)
    np.testing.assert_array_equal(completion.labels, legacy.labels)
    assert completion.labels.tobytes() == legacy.labels.tobytes()
    assert completion.confidence.tobytes() == legacy.confidence.tobytes()


def test_completion_adds_only_fixed_frontend_taxonomy_gap():
    base = StructureProvider([[40, 0, 40]], [[0.8, 0.0, 0.9]])
    parking = region(7, [[False, True, True]], [0.0, 2.0, -2.0, -3.0])
    provider = completion_hybrid(
        base,
        [parking],
        labels=[[10, 0, 0]],
        confidence=[[0.95, 0.0, 0.0]],
    )
    prediction = provider.predict(None)
    np.testing.assert_array_equal(prediction.labels, [[10, 44, 44]])
    assert provider.taxonomy_candidate_class_names == ("parking", "trunk")
    stats = provider.routing_statistics()
    assert stats["pixels_routed_by_label_id"] == {"44": 2}
    assert stats["pixels_filled_from_unknown_by_label_id"] == {"44": 1}
    assert stats["pixels_overwritten_by_source_label_id"] == {"40": 1}
    assert stats["pixel_transitions"] == {"0->44": 1, "40->44": 1}


def test_completion_hard_membership_cannot_rewrite_with_legacy_thing_class():
    base = StructureProvider([[40, 40]], [[0.9, 0.9]])
    car = region(1, [[True, True]], [-3.0, -4.0, -5.0, 3.0])
    provider = completion_hybrid(
        base, [car], labels=[[0, 0]], confidence=[[0.0, 0.0]]
    )
    prediction = provider.predict(None)
    np.testing.assert_array_equal(prediction.labels, base.labels)
    assert provider.routing_statistics()["regions_with_routable_candidate"] == 0


def test_completion_rejects_ambiguous_broad_mask_and_preserves_legacy():
    base = StructureProvider(
        np.full((2, 3), 40, np.uint16), np.full((2, 3), 0.8, np.float32)
    )
    broad = region(
        2, np.ones((2, 3), bool), [0.0, 1.0, 0.9, -3.0]
    )
    provider = completion_hybrid(
        base,
        [broad],
        labels=np.zeros((2, 3), np.uint16),
        confidence=np.zeros((2, 3), np.float32),
    )
    prediction = provider.predict(None)
    np.testing.assert_array_equal(prediction.labels, base.labels)
    assert provider.routing_statistics()["ambiguous_regions_rejected"] == 1
    assert provider.routing_statistics()["pixels_routed"] == 0


def test_completion_overlap_tie_uses_entity_id_deterministically():
    mask = np.ones((1, 1), bool)
    parking = region(2, mask, [0.0, 1.0, 0.0, -3.0])
    trunk = region(1, mask, [0.0, 0.0, 1.0, -3.0])
    base = StructureProvider([[40]], [[0.8]])
    forward = completion_hybrid(base, [parking, trunk]).predict(None)
    reverse = completion_hybrid(base, [trunk, parking]).predict(None)
    assert forward.labels.tobytes() == reverse.labels.tobytes()
    assert forward.confidence.tobytes() == reverse.confidence.tobytes()
    assert forward.labels.item() == 71


def test_completion_policy_rejects_missing_global_winner_gate():
    with pytest.raises(ValueError, match="requires a unique region winner"):
        HybridLightweightSemanticProvider(
            StructureProvider([[40]], [[0.5]]),
            ProposalProvider([]),
            proposal_label_ids=(10,),
            fusion_policy="taxonomy_completion_likelihood_ratio",
            require_unique_region_winner=False,
        )


def test_existing_quality_gate_rejects_even_strong_taxonomy_ratio():
    mask = np.ones((2, 2), bool)
    base = StructureProvider(
        np.full((2, 2), 40, np.uint16), np.zeros((2, 2), np.float32)
    )
    provider = taxonomy_hybrid(
        base, [region(3, mask, [0.0, 8.0, -2.0, -3.0], confidence=0.09, passes=True)]
    )
    prediction = provider.predict(None)
    np.testing.assert_array_equal(prediction.labels, base.labels)
    assert provider.routing_statistics()["regions_quality_accepted"] == 0
    assert provider.routing_statistics()["pixels_routed"] == 0


def test_nonrepresentable_overlap_ratio_and_quality_ties_are_order_independent():
    mask = np.ones((1, 1), bool)
    base = StructureProvider([[40]], [[.99]])
    evidence = [region(5, mask, [-20.123455, .1234567, -30, -40], confidence=.7123456789),
                region(1, mask, [-20.123455, -30, .1234567, -40], confidence=.7123456789)]
    a = taxonomy_hybrid(base, evidence).predict(None)
    b = taxonomy_hybrid(base, list(reversed(evidence))).predict(None)
    np.testing.assert_array_equal(a.labels, b.labels)
    np.testing.assert_array_equal(a.confidence, b.confidence)
    assert a.labels.item() == 71


def test_stronger_non_routable_clip_class_blocks_lower_missing_candidate():
    mask = np.ones((1, 1), bool)
    base = StructureProvider([[40]], [[0.1]])
    # Road is the global CLIP candidate and is not in the proposal routing set;
    # parking must not be promoted merely by filtering candidate classes first.
    provider = taxonomy_hybrid(
        base, [region(3, mask, [3.0, 2.0, -2.0, -3.0])]
    )
    prediction = provider.predict(None)
    np.testing.assert_array_equal(prediction.labels, [[40]])
    assert provider.routing_statistics()["regions_with_routable_candidate"] == 0


def test_same_clip_space_ratio_not_cross_model_confidence_controls_routing():
    left = np.asarray([[True, False]])
    right = np.asarray([[False, True]])
    base = StructureProvider(
        [[40, 40]], [[0.01, 0.99]]
    )
    provider = taxonomy_hybrid(
        base,
        [
            region(1, left, [0.0, 0.5, -2.0, -3.0]),
            region(2, right, [0.0, 0.8, -2.0, -3.0]),
        ],
    )
    prediction = provider.predict(None)
    # Weak same-space evidence cannot beat even a low-confidence dense output;
    # strong same-space evidence can beat a high-confidence dense output.
    np.testing.assert_array_equal(prediction.labels, [[40, 44]])


def test_overlapping_regions_are_order_independent_with_entity_tie_break():
    parking_mask = np.asarray([[True, True], [False, False]])
    trunk_mask = np.asarray([[True, False], [True, False]])
    parking = region(2, parking_mask, [0.0, 1.0, -3.0, -4.0])
    trunk = region(1, trunk_mask, [0.0, -3.0, 1.0, -4.0])
    base = StructureProvider(
        np.full((2, 2), 40, np.uint16), np.full((2, 2), 0.5, np.float32)
    )

    forward = taxonomy_hybrid(base, [parking, trunk]).predict(None)
    reverse = taxonomy_hybrid(base, [trunk, parking]).predict(None)
    np.testing.assert_array_equal(forward.labels, reverse.labels)
    np.testing.assert_array_equal(forward.confidence, reverse.confidence)
    np.testing.assert_array_equal(forward.labels, [[71, 44], [71, 40]])


def test_legacy_default_is_unchanged_and_ignores_taxonomy_side_channel():
    base = StructureProvider([[40, 40]], [[0.8, 0.2]])
    proposal = ProposalProvider(
        [region(1, np.ones((1, 2), bool), [0.0, 4.0, -2.0, -3.0])],
        labels=[[44, 10]],
        confidence=[[0.99, 0.25]],
    )
    provider = HybridLightweightSemanticProvider(
        base, proposal, proposal_label_ids=(10,), override_margin=0.1
    )
    prediction = provider.predict(None)
    np.testing.assert_array_equal(prediction.labels, [[40, 40]])
    np.testing.assert_array_equal(prediction.confidence, base.confidence)
    assert provider.routing_statistics()["fusion_policy"] == "legacy_confidence_margin"


def test_keyframe_clears_region_class_evidence_on_non_keyframe():
    mask = np.ones((2, 2), bool)
    proposal = ProposalProvider([region(1, mask, [0.0, 1.0, -2.0, -3.0])])
    provider = KeyframeSemanticProvider(proposal, stride=2)
    current = SimpleNamespace(depth_m=np.ones((2, 2), np.float32))
    provider.predict(current)
    assert len(provider.last_region_class_evidence) == 1
    provider.predict(current)
    assert provider.last_region_class_evidence == ()


def test_proposal_provider_retains_bounded_logits_and_clears_on_empty_frame(
    tmp_path, monkeypatch
):
    import open_clip
    import torch

    class FakeModel:
        def __init__(self):
            self.image_calls = 0

        def eval(self):
            return self

        def encode_text(self, _tokens):
            return torch.eye(4, dtype=torch.float32)

        def encode_image(self, batch):
            self.image_calls += 1
            return torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.float32).repeat(
                len(batch), 1
            )

    model = FakeModel()
    monkeypatch.setattr(
        open_clip,
        "create_model_and_transforms",
        lambda *args, **kwargs: (
            model,
            None,
            lambda _image: torch.ones((3, 4, 4), dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(
        open_clip,
        "get_tokenizer",
        lambda *args, **kwargs: lambda text: torch.zeros(
            (len(text), 4), dtype=torch.long
        ),
    )
    nonempty = np.zeros((2, 4, 4), bool)
    nonempty[0, 1:3, 1:3] = True
    save_proposal_frame(
        tmp_path / "000000.npz",
        OutdoorProposalFrame(
            nonempty,
            np.ones(2, np.float32),
            np.asarray([[1, 1, 3, 3], [0, 0, 1, 1]], np.float32),
            np.full(2, -1, np.int16),
            "unit-test",
        ),
    )
    save_proposal_frame(
        tmp_path / "000001.npz",
        OutdoorProposalFrame(
            np.zeros((1, 4, 4), bool),
            np.ones(1, np.float32),
            np.asarray([[0, 0, 1, 1]], np.float32),
            np.full(1, -1, np.int16),
            "unit-test",
        ),
    )
    provider = ProposalCLIPSemanticProvider(
        TARGET_NAMES,
        tmp_path,
        TARGET_IDS,
        device="cpu",
        cache_dir=tmp_path / "weights",
        retain_region_class_scores=True,
    )

    def current(frame_id):
        return SimpleNamespace(
            frame_id=frame_id,
            rgb=np.zeros((4, 4, 3), np.uint8),
            depth_m=np.ones((4, 4), np.float32),
        )

    provider.predict(current(0))
    assert model.image_calls == 1
    assert len(provider.last_region_class_evidence) == 1
    evidence = provider.last_region_class_evidence[0]
    assert evidence.entity_id == 1
    assert evidence.class_logits.shape == (4,)
    np.testing.assert_array_equal(evidence.mask, nonempty[0])
    provider.predict(current(1))
    assert model.image_calls == 1
    assert provider.last_region_class_evidence == ()


def test_taxonomy_fusion_rejects_missing_side_channel_contract():
    proposal = ProposalProvider([])
    proposal.retain_region_class_scores = False
    with pytest.raises(ValueError, match="retained region class scores"):
        HybridLightweightSemanticProvider(
            StructureProvider([[40]], [[0.5]]),
            proposal,
            proposal_label_ids=(10,),
            fusion_policy="taxonomy_likelihood_ratio",
        )
