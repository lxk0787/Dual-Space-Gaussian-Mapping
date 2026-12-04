from types import SimpleNamespace

import numpy as np

from gmmapro.outdoor.segmentation import (
    HybridLightweightSemanticProvider,
    KeyframeSemanticProvider,
    LocalClassEvidence,
    RegionClassEvidence,
)
from gmmapro.outdoor.semantic_map import SemanticPrediction


TARGET_NAMES = ("road", "parking", "car", "person", "building")
TARGET_IDS = np.asarray((40, 44, 10, 30, 50), np.uint16)
PROPOSAL_IDS = (10, 30)


class StructureProvider:
    reachable_class_names = ("road", "building")

    def __init__(self, labels, confidence):
        self.labels = np.asarray(labels, np.uint16)
        self.confidence = np.asarray(confidence, np.float32)

    def predict(self, _frame):
        return SemanticPrediction(self.labels.copy(), self.confidence.copy())


class ProposalProvider:
    target_class_names = TARGET_NAMES
    target_label_ids = TARGET_IDS
    retain_region_class_scores = True
    dense_local_completion = True
    minimum_confidence = 0.1

    def __init__(self, shape, *, regions=(), local=None, labels=None, confidence=None):
        self.regions = tuple(regions)
        self.local = local
        self.labels = (
            np.zeros(shape, np.uint16)
            if labels is None
            else np.asarray(labels, np.uint16)
        )
        self.confidence = (
            np.zeros(shape, np.float32)
            if confidence is None
            else np.asarray(confidence, np.float32)
        )
        self.last_region_features = ()
        self.last_region_class_evidence = ()
        self.last_local_class_evidence = None

    def predict(self, _frame):
        self.last_region_class_evidence = self.regions
        self.last_local_class_evidence = self.local
        return SemanticPrediction(self.labels.copy(), self.confidence.copy())


def region(entity_id, mask, logits, *, quality=0.8, passes=True):
    return RegionClassEvidence(
        entity_id=entity_id,
        mask=np.asarray(mask, bool),
        class_logits=np.asarray(logits, np.float32),
        proposal_quality=1.0,
        quality_adjusted_confidence=quality,
        passes_quality_gate=passes,
    )


def hybrid(base, proposal, *, policy="within_clip_odds"):
    return HybridLightweightSemanticProvider(
        base,
        proposal,
        proposal_label_ids=PROPOSAL_IDS,
        fusion_policy="local_missing_vocabulary_likelihood_ratio",
        region_override_policy=policy,
        minimum_log_likelihood_ratio=np.log(2.0),
        require_unique_region_winner=True,
        local_support_policy="image_domain",
    )


def test_clear_within_clip_odds_override_high_segformer_confidence():
    base = StructureProvider([[40]], [[0.99]])
    evidence = region(7, [[True]], [0.0, -4.0, 2.0, -3.0, -2.0], quality=0.2)
    proposal = ProposalProvider(
        (1, 1), regions=(evidence,), labels=[[10]], confidence=[[0.2]]
    )

    legacy = hybrid(base, proposal, policy="legacy_confidence_margin").predict(None)
    provider = hybrid(base, proposal)
    prediction = provider.predict(None)

    assert legacy.labels.item() == 40
    assert prediction.labels.item() == 10
    assert prediction.confidence.item() == np.float32(0.2)
    stats = provider.routing_statistics()
    assert stats["region_override_policy"] == "within_clip_odds"
    assert stats["region_override_candidate_label_ids"] == [10, 30]
    assert stats["regions_seen"] == 1
    assert stats["regions_quality_accepted"] == 1
    assert stats["regions_with_routable_candidate"] == 1
    assert stats["pixels_routed"] == 1


def test_ambiguous_region_clip_logits_abstain():
    base = StructureProvider([[40]], [[0.01]])
    proposal = ProposalProvider(
        (1, 1),
        regions=(region(2, [[True]], [1.5, -4.0, 2.0, -3.0, -2.0]),),
    )
    provider = hybrid(base, proposal)

    assert provider.predict(None).labels.item() == 40
    stats = provider.routing_statistics()
    assert stats["ambiguous_regions_rejected"] == 1
    assert stats["pixels_routed"] == 0


def test_nonproposal_winner_cannot_override_even_when_structural_or_missing():
    base = StructureProvider([[40, 40]], [[0.1, 0.1]])
    structural = region(1, [[True, False]], [-3.0, -4.0, 2.0, -2.0, 3.0])
    missing = region(2, [[False, True]], [-3.0, 3.0, 2.0, -2.0, -4.0])
    provider = hybrid(
        base, ProposalProvider((1, 2), regions=(structural, missing))
    )

    np.testing.assert_array_equal(provider.predict(None).labels, [[40, 40]])
    assert provider.routing_statistics()["regions_with_routable_candidate"] == 0


def test_unknown_base_uses_strongest_clip_competitor():
    base = StructureProvider([[0, 0]], [[0.0, 0.0]])
    clear = region(1, [[True, False]], [1.0, -4.0, 2.0, -3.0, -2.0])
    ambiguous = region(2, [[False, True]], [1.5, -4.0, 2.0, -3.0, -2.0])
    provider = hybrid(base, ProposalProvider((1, 2), regions=(clear, ambiguous)))

    np.testing.assert_array_equal(provider.predict(None).labels, [[10, 0]])
    assert provider.routing_statistics()["ambiguous_regions_rejected"] == 1


def test_overlap_result_is_independent_of_region_order():
    base = StructureProvider([[40]], [[0.5]])
    car = region(2, [[True]], [0.0, -4.0, 2.0, -3.0, -2.0])
    person = region(1, [[True]], [0.0, -4.0, -3.0, 2.0, -2.0])
    forward = hybrid(base, ProposalProvider((1, 1), regions=(car, person))).predict(None)
    reverse = hybrid(base, ProposalProvider((1, 1), regions=(person, car))).predict(None)

    assert forward.labels.tobytes() == reverse.labels.tobytes()
    assert forward.confidence.tobytes() == reverse.confidence.tobytes()
    assert forward.labels.item() == 30


def test_missing_vocabulary_local_completion_is_bit_exact_u7_behavior():
    base = StructureProvider([[40, 40]], [[0.9, 0.9]])
    local = LocalClassEvidence(
        class_indices=np.asarray([[1, 0]], np.int64),
        confidence=np.asarray([[0.8, 0.8]], np.float32),
        top2_logit_gap=np.asarray([[1.0, 1.0]], np.float32),
        proposal_quality=np.zeros((1, 2), np.float32),
    )
    old = hybrid(base, ProposalProvider((1, 2), local=local), policy="legacy_confidence_margin")
    new = hybrid(base, ProposalProvider((1, 2), local=local))

    old_prediction = old.predict(SimpleNamespace())
    new_prediction = new.predict(SimpleNamespace())
    assert old_prediction.labels.tobytes() == new_prediction.labels.tobytes()
    assert old_prediction.confidence.tobytes() == new_prediction.confidence.tobytes()
    np.testing.assert_array_equal(new_prediction.labels, [[44, 40]])
    assert old.routing_statistics()["local_gate_counts_by_label"] == new.routing_statistics()["local_gate_counts_by_label"]


def test_no_fresh_logits_preserve_legacy_proposal_transport():
    base = StructureProvider([[40]], [[0.8]])
    proposal = ProposalProvider((1, 1), labels=[[10]], confidence=[[0.95]])
    provider = hybrid(base, proposal)

    first = provider.predict(None)
    second = provider.predict(None)
    assert first.labels.item() == second.labels.item() == 10
    assert first.confidence.tobytes() == second.confidence.tobytes()
    stats = provider.routing_statistics()
    assert stats["region_override_fresh_odds_frames"] == 0
    assert stats["region_override_legacy_no_fresh_evidence_frames"] == 2


def test_keyframe_without_fresh_region_logits_uses_deterministic_fallback():
    base = StructureProvider([[40]], [[0.8]])
    raw = ProposalProvider(
        (1, 1),
        regions=(region(1, [[True]], [0.0, -4.0, 2.0, -3.0, -2.0]),),
        labels=[[10]],
        confidence=[[0.95]],
    )
    proposal = KeyframeSemanticProvider(raw, stride=2)
    provider = hybrid(base, proposal)
    frame = SimpleNamespace(depth_m=np.ones((1, 1), np.float32))

    assert provider.predict(frame).labels.item() == 10
    assert provider.predict(frame).labels.item() == 40
    stats = provider.routing_statistics()
    assert stats["region_override_fresh_odds_frames"] == 1
    assert stats["region_override_legacy_no_fresh_evidence_frames"] == 1


def test_within_clip_override_rejects_taxonomy_wide_early_return():
    base = StructureProvider([[40]], [[0.8]])
    proposal = ProposalProvider((1, 1))
    with np.testing.assert_raises_regex(ValueError, "incompatible"):
        HybridLightweightSemanticProvider(
            base,
            proposal,
            proposal_label_ids=PROPOSAL_IDS,
            fusion_policy="taxonomy_likelihood_ratio",
            region_override_policy="within_clip_odds",
        )


def test_default_region_override_policy_is_explicit_legacy_behavior():
    base = StructureProvider([[40]], [[0.8]])
    evidence = region(1, [[True]], [0.0, -4.0, 2.0, -3.0, -2.0])
    proposal = ProposalProvider(
        (1, 1), regions=(evidence,), labels=[[10]], confidence=[[0.95]]
    )
    default = HybridLightweightSemanticProvider(
        base,
        proposal,
        proposal_label_ids=PROPOSAL_IDS,
        override_margin=0.1,
    )
    explicit = HybridLightweightSemanticProvider(
        base,
        proposal,
        proposal_label_ids=PROPOSAL_IDS,
        override_margin=0.1,
        region_override_policy="legacy_confidence_margin",
    )

    default_prediction = default.predict(None)
    explicit_prediction = explicit.predict(None)
    assert default_prediction.labels.tobytes() == explicit_prediction.labels.tobytes()
    assert default_prediction.confidence.tobytes() == explicit_prediction.confidence.tobytes()
    assert default.routing_statistics()["region_override_policy"] == "legacy_confidence_margin"
