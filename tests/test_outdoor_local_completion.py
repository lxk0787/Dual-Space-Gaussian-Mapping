from types import SimpleNamespace
import numpy as np
import pytest

from gmmapro.outdoor.segmentation import HybridLightweightSemanticProvider, LocalClassEvidence, KeyframeSemanticProvider
from gmmapro.outdoor.semantic_map import SemanticPrediction


def provider():
    structure = SimpleNamespace(reachable_class_names=('road', 'vegetation'))
    proposal = SimpleNamespace(target_class_names=('road', 'vegetation', 'trunk', 'parking', 'other ground', 'car'),
        target_label_ids=np.array([40,70,71,44,49,10]), minimum_confidence=.1,
        retain_region_class_scores=True, dense_local_completion=True)
    return HybridLightweightSemanticProvider(structure, proposal, proposal_label_ids=(10,),
        fusion_policy='local_taxonomy_completion_likelihood_ratio', require_unique_region_winner=True)


def test_local_completion_covers_all_missing_classes_but_protects_objects():
    p = provider()
    base = SemanticPrediction(np.array([[70,40,40,10,70,70,70]], np.uint16), np.ones((1,7), np.float32))
    evidence = LocalClassEvidence(np.array([[2,3,4,2,2,2,2]]), np.ones((1,7))*.8,
        np.array([[1,1,1,1,.5,1,1]]), np.array([[1,1,1,1,1,0,.01]]))
    actual = p._local_completion(base,evidence)
    np.testing.assert_array_equal(actual.labels, [[71,44,49,10,70,70,70]])
    np.testing.assert_array_equal(base.labels, [[70,40,40,10,70,70,70]])
    np.testing.assert_array_equal(p._local_completion(base,evidence).labels, actual.labels)
    assert all(r['hybrid_reachable'] for r in p.reachable_taxonomy()['classes'])


def test_local_completion_rejects_stale_resolution_and_invalid_scores():
    p = provider()
    base = SemanticPrediction(np.zeros((2,2),np.uint16),np.zeros((2,2),np.float32))
    e = LocalClassEvidence(np.zeros((1,2),int),np.ones((1,2)),np.ones((1,2)),np.ones((1,2)))
    with pytest.raises(ValueError,match='align'): p._local_completion(base,e)
    e = LocalClassEvidence(np.zeros((2,2),int),np.full((2,2),np.nan),np.ones((2,2)),np.ones((2,2)))
    with pytest.raises(ValueError,match='invalid'): p._local_completion(base,e)


def test_keyframe_skips_never_reuse_local_evidence():
    class Fake:
        dense_local_completion = True
        def predict(self, frame):
            self.last_local_class_evidence = object()
            return SemanticPrediction(np.zeros((2,2),np.uint16),np.zeros((2,2),np.float32))
    p = KeyframeSemanticProvider(Fake(),stride=2)
    f = SimpleNamespace(depth_m=np.zeros((2,2)))
    p.predict(f)
    assert p.last_local_class_evidence is not None
    p.predict(f)
    assert p.last_local_class_evidence is None


def test_missing_local_provider_is_configuration_error():
    p = provider()
    p.proposal_provider.dense_local_completion = False
    with pytest.raises(ValueError, match='local patch'):
        HybridLightweightSemanticProvider(p.structure_provider,p.proposal_provider,proposal_label_ids=(10,),
            fusion_policy='local_taxonomy_completion_likelihood_ratio')


def test_complete_taxonomy_guard_catches_legacy_dead_classes():
    p = provider()
    with pytest.raises(ValueError, match='incomplete semantic routing'):
        HybridLightweightSemanticProvider(p.structure_provider,p.proposal_provider,proposal_label_ids=(10,),
            require_complete_taxonomy=True)
    HybridLightweightSemanticProvider(p.structure_provider,p.proposal_provider,proposal_label_ids=(10,),
        fusion_policy='local_taxonomy_completion_likelihood_ratio', require_complete_taxonomy=True)


def test_parent_domain_recovers_stuff_outside_proposals_without_changing_things():
    old=provider()
    p=HybridLightweightSemanticProvider(old.structure_provider,old.proposal_provider,proposal_label_ids=(10,),
        fusion_policy='local_taxonomy_completion_likelihood_ratio',local_support_policy='parent_taxonomy',
        local_parent_taxonomy={'trunk':['vegetation'],'parking':['road'],'other ground':['road']})
    base=SemanticPrediction(np.array([[70,40,10,40]],np.uint16),np.ones((1,4),np.float32))
    e=LocalClassEvidence(np.array([[2,3,2,2]]),np.ones((1,4))*.8,np.ones((1,4)),np.zeros((1,4)))
    np.testing.assert_array_equal(p._local_completion(base,e).labels,[[71,44,10,40]])
    with pytest.raises(ValueError,match='exactly'):
        HybridLightweightSemanticProvider(old.structure_provider,old.proposal_provider,proposal_label_ids=(10,),
            fusion_policy='local_taxonomy_completion_likelihood_ratio',local_support_policy='parent_taxonomy',
            local_parent_taxonomy={'trunk':['vegetation']})


def test_empty_proposals_do_not_suppress_independent_stuff_evidence(tmp_path,monkeypatch):
    import gmmapro.outdoor.segmentation as s
    p=object.__new__(s.ProposalCLIPSemanticProvider)
    p.proposal_cache=tmp_path;p.local_text=None
    p.local_encoder=SimpleNamespace(predict_local_classes=lambda rgb,text:(np.ones((2,2),int),np.ones((2,2)),np.ones((2,2))))
    monkeypatch.setattr(s,'load_proposal_frame',lambda *a,**k:SimpleNamespace(masks=np.zeros((0,2,2),bool),scores=[]))
    result=p.predict(SimpleNamespace(frame_id=0,rgb=np.zeros((2,2,3),np.uint8),depth_m=np.ones((2,2))))
    assert p.last_local_class_evidence is not None
    assert not p.last_local_class_evidence.proposal_quality.any()
    assert not result.labels.any() and not p.last_region_features
