"""Reachability is an executable output path, not membership of a name list."""
from types import SimpleNamespace

import numpy as np
import pytest

from gmmapro.outdoor import load_extended_benchmark_json
from gmmapro.outdoor.segmentation import HybridLightweightSemanticProvider, LocalClassEvidence
from gmmapro.outdoor.semantic_map import SemanticPrediction
from gmmapro.outdoor.unified_candidate import BASES, ROOT, CITY_NAMES, CITY_IDS, SK_NAMES, SK_IDS, resolve_policy


def provider(names, ids, light):
    from gmmapro.outdoor.segmentation import CityscapesSegFormerProvider
    structure = SimpleNamespace(reachable_class_names=CityscapesSegFormerProvider._reachable_target_class_names(names))
    proposals = SimpleNamespace(target_class_names=names, target_label_ids=np.asarray(ids),
        minimum_confidence=light['minimum_confidence'], retain_region_class_scores=True, dense_local_completion=True)
    return HybridLightweightSemanticProvider(structure, proposals,
        proposal_label_ids=light['proposal_override_label_ids'],
        fusion_policy=light['fusion_policy'], local_support_policy=light['local_support_policy'],
        local_parent_taxonomy=light.get('local_parent_taxonomy'), recent_fine_support=light.get('recent_fine_support'),
        require_unique_region_winner=True, require_complete_taxonomy=True,
        minimum_log_likelihood_ratio=light['minimum_log_likelihood_ratio'])


def resolved(candidate, names, ids):
    base = load_extended_benchmark_json(ROOT/'configs/benchmark'/BASES[candidate])
    return resolve_policy(base, names, ids, dict(max_depth_m=100, start=0, end=100, step=11,
        evaluation='unchanged'), 'tartanground', candidate)


@pytest.mark.parametrize('names,ids', [(CITY_NAMES, CITY_IDS), (SK_NAMES, SK_IDS),
    (('building', 'forklift', 'dirt ground', 'pipe', 'vehicle', 'tree'), (1, 2, 3, 4, 5, 6))])
def test_every_query_can_win_even_without_masks_and_against_confident_wrong_base(names, ids):
    p = provider(names, ids, resolved('U2', names, ids)['segmentation']['lightweight'])
    # Every possible base class, confidence 1, no proposal support. Check every
    # local winner, not just the categories observed in the development images.
    base = SemanticPrediction(np.asarray(ids, np.uint16)[None], np.ones((1, len(ids)), np.float32))
    for index, label in enumerate(ids):
        evidence = LocalClassEvidence(np.full(base.labels.shape, index), np.full(base.labels.shape, .8),
            np.ones(base.labels.shape), np.zeros(base.labels.shape))
        result = p._local_completion(base, evidence)
        assert np.all(result.labels == label)
        assert np.all(base.labels == np.asarray(ids)[None])
    assert all(row['unrestricted_local_domain'] for row in p.reachable_taxonomy()['classes'])
    assert not any(row['proposal_only'] for row in p.reachable_taxonomy()['classes'])


def test_u1_nominally_reachable_but_proposal_only_is_not_dense_reachable():
    names = ('building', 'pipe', 'forklift')
    ids = (1, 2, 3)
    p = provider(names, ids, resolved('U1', names, ids)['segmentation']['lightweight'])
    rows = p.reachable_taxonomy()['classes']
    assert rows[1]['hybrid_reachable'] and rows[1]['proposal_only']
    base = SemanticPrediction(np.ones((1, 2), np.uint16), np.ones((1, 2), np.float32))
    e = LocalClassEvidence(np.array([[1, 2]]), np.ones((1, 2)), np.ones((1, 2)), np.zeros((1, 2)))
    assert np.all(p._local_completion(base, e).labels == 1)


def test_gates_still_reject_uncertain_and_ambiguous_evidence():
    p = provider(CITY_NAMES, CITY_IDS, resolved('U2', CITY_NAMES, CITY_IDS)['segmentation']['lightweight'])
    base = SemanticPrediction(np.full((1, 4), 11, np.uint16), np.ones((1, 4), np.float32))
    e = LocalClassEvidence(np.zeros((1, 4), int), np.array([[.8, .05, .8, .8]]),
        np.array([[1., 1., .5, 0.]]), np.zeros((1, 4)))
    np.testing.assert_array_equal(p._local_completion(base, e).labels, [[7, 11, 11, 11]])
    assert p._local_completion(base, None) is base  # skipped keyframe does not reuse evidence
    counts = p.routing_statistics()['local_gate_counts_by_label']
    assert counts['raw_winner']['7'] == 4 and counts['accepted']['7'] == 1


def test_u2_changes_only_declared_frontend_fields_and_old_snapshot_is_frozen():
    from gmmapro.outdoor.unified_candidate import digest
    a = load_extended_benchmark_json(ROOT/'configs/benchmark'/BASES['U1'])
    assert digest(a) == 'e11412ae4166c9dd52033ead6159e7fac57e617aee3f882d82c7f8f557c83dca'
    b = load_extended_benchmark_json(ROOT/'configs/benchmark'/BASES['U2'])
    for key in ('gmmap', 'input', 'object_language_bank', 'evaluation', 'runtime'):
        assert a[key] == b[key]
    changed = {k for k, v in a['segmentation']['lightweight'].items() if b['segmentation']['lightweight'][k] != v}
    assert changed == {'fusion_policy', 'local_support_policy', 'local_parent_taxonomy', 'recent_fine_support'}


def test_domain_policy_cannot_be_misconfigured_as_proposal_only():
    with pytest.raises(ValueError, match='explicit image_domain'):
        HybridLightweightSemanticProvider(None, None, proposal_label_ids=(),
            fusion_policy='local_open_vocabulary_likelihood_ratio')


def test_missing_vocabulary_repair_does_not_inherit_structural_relabeling():
    names = ('road', 'sidewalk', 'building', 'tree', 'vehicle', 'pipe')
    ids = (1, 2, 3, 4, 5, 6)
    p = provider(names, ids, resolved('U3', names, ids)['segmentation']['lightweight'])
    base = SemanticPrediction(np.ones((1, 6), np.uint16), np.ones((1, 6), np.float32))
    e = LocalClassEvidence(np.arange(6)[None], np.ones((1, 6)), np.ones((1, 6)), np.zeros((1, 6)))
    np.testing.assert_array_equal(p._local_completion(base, e).labels, [[1, 1, 1, 4, 5, 6]])
    rows = p.reachable_taxonomy()['classes']
    assert all(r['hybrid_reachable'] and not r['proposal_only'] for r in rows)
    assert [r['local_dense_candidate'] for r in rows] == [False]*3+[True]*3


def test_fully_supported_cityscapes_vocabulary_has_exact_u1_u3_output():
    rng=np.random.default_rng(7)
    labels=np.array(CITY_IDS,np.uint16)[rng.integers(0,len(CITY_IDS),(20,30))]
    base=SemanticPrediction(labels,rng.random((20,30)).astype(np.float32))
    proposal=SemanticPrediction(labels[::-1].copy(),rng.random((20,30)).astype(np.float32))
    evidence=LocalClassEvidence(rng.integers(0,len(CITY_IDS),(20,30)),rng.random((20,30)),
        rng.random((20,30))*3,rng.random((20,30)))
    outputs=[]
    for c in ('U1','U3'):
        p=provider(CITY_NAMES,CITY_IDS,resolved(c,CITY_NAMES,CITY_IDS)['segmentation']['lightweight'])
        assert not p.taxonomy_candidate_class_names
        p.structure_provider.predict=lambda _:base
        p.proposal_provider.predict=lambda _:proposal
        p.proposal_provider.last_local_class_evidence=evidence
        outputs.append(p.predict(None))
    np.testing.assert_array_equal(outputs[0].labels,outputs[1].labels)
    np.testing.assert_array_equal(outputs[0].confidence,outputs[1].confidence)
