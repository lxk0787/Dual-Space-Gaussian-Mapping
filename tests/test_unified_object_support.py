import copy

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from gmmapro.outdoor.field_support import SupportCSR
from gmmapro.core.object_responsibility import (
    ObjectResponsibilityTable, LanguageSpace, query_object_language,
)
from gmmapro.core.support_algebra import (
    identity_log_winner, identity_log_winner_torch,
)
from gmmapro.evaluation.unification_gate import HIGHER, LOWER, non_regression_gate


def support():
    return SupportCSR(np.array([0, 2, 3, 3]), np.array([0, 1, 1]),
                      np.array([.75, .25, 1.]), np.zeros((3, 3)))


def test_same_operator_for_shared_native_and_object_conditioned_atoms():
    query = support()
    native = ObjectResponsibilityTable([1, 2], [4, 7], [[.8, .2], [0, 1.]])
    objects = ObjectResponsibilityTable([1, 2], [4, 7], [[1., 0], [0, 1.]])
    for table, expected in ((native, [[.6, .4], [0, 1.], [0, 0]]),
                            (objects, [[.75, .25], [0, 1.], [0, 0]])):
        result = table.query(query, [1, 2])
        np.testing.assert_allclose(result.probabilities.toarray(), expected)
        np.testing.assert_allclose(result.unknown, [0, 0, 1])
        assert result.labels().tolist() == [4, 7, 0]


def test_free_stale_lineage_topk_and_mass_are_fail_closed():
    records = [dict(component_id=1, is_free=False), dict(component_id=2, is_free=True)]
    with pytest.raises(ValueError, match='free'):
        ObjectResponsibilityTable.from_records(records, {2: {4: 1.}})
    with pytest.raises(ValueError, match='mass'):
        ObjectResponsibilityTable([1], [4, 7], [[.8, .8]])
    with pytest.raises(ValueError, match='overflow'):
        ObjectResponsibilityTable([1], [4, 7], [[.5, .5]], top_k=1)
    table = ObjectResponsibilityTable([1, 3], [4], [[1], [1]])
    with pytest.raises(ValueError, match='stale'):
        table.query(support(), [1, 2])
    with pytest.raises(ValueError, match='positive'):
        ObjectResponsibilityTable([-1], [4], [[1.]])


def test_rejection_and_missing_identity_remain_unknown():
    table = ObjectResponsibilityTable([1, 2], [4], [[.5], [0.]])
    result = table.query(support(), [1, 2], accepted=[False, True, True])
    assert result.labels().tolist() == [0, 0, 0]
    np.testing.assert_array_equal(result.unknown, np.ones(3))
    empty = ObjectResponsibilityTable([], [], csr_matrix((0, 0)))
    query = SupportCSR(np.array([0, 0]), np.array([], int), np.array([]), np.zeros((0, 3)))
    assert empty.query(query, []).labels().tolist() == [0]
    bad = SupportCSR(np.array([0,1]),np.array([2]),np.array([1.]),np.zeros((1,3)))
    with pytest.raises(ValueError, match='CSR'):
        table.query(bad, [1,2])


def test_language_vocabulary_never_changes_identity_and_space_must_match():
    table = ObjectResponsibilityTable([1, 2], [4, 7], np.eye(2))
    query = table.query(support(), [1, 2]); ids = query.labels().copy()
    space = LanguageSpace('siglip', 'a'*64, 'official', 2)
    text = np.array([[1, 0], [0, 1.]])
    a = query_object_language(query, text, text, object_space=space, text_space=space)
    b = query_object_language(query, text, text[::-1], object_space=space, text_space=space)
    np.testing.assert_array_equal(a, b[:, ::-1])
    np.testing.assert_array_equal(query.labels(), ids)
    clip = LanguageSpace('clip', 'b'*64, 'official', 2)
    with pytest.raises(ValueError, match='incompatible'):
        query_object_language(query, text, text, object_space=space, text_space=clip)


@pytest.mark.parametrize('maximum', [False, True])
def test_dense_ties_unknown_and_torch_cpu(maximum):
    torch = pytest.importorskip('torch')
    scores = np.array([[0., 0., -np.inf], [-np.inf]*3, [-1000., -1001., -1002.]])
    indices = np.array([[0, 1, 0]]*3)
    labels = np.array([3, 8], np.uint32)
    expected = identity_log_winner(scores, indices, labels, maximum=maximum)
    actual = identity_log_winner_torch(torch.tensor(scores, dtype=torch.float32),
        torch.tensor(indices), torch.tensor(labels.astype(np.int64)), maximum=maximum)
    np.testing.assert_array_equal(expected, actual.numpy())
    assert expected.tolist() == [3, 0, 3]


def row(scene):
    return dict(dataset='test', scene=scene, seed=0, protocol_input_sha256='a'*64,
                status='complete', metrics={m:.5 for m in HIGHER+LOWER})


def test_gate_rejects_missing_and_macro_compensation():
    ref = [row('a'), row('b')]; candidate = copy.deepcopy(ref)
    keys = [('test', 'a', 0), ('test', 'b', 0)]
    assert non_regression_gate(ref, candidate, expected_keys=keys)['accepted']
    candidate[0]['metrics']['ap50'] -= .01
    candidate[1]['metrics']['ap50'] += .5
    assert not non_regression_gate(ref, candidate, expected_keys=keys)['accepted']
    assert not non_regression_gate(ref, ref[:1], expected_keys=keys)['accepted']
    candidate = copy.deepcopy(ref); candidate[0]['metrics']['semantic_miou'] = float('nan')
    assert not non_regression_gate(ref, candidate, expected_keys=keys)['accepted']
    candidate = copy.deepcopy(ref); candidate[0]['protocol_input_sha256'] = 'b'*64
    assert not non_regression_gate(ref, candidate, expected_keys=keys)['accepted']
    assert not non_regression_gate([], [], expected_keys=[])['accepted']
    with pytest.raises(ValueError, match='roundoff'):
        non_regression_gate(ref, ref, expected_keys=keys, atol=.01)


def test_fresh_imports_do_not_depend_on_pytest_collection_order():
    import subprocess
    import sys
    for module in ('gmmapro.evaluation.gmm_compression', 'gmmapro.core.instance_decode',
                   'gmmapro.outdoor.field_support',
                   'gmmapro.core.object_responsibility'):
        subprocess.run([sys.executable, '-c', 'import '+module], check=True)


@pytest.mark.parametrize('mode', ['normalized_likelihood','occupancy_support',
                                 'max_occupancy_support','mahalanobis_support',
                                 'max_mahalanobis_support'])
def test_online_decoder_matches_frozen_decoder_all_policies(mode):
    from gmmapro.evaluation.gmm_compression import (
        MODEL_RECORD_DTYPE, GaussianModel, decode_model as reference)
    from gmmapro.core.instance_decode import decode_model
    rng = np.random.default_rng(341)
    records = np.zeros(17, dtype=MODEL_RECORD_DTYPE)
    records['label'] = rng.integers(1, 6, size=17)
    records['weight'] = rng.uniform(.01, 1., size=17)
    records['mean'] = rng.normal(size=(17,3))
    records['covariance_upper'] = [1,0,0,.3,0,.1]
    model = GaussianModel(records,17,5,.01,3.)
    points = rng.normal(size=(511,3)).astype(np.float32)
    for count in (1,8,17):
        a, da = reference(model,points,candidate_components=count,chunk_size=71,score_mode=mode)
        b, db = decode_model(model,points,candidate_components=count,chunk_size=71,score_mode=mode)
        np.testing.assert_array_equal(a,b)
        assert da==db
