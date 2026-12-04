import numpy as np
from scipy.sparse import csr_matrix

from gmmapro.outdoor.field_readout import query_language
from gmmapro.outdoor.object_language_bank import TrackLanguageBank, TrackLanguageObservation
from gmmapro.outdoor.provisional_language_readout import (
    ProvisionalLanguageView, apply_provisional_reliability, query_provisional_language)


def bank(observations=1):
    result = TrackLanguageBank(minimum_observations=2)
    for frame in range(observations):
        result.update_frame(frame, [TrackLanguageObservation(10, np.array([1., 0.]))])
    return result


def test_single_view_recovers_provisional_semantics_without_committing_identity():
    source = bank(1); q = csr_matrix([[0., 1.]])
    labels, confidence, _, diagnostic = query_provisional_language(
        q, [0, 10], source, np.eye(2), [3, 4], top_k=4)
    assert labels.tolist() == [3]
    np.testing.assert_allclose(confidence, [.5])
    np.testing.assert_allclose(diagnostic['available_mass'], [.5])
    np.testing.assert_allclose(diagnostic['conditional_cosine'], [1.])
    assert source.records(stable_only=True) == []


def test_missing_and_nonfinite_or_zero_prototypes_abstain():
    class InvalidBank:
        minimum_observations = 2
        def records(self, *, stable_only=False):
            return [dict(track_id=10, prototype=[0., 0.], observation_count=1),
                    dict(track_id=20, prototype=[np.nan, 1.], observation_count=1)]
    q = csr_matrix([[0., .4, .6]])
    labels, confidence, _, diagnostic = query_provisional_language(
        q, [0, 10, 30], InvalidBank(), np.eye(2), [3, 4], top_k=2)
    assert labels.tolist() == [0] and confidence.tolist() == [0.]
    np.testing.assert_allclose(diagnostic['probability'].toarray(), [[1., 0., 0.]])


def test_stable_prototype_is_exactly_legacy_readout():
    source = bank(2); q = csr_matrix([[.1, .9]])
    expected = query_language(q, np.array([0, 10]), source, np.eye(2), np.array([3, 4]))
    actual = query_provisional_language(q, np.array([0, 10]), source, np.eye(2), np.array([3, 4]), top_k=4)
    assert np.array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])
    np.testing.assert_allclose(actual[3]['probability'].toarray(), q.toarray())


def test_topk_mass_and_gradient_are_conserved_and_match_finite_difference():
    source = bank(1)
    source.update_frame(1, [TrackLanguageObservation(20, np.array([0., 1.]))])
    view = ProvisionalLanguageView(source)
    ids = np.array([0, 10, 20, 30])
    q = np.array([[.1, .35, .3, .25]])
    gradient = np.array([[-.04, .10, -.02, -.04]])
    value, derivative = apply_provisional_reliability(
        csr_matrix(q), ids, view, top_k=1, gradients=[csr_matrix(gradient)])
    np.testing.assert_allclose(value.toarray(), [[.825, .175, 0., 0.]])
    np.testing.assert_allclose(value.sum(1), 1.)
    np.testing.assert_allclose(derivative[0].sum(1), 0., atol=1e-14)
    epsilon = 1e-6
    plus = apply_provisional_reliability(csr_matrix(q + epsilon * gradient), ids, view, top_k=1)[0]
    minus = apply_provisional_reliability(csr_matrix(q - epsilon * gradient), ids, view, top_k=1)[0]
    np.testing.assert_allclose((plus.toarray() - minus.toarray()) / (2 * epsilon),
                               derivative[0].toarray(), atol=1e-10)


def test_readout_does_not_mutate_inputs_or_bank():
    source = bank(1); before = source.records(stable_only=False)
    q = csr_matrix([[.2, .8]]); q_data = q.data.copy()
    gradient = csr_matrix([[-.1, .1]]); gradient_data = gradient.data.copy()
    query_provisional_language(q, np.array([0, 10]), source, np.eye(2), np.array([3, 4]),
                               top_k=1, gradients=[gradient])
    np.testing.assert_array_equal(q.data, q_data)
    np.testing.assert_array_equal(gradient.data, gradient_data)
    after = source.records(stable_only=False)
    assert [r['track_id'] for r in before] == [r['track_id'] for r in after]
    np.testing.assert_array_equal(before[0]['prototype'], after[0]['prototype'])


def test_causal_promotion_retraction_and_serialized_query(tmp_path):
    source = bank(1); q = csr_matrix([[0., 1.]])
    def decode(value):
        return query_provisional_language(q, [0, 10], value, np.eye(2), [3, 4], top_k=4)
    before = decode(source)
    source.update_frame(1, [TrackLanguageObservation(10, np.array([0., 1.]))])
    promoted = decode(source)
    np.testing.assert_allclose(promoted[3]['available_mass'], [1.])
    path = tmp_path / 'bank.npz'; source.save(path)
    restored = TrackLanguageBank.load(path)
    np.testing.assert_array_equal(decode(restored)[1], promoted[1])
    restored.retract_frame(1)
    retracted = decode(restored)
    np.testing.assert_array_equal(retracted[0], before[0])
    np.testing.assert_array_equal(retracted[1], before[1])
    np.testing.assert_allclose(retracted[3]['available_mass'], [.5])
    restored.remove_track(10)
    removed = decode(restored)
    assert removed[0].tolist() == [0]
    assert removed[3]['probability'].toarray().tolist() == [[1., 0.]]
