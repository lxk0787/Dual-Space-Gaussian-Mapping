import numpy as np
from scipy.sparse import csr_matrix

from gmmapro.outdoor.field_readout import query_language
from gmmapro.outdoor.object_posterior_readout import query_object_posteriors
from gmmapro.outdoor.provisional_language_readout import ProvisionalLanguageView


class Bank:
    minimum_observations = 2

    def __init__(self, records):
        self.rows = records

    def records(self, *, stable_only=False):
        return [dict(row, prototype=np.array(row['prototype'], copy=True)) for row in self.rows]


def record(track, prototype, count=2):
    return dict(track_id=track, prototype=np.asarray(prototype, float),
                observation_count=count, weight=1.)


def test_raw_cosine_and_object_posterior_pooling_can_disagree():
    source = Bank([record(10, [1., 0.]), record(20, [.68, .733])])
    ids = np.array([0, 10, 20]); q = csr_matrix([[0., .4, .6]])
    view = ProvisionalLanguageView(source)
    raw = query_language(q, ids, view, np.eye(2), np.array([11, 22]))
    posterior = query_object_posteriors(q, ids, source, np.eye(2), np.array([11, 22]), top_k=2)
    assert raw[0].tolist() == [11]
    assert posterior[0].tolist() == [22]


def test_single_object_preserves_cosine_argmax_and_sorted_label_tie_rule():
    source = Bank([record(10, [1., 0.])]); q = csr_matrix([[.25, .75]])
    labels, confidence, _, diagnostic = query_object_posteriors(
        q, [0, 10], source, np.eye(2), [22, 11], top_k=1)
    # Text rows are coupled to their labels before sorting: [1,0] is label 22.
    assert labels.tolist() == [22]
    assert 0 < confidence[0] <= .75
    assert confidence[0] < diagnostic['conditional_posterior'][0]
    np.testing.assert_allclose(confidence[0], diagnostic['class_scores'].max(1)[0], rtol=1e-7)
    np.testing.assert_allclose(diagnostic['class_scores'].sum(1),
                               diagnostic['available_mass'], atol=1e-15)
    tied = Bank([record(10, [1., 1.])])
    output = query_object_posteriors(q, [0, 10], tied, np.eye(2), [22, 11], top_k=1)[0]
    assert output.tolist() == [11]


def test_missing_features_remain_unknown_with_zero_class_mass():
    source = Bank([record(10, [1., 0.])])
    result = query_object_posteriors(csr_matrix([[0., 1.]]), [0, 30], source,
                                     np.eye(2), [1, 2], top_k=1)
    assert result[0].tolist() == [0] and result[1].tolist() == [0.]
    np.testing.assert_array_equal(result[3]['class_scores'], np.zeros((1, 2)))
    np.testing.assert_array_equal(result[3]['available_mass'], [0.])


def test_unconditional_mass_gradient_matches_finite_difference_without_mutation():
    source = Bank([record(10, [1., .2], count=1), record(20, [.1, 1.])])
    ids = np.array([0, 10, 20]); q = csr_matrix([[.1, .45, .45]])
    gradient = csr_matrix([[-.03, .08, -.05]])
    q_before, g_before = q.data.copy(), gradient.data.copy()
    rows_before = source.records(stable_only=False)
    result = query_object_posteriors(q, ids, source, np.eye(2), [1, 2],
                                     top_k=2, gradients=[gradient])
    np.testing.assert_allclose(result[3]['available_mass'], [.675])
    np.testing.assert_allclose(result[3]['class_scores'].sum(1),
                               result[3]['available_mass'], atol=1e-15)
    epsilon = 1e-6
    plus = query_object_posteriors(csr_matrix(q.toarray()+epsilon*gradient.toarray()),
        ids, source, np.eye(2), [1, 2], top_k=2)[3]['class_scores']
    minus = query_object_posteriors(csr_matrix(q.toarray()-epsilon*gradient.toarray()),
        ids, source, np.eye(2), [1, 2], top_k=2)[3]['class_scores']
    np.testing.assert_allclose((plus-minus)/(2*epsilon), result[2][:, :, 0], atol=1e-10)
    np.testing.assert_array_equal(q.data, q_before)
    np.testing.assert_array_equal(gradient.data, g_before)
    after = source.records(stable_only=False)
    for old, new in zip(rows_before, after):
        np.testing.assert_array_equal(old['prototype'], new['prototype'])


def test_query_validation_rejects_bad_vocabularies_and_feature_dimensions():
    source = Bank([record(10, [1., 0.])]); q = csr_matrix([[0., 1.]])
    for labels in ([1, 1], [0, 1], [-1, 2], [1., 2.]):
        try:
            query_object_posteriors(q, [0, 10], source, np.eye(2), labels, top_k=1)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid vocabulary accepted')
    try:
        query_object_posteriors(q, [0, 10], source, np.eye(3), [1, 2, 3], top_k=1)
    except ValueError as error:
        assert 'feature space' in str(error)
    else:
        raise AssertionError('feature dimension mismatch accepted')
