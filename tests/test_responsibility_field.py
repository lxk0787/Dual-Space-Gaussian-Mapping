import numpy as np
import pytest

from gmmapro.representation import (
    ResponsibilityConfig, ResponsibilityField, ResponsibilityState,
)


def _field(**overrides):
    values = dict(
        enabled=True, minimum_points_per_instance=4,
        minimum_independent_views=2, activation_log_bayes_factor=0.0,
        split_log_bayes_factor=100.0, minimum_mode_separation=.2,
    )
    values.update(overrides)
    return ResponsibilityField(ResponsibilityConfig(**values))


def test_disabled_and_constant_decoder_are_exact_native_top1():
    points = np.array([[0., 0., 2.], [.3, 0., 2.]], np.float32)
    native = {7: 3., 4: 3., 9: 1.}
    disabled = ResponsibilityField()
    labels, scores = disabled.decode(11, points, native)
    np.testing.assert_array_equal(labels, [4, 4])
    np.testing.assert_array_equal(scores, np.full(2, 3. / 7., np.float32))
    field = _field()
    field.observe(
        component_id=11, mean_xyz=[0, 0, 2], covariance_xyz=np.eye(3),
        instance_id=4, points_xyz=points, view_key=1,
    )
    labels2, scores2 = field.decode(11, points, native)
    np.testing.assert_array_equal(labels2, labels)
    np.testing.assert_array_equal(scores2, scores)


def test_free_component_is_rejected_before_any_state_is_created():
    field = _field()
    with pytest.raises(ValueError, match="free Gaussian"):
        field.observe(
            component_id=5, mean_xyz=np.zeros(3), covariance_xyz=np.eye(3),
            instance_id=1, points_xyz=np.zeros((8, 3)), view_key=0,
            is_free=True,
        )
    assert not field.components


def test_multiview_spatial_modes_activate_decode_and_rollback():
    field = _field()
    covariance = np.diag([.04, .04, .04])
    left = np.array([[-.16, y, 2.] for y in (-.02, -.01, .01, .02)])
    right = np.array([[.16, y, 2.] for y in (-.02, -.01, .01, .02)])
    for view in (1, 2):
        field.observe(
            component_id=8, mean_xyz=[0, 0, 2], covariance_xyz=covariance,
            instance_id=3, points_xyz=left, view_key=view, weight=8.,
        )
        state = field.observe(
            component_id=8, mean_xyz=[0, 0, 2], covariance_xyz=covariance,
            instance_id=6, points_xyz=right, view_key=view, weight=8.,
        )
    assert state == ResponsibilityState.ACTIVE
    labels, scores = field.decode(8, np.vstack((left[:1], right[:1])), {3: 1., 6: 1.})
    np.testing.assert_array_equal(labels, [3, 6])
    assert np.all(scores > .5)
    for _ in range(field.config.rollback_contradictions):
        state = field.contradict(8)
    assert state == ResponsibilityState.ROLLED_BACK
    labels, _ = field.decode(8, right[:1], {3: 2., 6: 1.})
    np.testing.assert_array_equal(labels, [3])


def test_lineage_and_instance_merge_preserve_sufficient_statistics():
    field = _field(minimum_independent_views=1)
    points = np.array([[.1, 0, 0], [.11, 0, 0], [.12, 0, 0], [.13, 0, 0]])
    field.observe(
        component_id=10, mean_xyz=np.zeros(3), covariance_xyz=np.eye(3),
        instance_id=9, points_xyz=points, view_key=1, weight=4.,
    )
    field.migrate_lineage(20, (10, 11), mean_xyz=np.zeros(3), covariance_xyz=np.eye(3))
    assert 10 not in field.components and 20 in field.components
    field.merge_instances(9, 2)
    assert 9 not in field.components[20].modes
    assert 2 in field.components[20].modes
    field.migrate_lineage(0, (20,), removed=True)
    assert not field.components


def test_responsibility_array_round_trip_preserves_decode():
    field = _field()
    covariance = np.eye(3) * .04
    for view in (1, 2):
        for instance, x in ((2, -.2), (5, .2)):
            field.observe(
                component_id=3, mean_xyz=[0, 0, 0], covariance_xyz=covariance,
                instance_id=instance,
                points_xyz=np.tile([x, 0, 0], (4, 1)), view_key=view,
                weight=8.,
            )
    arrays = field.to_arrays()
    restored = _field()
    restored.load_arrays(arrays)
    query = np.array([[-.2, 0, 0], [.2, 0, 0]])
    expected = field.decode(3, query, {2: 1., 5: 1.})
    actual = restored.decode(3, query, {2: 1., 5: 1.})
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_allclose(actual[1], expected[1])

