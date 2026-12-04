import numpy as np
import pytest

from gmmapro.outdoor.residual_surface import (
    ResidualSemanticProjector, build_residual_parent_surface,
)


def ellipsoids():
    return dict(component_ids=np.array([3, 1, 2], np.uint64),
                semantic_labels=np.array([10, 0, 0], np.uint16),
                is_free=np.array([False, True, False]),
                means=np.zeros((3, 3)),
                covariances=np.tile(np.diag([25., 1., .0001]), (3, 1, 1)))


def test_metric_parent_grid_preserves_ellipse_but_removes_sample_cap():
    data = ellipsoids()
    result = build_residual_parent_surface(data, spacing_m=.5, extent_sigma=2)
    assert len(result['xyz']) > 25
    assert set(result['component_ids']) == {3}
    assert set(result['labels']) == {10}
    assert np.max(result['xyz'][:, 0]) == 10
    assert np.all(result['xyz'][:, 2] == 0)
    assert np.all((result['xyz'][:, 0] / 10)**2 +
                  (result['xyz'][:, 1] / 2)**2 <= 1.000001)
    assert np.all(np.diff(np.unique(result['xyz'][:, 0])) <= .5)
    for key in result:
        assert np.array_equal(result[key], build_residual_parent_surface(
            {k: v[::-1] for k, v in data.items()}, spacing_m=.5,
            extent_sigma=2)[key])


def test_guard_does_not_silently_coarsen_grid_and_free_semantics_rejected():
    with pytest.raises(ValueError, match='guard exceeded'):
        build_residual_parent_surface(ellipsoids(), spacing_m=.5,
                                      extent_sigma=2, max_samples_per_component=25)
    bad = ellipsoids()
    bad['semantic_labels'][1] = 10
    with pytest.raises(ValueError, match='free components'):
        build_residual_parent_surface(bad, spacing_m=.5, extent_sigma=2)


def test_only_primary_distance_misses_filled_inputs_unchanged():
    projector = ResidualSemanticProjector(dict(
        xyz=np.array([[0., 0., 0.]]), labels=np.array([10]),
        component_ids=np.array([3])))
    query = np.array([[0., 0., 0.], [0., 0., 0.], [0., 0., 0.], [2., 0., 0.]])
    labels = np.array([50, 0, 0, 0], np.uint16)
    distances = np.array([.1, .1, np.inf, np.inf])
    out, distance, stats = projector.apply(query, labels, distances,
                                           max_distance_m=.5)
    assert out.tolist() == [50, 0, 10, 0]
    assert stats == dict(queried=2, recovered=1)
    assert labels.tolist() == [50, 0, 0, 0]
    assert np.isinf(distances[2]) and distance[2] == 0


def test_equidistance_prefers_lower_parent_id_and_is_input_order_invariant():
    surface = dict(xyz=np.array([[.25, 0, 0], [-.25, 0, 0], [0, .25, 0]]),
                   labels=np.array([10, 50, 70]), component_ids=np.array([9, 3, 6]))
    for order in ([0, 1, 2], [2, 1, 0]):
        projector = ResidualSemanticProjector({k: v[order] for k, v in surface.items()})
        out, _, _ = projector.apply(np.zeros((1, 3)), np.zeros(1, np.uint16),
                                    np.array([np.inf]), max_distance_m=.5)
        assert out.tolist() == [50]


def test_empty_surface_and_nonfinite_input_validation():
    data = ellipsoids()
    data['semantic_labels'][:] = 0
    projector = ResidualSemanticProjector(build_residual_parent_surface(
        data, spacing_m=.5, extent_sigma=2))
    out, _, _ = projector.apply(np.zeros((1, 3)), np.zeros(1, np.uint16),
                                np.array([np.inf]), max_distance_m=.5)
    assert out.tolist() == [0]
    with pytest.raises(ValueError):
        projector.apply(np.full((1, 3), np.nan), np.zeros(1, np.uint16),
                        np.array([np.inf]), max_distance_m=.5)
