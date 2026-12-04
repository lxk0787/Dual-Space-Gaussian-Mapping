import numpy as np
from scipy.spatial import cKDTree

from gmmapro.representation.incremental_instance_gmm import (
    IncrementalObjectMixture,
    WeightedSurfaceCell,
)


def _cell(point, weight=1.0):
    return WeightedSurfaceCell(
        np.asarray(point, np.float64), np.eye(3, dtype=np.float64) * 1.0e-6, weight
    )


def _partition_distortion(members, groups):
    total = 0.0
    for keys in groups:
        weights = np.asarray([members[key].weight for key in keys], np.float64)
        points = np.asarray([members[key].mean for key in keys], np.float64)
        center = np.average(points, axis=0, weights=weights)
        total += float(np.sum(weights * np.sum((points - center) ** 2, axis=1)))
    return total


def _mixture_with_separated_components(component_count=10):
    mixture = IncrementalObjectMixture(minimum_cells=2)
    for index in range(component_count):
        component = mixture._new_component()
        key = (index,)
        component.add(key, _cell((10.0 * index, 0.0, 0.0)))
        mixture._membership[key] = component.component_id
        mixture._components.append(component)
    mixture._target = component_count
    return mixture


def test_next_batch_refreshes_mean_stale_tree_before_new_cell_assignment():
    mixture = _mixture_with_separated_components()
    assert mixture._nearest_component_id(np.zeros(3)) == 1
    stale_tree = mixture._component_tree

    # Simulate one frame's moment-only update.  The tenth component moves from
    # x=90 to x=.1, outside the old tree's top-eight shortlist for x=.1.
    mixture.upsert((9,), _cell((0.1, 0.0, 0.0)))
    assert mixture._component_tree is stale_tree
    assert mixture._component_tree_moments_dirty

    # The next frame boundary discards the stale shortlist exactly once.  Its
    # first new cell then rebuilds lazily and joins the true nearest component.
    assert mixture.begin_update_batch()
    assert mixture._component_tree is None
    mixture.upsert((10,), _cell((0.1, 0.0, 0.0)))
    assert mixture._membership[(10,)] == 10
    assert mixture._component_tree_moments_dirty
    assert mixture.begin_update_batch()
    assert not mixture.begin_update_batch()


def test_nonempty_remove_marks_component_tree_for_next_batch_refresh():
    mixture = _mixture_with_separated_components()
    first = mixture._components[0]
    first.add((100,), _cell((2.0, 0.0, 0.0)))
    mixture._membership[(100,)] = first.component_id
    assert mixture._nearest_component_id(np.zeros(3)) == first.component_id
    stale_tree = mixture._component_tree

    mixture.remove((0,))
    assert first.members
    assert mixture._component_tree is stale_tree
    assert mixture._component_tree_moments_dirty
    assert mixture.begin_update_batch()
    assert mixture._component_tree is None


def test_interrupted_batch_keeps_mean_refresh_pending_for_retry():
    mixture = _mixture_with_separated_components()
    mixture._nearest_component_id(np.zeros(3))
    try:
        mixture.upsert((9,), _cell((0.1, 0.0, 0.0)))
        raise RuntimeError("simulated caller failure after moment mutation")
    except RuntimeError:
        pass

    # No successful end-of-batch callback is required.  The next attempted
    # batch observes the mutation-time dirty flag and drops the stale index.
    assert mixture._component_tree_moments_dirty
    assert mixture.begin_update_batch()
    assert mixture._component_tree is None


def test_weighted_split_refinement_is_deterministic_and_non_increasing():
    # The weak diagonal bridge makes the principal-axis seed imperfect while
    # preserving an unambiguous deterministic two-means solution.
    points = [
        (-1.0, -0.30, 0.0), (-1.0, -0.10, 0.0),
        (-1.0, 0.10, 0.0), (-1.0, 0.30, 0.0),
        (1.0, -0.30, 0.0), (1.0, -0.10, 0.0),
        (1.0, 0.10, 0.0), (1.0, 0.30, 0.0),
        (-0.15, -0.9, 0.0), (0.15, 0.9, 0.0),
    ]
    members = {
        (index,): _cell(point, weight=1.0 + (index % 3))
        for index, point in enumerate(points)
    }
    component = IncrementalObjectMixture(
        minimum_cells=2, split_refinement_steps=3
    )
    for key in reversed(sorted(members)):
        component.upsert(key, members[key])
    root = component._components[0]
    seeded = component._stable_weighted_split(root, minimum_cells=2)
    assert seeded is not None
    refined = component._refine_weighted_split(
        members, seeded[0], seeded[1], steps=3
    )
    repeated = component._refine_weighted_split(
        dict(reversed(list(members.items()))), seeded[0], seeded[1], steps=3
    )
    assert refined == repeated
    assert _partition_distortion(members, refined) <= (
        _partition_distortion(members, seeded) + 1.0e-12
    )


def test_incremental_refined_mixture_is_order_deterministic():
    points = [
        (x, y, 0.02 * ((x_index + y_index) % 2))
        for x_index, x in enumerate(np.linspace(-1.0, 1.0, 8))
        for y_index, y in enumerate(np.linspace(-0.4, 0.4, 4))
    ]
    observations = [((index,), _cell(point, 1.0 + index % 4))
                    for index, point in enumerate(points)]
    mixtures = []
    for sequence in (observations, list(reversed(observations))):
        mixture = IncrementalObjectMixture(
            minimum_cells=4, split_refinement_steps=3
        )
        for key, cell in sequence:
            mixture.upsert(key, cell)
        mixture.set_target(4)
        mixtures.append(mixture)
    np.testing.assert_allclose(
        mixtures[0].records(7, 0.01)["mean"],
        mixtures[1].records(7, 0.01)["mean"],
        rtol=0.0,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        mixtures[0].records(7, 0.01)["covariance_upper"],
        mixtures[1].records(7, 0.01)["covariance_upper"],
        rtol=0.0,
        atol=1.0e-12,
    )


def test_cropformer_barrier_keeps_one_object_as_multiple_gaussians():
    barrier = np.column_stack((
        np.zeros(9), np.linspace(-0.4, 0.4, 9), np.zeros(9)
    ))
    mixture = IncrementalObjectMixture(
        minimum_cells=2,
        boundary_barrier_radius_m=0.08,
    )
    mixture.set_boundary_barriers(barrier)
    points = [
        (-0.30, -0.12, 0.0), (-0.30, 0.12, 0.0),
        (0.30, -0.12, 0.0), (0.30, 0.12, 0.0),
    ]
    for index, point in enumerate(points):
        mixture.upsert((index,), _cell(point))

    # The two lobes share the same semantic/object label, but the GMM is a
    # topology-preserving union.  A budget reduction may not bridge the visual
    # boundary into one broad ellipsoid.
    assert mixture.component_count == 2
    assert mixture.set_target(1) == 0
    assert mixture.component_count == 2
    assert set(mixture.records(9, 0.01)["label"].tolist()) == {9}
    stats = mixture.boundary_statistics()
    assert stats["rejected_assignments"] >= 1
    assert stats["rejected_merges"] >= 1


def test_no_barrier_preserves_legacy_single_component_behavior():
    mixture = IncrementalObjectMixture(minimum_cells=2)
    for index, x in enumerate((-0.3, -0.2, 0.2, 0.3)):
        mixture.upsert((index,), _cell((x, 0.0, 0.0)))
    assert mixture.component_count == 1


def test_shared_boundary_index_is_reused_without_per_object_rebuild():
    points = np.ascontiguousarray(np.column_stack((
        np.zeros(2000), np.linspace(-2.0, 2.0, 2000), np.zeros(2000)
    )))
    tree = cKDTree(points)
    mixtures = [
        IncrementalObjectMixture(minimum_cells=2, boundary_barrier_radius_m=.06)
        for _ in range(20)
    ]
    for mixture in mixtures:
        mixture.set_boundary_barriers(points, tree)
        assert mixture._boundary_tree is tree
        assert np.shares_memory(mixture._boundary_barriers, points)


def test_constrained_ward_merge_uses_first_legal_cost_order_candidate():
    mixture = IncrementalObjectMixture(
        minimum_cells=2, boundary_barrier_radius_m=.08
    )
    barrier = np.column_stack((
        np.zeros(21), np.linspace(-.2, .2, 21), np.zeros(21)
    ))
    mixture.set_boundary_barriers(barrier)
    for component_id, point in enumerate(((-.3, 0., 0.), (.3, 0., 0.), (.3, 1., 0.))):
        component = mixture._new_component()
        key = (component_id,)
        component.add(key, _cell(point))
        mixture._membership[key] = component.component_id
        mixture._components.append(component)

    # The cheapest unconstrained pair crosses x=0; the next Ward candidate is
    # the two components on the positive side and must be selected exactly.
    assert mixture._merge_once()
    means = sorted(tuple(np.round(item.mean, 6)) for item in mixture._components)
    assert means == [(-.3, 0., 0.), (.3, .5, 0.)]
    assert mixture.boundary_statistics()["rejected_merges"] == 1


def test_oriented_plane_rejects_crossing_but_not_parallel_motion():
    mixture = IncrementalObjectMixture(
        minimum_cells=2,
        boundary_barrier_radius_m=.12,
        boundary_plane_side_epsilon_m=.01,
        boundary_crossing_penalty=3.0,
    )
    mixture.set_boundary_barriers(
        np.asarray([[0., 0., 0.]]),
        normals_xyz=np.asarray([[1., 0., 0.]]),
        strengths=np.asarray([.9]),
    )
    assert mixture._segment_boundary_score(
        np.asarray([-.2, 0., 0.]), np.asarray([.2, 0., 0.])
    ) == .9
    assert mixture._segment_boundary_score(
        np.asarray([.03, -.2, 0.]), np.asarray([.03, .2, 0.])
    ) == 0.0
    # Touching the local plane is not evidence that two positive surface
    # centers occupy opposite sides of it.
    assert mixture._segment_boundary_score(
        np.asarray([0., -.2, 0.]), np.asarray([0., .2, 0.])
    ) == 0.0


def test_soft_oriented_boundary_preserves_target_budget():
    mixture = IncrementalObjectMixture(
        minimum_cells=1 + 1,
        boundary_barrier_radius_m=.21,
        boundary_plane_side_epsilon_m=.01,
        boundary_crossing_penalty=3.0,
    )
    mixture.set_boundary_barriers(
        np.asarray([[0., 0., 0.]]),
        normals_xyz=np.asarray([[1., 0., 0.]]),
        strengths=np.asarray([1.]),
    )
    for component_id, point in enumerate(((-.3, 0., 0.), (.3, 0., 0.), (.3, .7, 0.))):
        component = mixture._new_component()
        key = (component_id,)
        component.add(key, _cell(point))
        mixture._membership[key] = component.component_id
        mixture._components.append(component)

    # The first merge stays on one side of the plane.  When the hard target
    # leaves no legal alternative, the finite penalty permits one explicit
    # crossing rather than exceeding the budget or stealing another object's
    # allocation.
    assert mixture._merge_once()
    assert mixture._merge_once()
    assert mixture.component_count == 1
    stats = mixture.boundary_statistics()
    assert stats["soft_merge_avoids"] == 1
    assert stats["soft_merge_crossings"] == 1


def test_hard_boundary_birth_and_soft_budget_merge_are_independent():
    mixture = IncrementalObjectMixture(
        minimum_cells=2,
        boundary_barrier_radius_m=.21,
        boundary_plane_side_epsilon_m=.01,
        boundary_crossing_penalty=3.0,
        boundary_soft_assignments=False,
    )
    mixture.set_boundary_barriers(
        np.asarray([[0., 0., 0.]]),
        normals_xyz=np.asarray([[1., 0., 0.]]),
        strengths=np.asarray([1.]),
    )
    mixture.upsert((0,), _cell((-.3, 0., 0.)))
    mixture.upsert((1,), _cell((.3, 0., 0.)))
    assert mixture.component_count == 2
    assert mixture.boundary_statistics()["rejected_assignments"] == 1

    # The per-object target remains authoritative: after topology-safe birth,
    # the finite merge penalty can relax the weakest unavoidable cut.
    assert mixture.set_target(1) == 1
    assert mixture.component_count == 1
    assert mixture.boundary_statistics()["soft_merge_crossings"] == 1


def test_oriented_boundary_split_precedes_unconstrained_pca_axis():
    mixture = IncrementalObjectMixture(
        minimum_cells=2,
        split_refinement_steps=3,
        boundary_barrier_radius_m=.25,
        boundary_plane_side_epsilon_m=.01,
        boundary_crossing_penalty=3.0,
        boundary_oriented_splits=True,
    )
    # The dominant variance is y, so ordinary PCA would split top/bottom.
    # The persistent local plane instead preserves the left/right entity seam.
    points = [
        (-.02, -3., 0.), (.02, -3., 0.),
        (-.02, -1., 0.), (.02, -1., 0.),
        (-.02, -.1, 0.), (.02, -.1, 0.),
        (-.02, .1, 0.), (.02, .1, 0.),
        (-.02, 1., 0.), (.02, 1., 0.),
        (-.02, 3., 0.), (.02, 3., 0.),
    ]
    for index, point in enumerate(points):
        mixture.upsert((index,), _cell(point))
    mixture.set_boundary_barriers(
        np.asarray([[0., 0., 0.]]),
        normals_xyz=np.asarray([[1., 0., 0.]]),
        strengths=np.asarray([1.]),
    )
    assert mixture.set_target(2) == 1
    assert mixture.component_count == 2
    for component in mixture._components:
        signs = {
            np.sign(cell.mean[0]) for cell in component.members.values()
        }
        assert len(signs) == 1
    assert mixture.boundary_statistics()["oriented_splits"] == 1
