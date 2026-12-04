import time
from dataclasses import replace

import numpy as np

from gmmapro.outdoor import (
    GaussianSemanticConfig,
    GaussianSemanticMap,
    SemanticFrame,
)


class _NativeMap:
    def __init__(self):
        self.events = []

    def drain_lineage_events(self):
        events, self.events = self.events, []
        return events

    def component_statistics(self):
        return {"occupied_components": 0, "free_components": 0}


def test_short_parent_query_matches_legacy_buckets_including_candidate_counts():
    mapper = GaussianSemanticMap(_NativeMap(), GaussianSemanticConfig(
        adaptive_spatial_modes=True, mode_index_cell_m=.5, mode_match_max_distance_m=.5))
    rng = np.random.default_rng(117)
    for i in range(50):
        center = rng.uniform(-2, 2, 3)
        mapper._create_local_mode(1 if i < 10 else 2, i % 2 + 1,
            1., center, np.outer(center, center), 0, np.zeros(3))
    mapper._ensure_mode_index()
    for parent in (1, 2, 99):  # short path, bucket fallback, absent parent
        for query in rng.uniform(-2, 2, (30, 3)):
            base = np.floor(query/.5).astype(int)
            candidate_ids = set()
            for x in range(base[0]-1,base[0]+2):
                for y in range(base[1]-1,base[1]+2):
                    for z in range(base[2]-1,base[2]+2):
                        candidate_ids.update(mapper._mode_spatial_index.get((parent,1,x,y,z),()))
            expected = [i for i in sorted(candidate_ids)
                        if np.linalg.norm(mapper._local_modes[i].center-query)<=.5]
            before = mapper._mode_index_candidates
            actual = mapper._candidate_local_modes(parent, 1, query)
            assert [mode.mode_id for mode in actual] == expected
            assert mapper._mode_index_candidates-before == len(candidate_ids)


class _OccupiedDrainNative(_NativeMap):
    def __init__(self, events, total_drained):
        super().__init__()
        self.occupied_events = list(events)
        self.total_drained = int(total_drained)
        self.occupied_calls = 0

    def drain_occupied_lineage_events(self):
        self.occupied_calls += 1
        events, self.occupied_events = self.occupied_events, []
        total, self.total_drained = self.total_drained, 0
        return events, total

    def drain_lineage_events(self):
        raise AssertionError("occupied-only native drain should take precedence")


class _CountingRegionMigrationMap(GaussianSemanticMap):
    def __init__(self, native_map, config):
        super().__init__(native_map, config)
        self.region_migration_calls = 0

    def _migrate_region_seeds(self, source_component_id, result_component_id):
        self.region_migration_calls += 1
        return super()._migrate_region_seeds(
            source_component_id, result_component_id
        )


class _ScalarReferenceMap(GaussianSemanticMap):
    """Retain the pre-batch candidate matching loop as an executable oracle."""

    def _validate_local_modes(self, components):
        if not self.config.adaptive_spatial_modes:
            return
        floor = self.config.covariance_regularizer
        gate = self.config.support_sigma**2
        for component in sorted(
            components, key=lambda item: int(item["component_id"])
        ):
            component_id = int(component["component_id"])
            inverse = np.linalg.inv(
                np.asarray(component["covariance"], np.float64)
                + np.eye(3) * floor
            )
            mean = np.asarray(component["mean"], np.float64)
            for mode_id in sorted(
                self._parent_mode_ids.get(component_id, set())
            ):
                mode = self._local_modes[mode_id]
                delta = mode.center - mean
                if float(delta @ inverse @ delta) > gate:
                    self._rollback_mode(
                        mode_id, "outside_fused_parent_support"
                    )

    def _reparent_local_mode(self, mode, parent_component_id):
        self._deindex_mode(mode.mode_id)
        mode.parent_component_id = int(parent_component_id)
        mode.revision += 1
        self._index_mode(mode)

    def _best_local_mode_match(
        self,
        parent_component_id,
        class_id,
        weight,
        coordinate_sum,
        outer_sum,
        center,
        mode_moment_cache=None,
    ):
        candidates = self._candidate_local_modes(
            parent_component_id,
            class_id,
            center,
            mode_moment_cache=mode_moment_cache,
        )
        incoming_moments = None
        if candidates:
            incoming_moments = self._incoming_mode_moments(
                weight, coordinate_sum, outer_sum, center
            )
        matches = []
        for mode in candidates:
            mahalanobis, distance = self._mode_match_distance(
                mode,
                weight,
                coordinate_sum,
                outer_sum,
                incoming_moments=incoming_moments,
                mode_moment_cache=mode_moment_cache,
            )
            if (
                mahalanobis <= self.config.mode_match_sigma**2
                and distance <= self.config.mode_match_max_distance_m
            ):
                matches.append((mahalanobis, distance, mode.mode_id, mode))
        return min(matches, key=lambda item: item[:3])[3] if matches else None


class _UncachedReferenceMap(_ScalarReferenceMap):
    """Exercise the scalar formulas while ignoring the transient moment cache."""

    def _candidate_local_modes(
        self,
        parent_component_id,
        class_id,
        center,
        radius_m=None,
        mode_moment_cache=None,
    ):
        return super()._candidate_local_modes(
            parent_component_id, class_id, center, radius_m, None
        )

    def _mode_match_distance(
        self,
        mode,
        weight,
        coordinate_sum,
        outer_sum,
        *,
        incoming_moments=None,
        mode_moment_cache=None,
    ):
        return super()._mode_match_distance(mode, weight, coordinate_sum, outer_sum)

    def _mode_hellinger_squared(self, first, second, mode_moment_cache=None):
        return super()._mode_hellinger_squared(first, second)


def _frame(frame_id):
    pose = np.eye(4, dtype=np.float32)
    pose[1, 3] = float(frame_id)
    return SemanticFrame(
        frame_id=frame_id,
        rgb=np.zeros((2, 2, 3), np.uint8),
        depth_m=np.ones((2, 2), np.float32),
        world_from_camera=pose,
        intrinsics=np.eye(3, dtype=np.float32),
    )


def _sufficient_statistics(points, weights):
    points = np.asarray(points, np.float64)
    weights = np.asarray(weights, np.float64)
    return (
        float(np.sum(weights)),
        np.sum(points * weights[:, None], axis=0),
        np.einsum("ni,nj,n->ij", points, points, weights),
    )


def _snapshot(mapper):
    modes = []
    for mode in sorted(mapper._local_modes.values(), key=lambda item: item.mode_id):
        modes.append(
            (
                mode.mode_id,
                mode.parent_component_id,
                mode.class_id,
                np.float64(mode.weight).tobytes(),
                mode.coordinate_sum.tobytes(),
                mode.outer_sum.tobytes(),
                mode.observations,
                mode.last_frame_id,
                mode.last_update_step,
                mode.view_mask,
                mode.camera_min.tobytes(),
                mode.camera_max.tobytes(),
                mode.state,
                mode.revision,
                mode.rollback_reason,
            )
        )
    return (
        tuple(modes),
        tuple(
            (key, tuple(sorted(value)))
            for key, value in sorted(mapper._mode_spatial_index.items())
        ),
        tuple(sorted(mapper._mode_index_key_by_id.items())),
        tuple(mapper._mode_rollback_events),
        mapper._mode_created,
        mapper._mode_updated,
        mapper._mode_merged,
        mapper._mode_rolled_back,
        mapper._mode_match_candidates,
        mapper._mode_match_mahalanobis_tests,
        mapper._mode_index_queries,
        mapper._mode_index_candidates,
    )


def test_cached_local_mode_integration_is_bitwise_equal_to_uncached_reference():
    config = GaussianSemanticConfig(
        adaptive_spatial_modes=True,
        mode_batch_cell_m=0.20,
        mode_match_max_distance_m=0.45,
        mode_index_cell_m=0.25,
        mode_activation_observations=1,
        mode_activation_view_bins=1,
        mode_min_per_component_class=4,
        mode_max_per_component_class=4,
        mode_merge_max_distance_m=0.40,
        mode_merge_max_hellinger=0.80,
    )
    optimized = GaussianSemanticMap(_NativeMap(), config)
    reference = _UncachedReferenceMap(_NativeMap(), config)
    generator = np.random.default_rng(20260911)
    centers = np.asarray(
        [
            [-0.40, 0.00, 2.0],
            [-0.08, 0.02, 2.0],
            [0.30, -0.02, 2.0],
            [1.20, 0.00, 2.0],
            [1.52, 0.03, 2.0],
        ],
        np.float64,
    )
    base_points = np.concatenate(
        [center + generator.normal(0.0, 0.025, size=(7, 3)) for center in centers]
    )
    component_ids = np.repeat(np.asarray([10, 10, 10, 20, 20], np.uint64), 7)
    labels = np.repeat(np.asarray([1, 1, 1, 2, 2], np.uint16), 7)
    weights = generator.uniform(0.25, 1.25, size=len(base_points)).astype(np.float64)

    for frame_id, offset in enumerate((0.0, 0.035, -0.020, 0.010)):
        points = base_points.copy()
        points[:, 0] += offset
        for mapper in (optimized, reference):
            mapper._integrate_local_modes(
                _frame(frame_id),
                points,
                component_ids,
                labels,
                weights,
            )
    assert _snapshot(optimized) == _snapshot(reference)


def test_batched_matching_matches_scalar_through_fuse_remove_and_rollback():
    config = GaussianSemanticConfig(
        adaptive_spatial_modes=True,
        mode_batch_cell_m=0.15,
        mode_match_max_distance_m=0.36,
        mode_index_cell_m=0.18,
        mode_activation_observations=1,
        mode_activation_view_bins=1,
        mode_min_per_component_class=2,
        mode_max_per_component_class=2,
        mode_merge_max_distance_m=0.30,
        mode_merge_max_hellinger=1.0,
    )
    optimized_native = _NativeMap()
    reference_native = _NativeMap()
    optimized = GaussianSemanticMap(optimized_native, config)
    reference = _ScalarReferenceMap(reference_native, config)
    rng = np.random.default_rng(3219)

    def integrate_pair(frame_id, parents):
        centers = np.asarray(
            [[-0.18, 0.00, 2.0], [0.02, 0.01, 2.0], [0.22, -0.01, 2.0]],
            np.float64,
        )
        points = np.concatenate(
            [center + rng.normal(0.0, 0.018, size=(8, 3)) for center in centers]
        )
        weights = rng.uniform(0.5, 1.2, size=len(points))
        component_ids = np.repeat(np.asarray(parents, np.uint64), 8)
        labels = np.ones(len(points), np.uint16)
        for mapper in (optimized, reference):
            mapper._integrate_local_modes(
                _frame(frame_id), points, component_ids, labels, weights
            )

    integrate_pair(0, (10, 10, 20))
    assert _snapshot(optimized) == _snapshot(reference)

    fuse = {
        "kind": "occupied",
        "op": "fuse",
        "result_id": 30,
        "sources": ({"component_id": 10}, {"component_id": 20}),
    }
    optimized_native.events.append(fuse)
    reference_native.events.append(fuse)
    optimized._consume_lineage()
    reference._consume_lineage()
    assert _snapshot(optimized) == _snapshot(reference)

    integrate_pair(1, (30, 30, 30))
    assert _snapshot(optimized) == _snapshot(reference)

    remove = {
        "kind": "occupied",
        "op": "remove",
        "result_id": 0,
        "sources": ({"component_id": 30},),
    }
    optimized_native.events.append(remove)
    reference_native.events.append(remove)
    optimized._consume_lineage()
    reference._consume_lineage()
    assert optimized._mode_rolled_back > 0
    assert _snapshot(optimized) == _snapshot(reference)


def test_mode_validation_skips_empty_parents_and_matches_legacy_rollback_order(
    monkeypatch,
):
    config = GaussianSemanticConfig(
        adaptive_spatial_modes=True,
        support_sigma=1.0,
        mode_activation_observations=1,
        mode_activation_view_bins=1,
    )
    optimized = GaussianSemanticMap(_NativeMap(), config)
    reference = _ScalarReferenceMap(_NativeMap(), config)
    camera = np.zeros(3, np.float64)

    def add_mode_pair(parent_component_id, center):
        points = np.asarray(
            [center, np.asarray(center) + np.asarray([0.01, 0.01, 0.01])],
            np.float64,
        )
        statistics = _sufficient_statistics(points, [1.0, 1.0])
        created = []
        for mapper in (optimized, reference):
            created.append(
                mapper._create_local_mode(
                    parent_component_id, 1, *statistics, 0, camera
                ).mode_id
            )
        assert created[0] == created[1]
        return created[0]

    parent_30_outside = add_mode_pair(30, [12.0, 0.0, 0.0])
    add_mode_pair(10, [0.0, 0.0, 0.0])
    parent_10_outside = add_mode_pair(10, [2.0, 0.0, 0.0])
    components = [
        {
            "component_id": 30,
            "mean": np.asarray([10.0, 0.0, 0.0]),
            "covariance": np.eye(3) * 0.01,
        },
        {
            "component_id": 20,
            "mean": np.asarray([100.0, 0.0, 0.0]),
            "covariance": np.eye(3) * 0.01,
        },
        {
            "component_id": 10,
            "mean": np.zeros(3),
            "covariance": np.eye(3) * 0.01,
        },
    ]
    inverse = np.linalg.inv
    inverse_calls = 0

    def counting_inverse(matrix):
        nonlocal inverse_calls
        inverse_calls += 1
        return inverse(matrix)

    monkeypatch.setattr(np.linalg, "inv", counting_inverse)
    optimized._validate_local_modes(components)
    optimized_inverse_calls = inverse_calls
    inverse_calls = 0
    reference._validate_local_modes(components)
    reference_inverse_calls = inverse_calls

    assert optimized_inverse_calls == 2
    assert reference_inverse_calls == 3
    assert [event[0] for event in optimized._mode_rollback_events] == [
        parent_10_outside,
        parent_30_outside,
    ]
    assert optimized._mode_rolled_back == 2
    assert _snapshot(optimized) == _snapshot(reference)


def test_empty_region_seed_lineage_fast_path_and_nonempty_free_isolation():
    empty_native = _NativeMap()
    empty_mapper = _CountingRegionMigrationMap(
        empty_native, GaussianSemanticConfig(semantic_region_prototypes=False)
    )
    empty_native.events.extend(
        [
            {
                "kind": "free",
                "op": "fuse",
                "result_id": 90,
                "sources": ({"component_id": 10},),
            },
            {
                "kind": "occupied",
                "op": "fuse",
                "result_id": 20,
                "sources": ({"component_id": 10},),
            },
        ]
    )
    empty_mapper._consume_lineage()
    assert empty_mapper.region_migration_calls == 0
    assert empty_mapper._lineage_events == 2
    assert empty_mapper.last_occupied_lineage_events() == (
        ("fuse", 20, (10,)),
    )

    populated_native = _NativeMap()
    populated = _CountingRegionMigrationMap(
        populated_native,
        GaussianSemanticConfig(semantic_region_prototypes=True),
    )
    camera = np.zeros(3, np.float64)
    seed = populated._upsert_region_seed(
        10,
        3,
        1.0,
        np.asarray([0.0, 0.0, 2.0]),
        np.diag([0.1, 0.1, 4.1]),
        2,
        0,
        0b11,
        camera,
        camera,
    )
    populated_native.events.extend(
        [
            {
                "kind": "free",
                "op": "fuse",
                "result_id": 90,
                "sources": ({"component_id": 10},),
            },
            {
                "kind": "occupied",
                "op": "fuse",
                "result_id": 20,
                "sources": ({"component_id": 10},),
            },
        ]
    )
    populated._consume_lineage()
    assert populated.region_migration_calls == 1
    assert populated._region_seeds[seed.seed_id].parent_component_id == 20
    assert 90 not in populated._region_seed_ids_by_parent
    assert populated.last_occupied_lineage_events() == (("fuse", 20, (10,)),)


def test_all_batched_candidate_scores_are_bitwise_scalar_equal_at_ties_and_gate(
    monkeypatch,
):
    config = GaussianSemanticConfig(
        adaptive_spatial_modes=True,
        mode_activation_observations=1,
        mode_activation_view_bins=1,
        mode_match_max_distance_m=2.0,
        mode_match_sigma=8.0,
        mode_max_per_component_class=128,
    )
    mapper = GaussianSemanticMap(_NativeMap(), config)
    camera = np.asarray([0.0, -2.0, 0.0], np.float64)
    rng = np.random.default_rng(8817)
    for index in range(31):
        center = rng.normal(0.0, 0.2, 3) + np.asarray([0.0, 0.0, 2.0])
        points = center + rng.normal(0.0, 0.04, (5, 3))
        statistics = _sufficient_statistics(points, rng.uniform(0.2, 1.3, 5))
        mapper._create_local_mode(10, 1, *statistics, index, camera)
    # The last two modes have identical moments.  Their exact score tie must
    # continue to select the lower stable mode ID.
    tied = _sufficient_statistics(
        [[0.35, 0.02, 2.0], [0.39, -0.01, 2.03]], [0.8, 1.2]
    )
    first_tie = mapper._create_local_mode(10, 1, *tied, 40, camera)
    mapper._create_local_mode(10, 1, *tied, 41, camera)
    incoming = _sufficient_statistics(
        [[0.31, 0.01, 2.01], [0.37, -0.02, 2.02]], [0.9, 1.1]
    )
    center = incoming[1] / incoming[0]
    cache = {}
    candidate_distances = mapper._candidate_local_mode_distances(
        10, 1, center, mode_moment_cache=cache
    )
    incoming_moments = mapper._incoming_mode_moments(*incoming, center)
    scalar = [
        mapper._mode_match_distance(
            mode,
            *incoming,
            incoming_moments=incoming_moments,
            mode_moment_cache=cache,
        )
        for mode, _ in candidate_distances
    ]
    assert [
        np.float64(distance).tobytes() for _, distance in candidate_distances
    ] == [np.float64(distance).tobytes() for _, distance in scalar]

    solve = np.linalg.solve
    recorded = []

    def recording_solve(matrix, right_hand_side):
        solution = solve(matrix, right_hand_side)
        if np.asarray(matrix).ndim == 3:
            recorded.append(
                (
                    np.asarray(matrix).copy(),
                    np.asarray(right_hand_side).copy(),
                    np.asarray(solution).copy(),
                )
            )
        return solution

    monkeypatch.setattr(np.linalg, "solve", recording_solve)
    chosen = mapper._best_local_mode_match(10, 1, *incoming, center, {})
    assert len(recorded) == 1
    matrices, right_hand_sides, batch_solutions = recorded[0]
    scalar_solutions = np.stack(
        [
            solve(matrix, right_hand_side)
            for matrix, right_hand_side in zip(matrices, right_hand_sides)
        ]
    )
    assert batch_solutions.tobytes() == scalar_solutions.tobytes()
    batch_mahalanobis = [
        float(delta[:, 0] @ solution[:, 0])
        for delta, solution in zip(right_hand_sides, batch_solutions)
    ]
    assert [np.float64(value).tobytes() for value in batch_mahalanobis] == [
        np.float64(mahalanobis).tobytes() for mahalanobis, _ in scalar
    ]
    expected = min(
        (
            mahalanobis,
            distance,
            mode.mode_id,
            mode,
        )
        for (mode, distance), (mahalanobis, _) in zip(candidate_distances, scalar)
        if mahalanobis <= config.mode_match_sigma**2
    )[3]
    assert chosen.mode_id == expected.mode_id
    tied_score = mapper._mode_match_distance(first_tie, *incoming)[0]
    assert any(
        np.float64(tied_score).tobytes() == np.float64(score[0]).tobytes()
        and mode.mode_id != first_tie.mode_id
        for (mode, _), score in zip(candidate_distances, scalar)
    )

    # Exercise both sides of the exact <= threshold without an arbitrary
    # epsilon: walk representable sigma values until squaring brackets score.
    isolated = GaussianSemanticMap(_NativeMap(), config)
    isolated_mode = isolated._create_local_mode(99, 1, *tied, 0, camera)
    isolated_score = isolated._mode_match_distance(isolated_mode, *incoming)[0]
    sigma = np.sqrt(isolated_score)
    below = np.nextafter(sigma, -np.inf)
    while below**2 >= isolated_score:
        below = np.nextafter(below, -np.inf)
    above = np.nextafter(sigma, np.inf)
    while above**2 < isolated_score:
        above = np.nextafter(above, np.inf)
    below_map = GaussianSemanticMap(
        _NativeMap(), replace(config, mode_match_sigma=float(below))
    )
    below_mode = below_map._create_local_mode(99, 1, *tied, 0, camera)
    assert below_mode.mode_id == isolated_mode.mode_id
    assert below_map._best_local_mode_match(99, 1, *incoming, center, {}) is None
    above_map = GaussianSemanticMap(
        _NativeMap(), replace(config, mode_match_sigma=float(above))
    )
    above_mode = above_map._create_local_mode(99, 1, *tied, 0, camera)
    assert (
        above_map._best_local_mode_match(99, 1, *incoming, center, {}).mode_id
        == above_mode.mode_id
    )


def test_moment_cache_revision_keys_survive_update_lineage_and_rollback():
    native = _NativeMap()
    mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            adaptive_spatial_modes=True,
            mode_activation_observations=1,
            mode_activation_view_bins=1,
        ),
    )
    camera = np.asarray([0.0, -2.0, 0.0], np.float64)
    weight, coordinate_sum, outer_sum = _sufficient_statistics(
        [[0.0, 0.0, 2.0], [0.2, 0.1, 2.0]], [0.7, 1.1]
    )
    mode = mapper._create_local_mode(
        10, 1, weight, coordinate_sum, outer_sum, 0, camera
    )
    cache = {}
    before = mapper._cached_mode_moments(mode, cache)
    before_key = (mode.mode_id, mode.revision)

    update_weight, update_sum, update_outer = _sufficient_statistics(
        [[0.25, 0.05, 2.0], [0.3, 0.0, 2.0]], [0.8, 0.6]
    )
    mapper._update_local_mode(mode, update_weight, update_sum, update_outer, 1, camera)
    after_update = mapper._cached_mode_moments(mode, cache)
    update_key = (mode.mode_id, mode.revision)
    uncached_update = mapper._cached_mode_moments(mode)
    assert update_key != before_key
    assert np.array_equal(after_update[0], uncached_update[0])
    assert np.array_equal(after_update[1], uncached_update[1])
    assert not np.array_equal(before[0], after_update[0])

    native.events.append(
        {
            "kind": "occupied",
            "op": "fuse",
            "result_id": 30,
            "sources": ({"component_id": 10},),
        }
    )
    mapper._consume_lineage()
    after_lineage = mapper._cached_mode_moments(mode, cache)
    lineage_key = (mode.mode_id, mode.revision)
    assert lineage_key != update_key
    assert mode.parent_component_id == 30
    assert np.array_equal(after_lineage[0], uncached_update[0])
    assert mode in mapper._candidate_local_modes(
        30, 1, mode.center, mode_moment_cache=cache
    )

    mapper._rollback_mode(mode.mode_id, "performance_test")
    rollback_key = (mode.mode_id, mode.revision)
    mapper._cached_mode_moments(mode, cache)
    assert rollback_key != lineage_key
    assert rollback_key in cache
    assert not mapper._candidate_local_modes(
        30, 1, mode.center, mode_moment_cache=cache
    )


def test_occupied_only_lineage_drain_preserves_total_event_count_and_order():
    occupied_events = [
        {
            "kind": "occupied",
            "op": "add",
            "result_id": 11,
            "sources": (),
        },
        {
            "kind": "occupied",
            "op": "add",
            "result_id": 12,
            "sources": (),
        },
    ]
    native = _OccupiedDrainNative(occupied_events, total_drained=9)
    mapper = GaussianSemanticMap(native, GaussianSemanticConfig())
    mapper._consume_lineage()
    assert native.occupied_calls == 1
    assert mapper._lineage_events == 9
    assert mapper.last_occupied_lineage_events() == (
        ("add", 11, ()),
        ("add", 12, ()),
    )


def test_old_lineage_drain_remains_a_compatible_fallback():
    native = _NativeMap()
    native.events.extend(
        [
            {"kind": "free", "op": "add", "result_id": 91, "sources": ()},
            {
                "kind": "occupied",
                "op": "add",
                "result_id": 13,
                "sources": (),
            },
        ]
    )
    mapper = GaussianSemanticMap(native, GaussianSemanticConfig())
    mapper._consume_lineage()
    assert mapper._lineage_events == 2
    assert mapper.last_occupied_lineage_events() == (("add", 13, ()),)


def test_repeated_mode_match_moment_cache_keeps_results_bitwise_equal(capsys):
    mapper = GaussianSemanticMap(
        _NativeMap(),
        GaussianSemanticConfig(
            adaptive_spatial_modes=True,
            mode_activation_observations=1,
            mode_activation_view_bins=1,
            mode_match_max_distance_m=4.0,
            mode_max_per_component_class=128,
        ),
    )
    camera = np.asarray([0.0, -2.0, 0.0], np.float64)
    modes = []
    for index in range(64):
        x = 0.02 * index
        weight, coordinate_sum, outer_sum = _sufficient_statistics(
            [[x, 0.0, 2.0], [x + 0.05, 0.03, 2.01]], [0.8, 1.2]
        )
        modes.append(
            mapper._create_local_mode(
                10, 1, weight, coordinate_sum, outer_sum, index, camera
            )
        )
    incoming = _sufficient_statistics(
        [[0.55, 0.02, 2.0], [0.62, -0.01, 2.02]], [0.9, 1.1]
    )

    start = time.perf_counter()
    uncached = []
    for _ in range(12):
        for mode in modes:
            uncached.append(mapper._mode_match_distance(mode, *incoming))
    uncached_seconds = time.perf_counter() - start

    cache = {}
    incoming_moments = mapper._incoming_mode_moments(*incoming)
    start = time.perf_counter()
    cached = []
    for _ in range(12):
        for mode in modes:
            cached.append(
                mapper._mode_match_distance(
                    mode,
                    *incoming,
                    incoming_moments=incoming_moments,
                    mode_moment_cache=cache,
                )
            )
    cached_seconds = time.perf_counter() - start

    assert [
        tuple(np.float64(value).tobytes() for value in pair) for pair in cached
    ] == [tuple(np.float64(value).tobytes() for value in pair) for pair in uncached]
    assert len(cache) == len(modes)
    print(
        "local-mode moment microbenchmark: "
        f"uncached={uncached_seconds:.6f}s cached={cached_seconds:.6f}s "
        f"modes={len(modes)} repetitions=12"
    )
    assert "local-mode moment microbenchmark" in capsys.readouterr().out


def test_batched_mode_match_microbenchmark_keeps_results_bitwise_equal(capsys):
    config = GaussianSemanticConfig(
        adaptive_spatial_modes=True,
        mode_activation_observations=1,
        mode_activation_view_bins=1,
        mode_match_max_distance_m=4.0,
        mode_max_per_component_class=128,
    )
    mapper = GaussianSemanticMap(_NativeMap(), config)
    reference = _ScalarReferenceMap(_NativeMap(), config)
    camera = np.asarray([0.0, -2.0, 0.0], np.float64)
    for index in range(64):
        x = 0.02 * index
        weight, coordinate_sum, outer_sum = _sufficient_statistics(
            [[x, 0.0, 2.0], [x + 0.05, 0.03, 2.01]], [0.8, 1.2]
        )
        for target in (mapper, reference):
            target._create_local_mode(
                10, 1, weight, coordinate_sum, outer_sum, index, camera
            )
    incoming = _sufficient_statistics(
        [[0.55, 0.02, 2.0], [0.62, -0.01, 2.02]], [0.9, 1.1]
    )
    center = incoming[1] / incoming[0]

    start = time.perf_counter()
    scalar = [
        reference._best_local_mode_match(10, 1, *incoming, center, {})
        for _ in range(50)
    ]
    scalar_seconds = time.perf_counter() - start

    start = time.perf_counter()
    batched = [
        mapper._best_local_mode_match(10, 1, *incoming, center, {})
        for _ in range(50)
    ]
    batched_seconds = time.perf_counter() - start

    assert [mode.mode_id for mode in batched] == [mode.mode_id for mode in scalar]
    assert mapper._mode_match_candidates == reference._mode_match_candidates
    assert (
        mapper._mode_match_mahalanobis_tests
        == reference._mode_match_mahalanobis_tests
    )
    print(
        "local-mode batch microbenchmark: "
        f"scalar={scalar_seconds:.6f}s batched={batched_seconds:.6f}s "
        "modes=64 repetitions=50"
    )
    assert "local-mode batch microbenchmark" in capsys.readouterr().out
