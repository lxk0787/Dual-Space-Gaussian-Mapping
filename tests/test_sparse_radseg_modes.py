import numpy as np

from gmmapro.semantics import SparseRADSegModeBank, SparseRADSegModeConfig


def test_local_radseg_mode_repairs_only_the_confident_part_of_merged_object():
    bank = SparseRADSegModeBank(SparseRADSegModeConfig(
        enabled=True,
        voxel_m=0.05,
        minimum_confidence=0.5,
        minimum_views=2,
        minimum_cells_per_mode=2,
        maximum_modes_per_object_class=2,
        support_sigma=2.5,
        override_minimum_score=0.4,
        override_margin=0.1,
    ))
    # One OVI object is globally called toilet (2), but a persistent local
    # mirror (3) region occupies the right side.  RADSeg features themselves
    # are discarded; only class/confidence and spatial moments enter.
    points = np.asarray([
        [0.95, -0.03, 0.0], [0.95, 0.03, 0.0],
        [1.05, -0.03, 0.0], [1.05, 0.03, 0.0],
    ], np.float32)
    objects = np.ones(len(points), np.uint32)
    classes = np.full((len(points), 1), 3, np.uint16)
    confidence = np.full((len(points), 1), 0.9, np.float32)
    occupied = np.ones(len(points), bool)
    assert bank.observe(
        points, objects, classes, confidence, occupied, view_key=1
    ) == 0
    assert bank.observe(
        points, objects, classes, confidence, occupied, view_key=2
    ) > 0

    query = np.asarray([[0.0, 0.0, 0.0], [1.05, 0.03, 0.0]], np.float32)
    labels = bank.decode(query, np.ones(2, np.uint32), {1: 2})
    assert labels.tolist() == [2, 3]


def test_free_support_cannot_create_semantic_modes():
    bank = SparseRADSegModeBank(SparseRADSegModeConfig(
        enabled=True, minimum_views=1, minimum_cells_per_mode=2
    ))
    points = np.asarray([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], np.float32)
    bank.observe(
        points,
        np.ones(2, np.uint32),
        np.ones((2, 1), np.uint16),
        np.ones((2, 1), np.float32),
        np.zeros(2, bool),
        view_key=1,
    )
    stats = bank.statistics()
    assert stats["semantic_mode_components"] == 0
    assert stats["semantic_mode_free_rejections"] == 2


def test_topk_evidence_is_order_deterministic():
    config = SparseRADSegModeConfig(
        enabled=True,
        minimum_views=1,
        minimum_cells_per_mode=2,
        maximum_modes_per_object_class=2,
    )
    points = np.asarray([
        [0.01, 0.01, 0.0], [0.06, 0.01, 0.0],
        [0.11, 0.01, 0.0], [0.16, 0.01, 0.0],
    ], np.float32)
    outputs = []
    for order in (np.arange(4), np.arange(4)[::-1]):
        bank = SparseRADSegModeBank(config)
        bank.observe(
            points[order], np.ones(4, np.uint32),
            np.full((4, 1), 5, np.uint16),
            np.full((4, 1), 0.8, np.float32),
            np.ones(4, bool), view_key=1,
        )
        outputs.append(bank.decode(points, np.ones(4, np.uint32), {1: 2}))
    np.testing.assert_array_equal(outputs[0], outputs[1])


def test_sparse_semantic_mode_serialization_round_trip():
    config = SparseRADSegModeConfig(
        enabled=True,
        voxel_m=0.05,
        minimum_views=2,
        minimum_cells_per_mode=2,
        maximum_modes_per_object_class=2,
        override_minimum_score=0.4,
        override_margin=0.1,
    )
    bank = SparseRADSegModeBank(config)
    points = np.asarray([
        [0.95, -0.03, 0.0], [0.95, 0.03, 0.0],
        [1.05, -0.03, 0.0], [1.05, 0.03, 0.0],
    ], np.float32)
    for view in (1, 2):
        bank.observe(
            points, np.ones(4, np.uint32),
            np.full((4, 1), 3, np.uint16),
            np.full((4, 1), 0.9, np.float32),
            np.ones(4, bool), view_key=view,
        )
    query = np.asarray([[0.0, 0.0, 0.0], [1.05, 0.03, 0.0]], np.float32)
    expected = bank.decode(query, np.ones(2, np.uint32), {1: 2})
    restored = SparseRADSegModeBank(config)
    restored.load_arrays(bank.to_arrays())
    actual = restored.decode(query, np.ones(2, np.uint32), {1: 2})
    np.testing.assert_array_equal(actual, expected)
    assert restored.byte_accounting() == bank.byte_accounting()
    assert restored.statistics()["semantic_mode_components"] > 0


def test_vectorized_decode_matches_scalar_reference_exactly():
    config = SparseRADSegModeConfig(
        enabled=True, voxel_m=.05, minimum_views=2,
        minimum_cells_per_mode=2, maximum_modes_per_object_class=3,
        override_minimum_score=.4, override_margin=.1,
    )
    bank = SparseRADSegModeBank(config)
    centers = ((1, 3, -1.0), (1, 4, 1.0), (2, 5, .25))
    points = []
    objects = []
    classes = []
    for object_id, class_id, center in centers:
        for dx, dy in ((-.08, -.03), (-.02, .03), (.04, -.03), (.10, .03)):
            points.append((center + dx, dy, .02 * class_id))
            objects.append(object_id); classes.append((class_id,))
    points = np.asarray(points, np.float32)
    for view in (1, 2):
        bank.observe(
            points, np.asarray(objects, np.uint32), np.asarray(classes, np.uint16),
            np.full((len(points), 1), .9, np.float32), np.ones(len(points), bool),
            view_key=view,
        )

    rng = np.random.default_rng(19)
    query = rng.uniform(-1.5, 1.5, size=(1200, 3)).astype(np.float32)
    query[:, 1:] *= .15
    query_objects = rng.choice(np.asarray((0, 1, 2, 3), np.uint32), len(query))
    native = {1: 2, 2: 6, 3: 7}

    expected = np.asarray([native.get(int(value), 0) for value in query_objects], np.uint16)
    modes = {}
    for (object_id, class_id), mixture in sorted(bank._mixtures.items()):
        for record in mixture.records(class_id, config.covariance_floor_m):
            covariance = bank._covariance(record)
            modes.setdefault(object_id, []).append((
                class_id, np.asarray(record["mean"], np.float64),
                np.linalg.inv(covariance),
            ))
    for index, (point, object_id) in enumerate(zip(query, query_objects)):
        scores = {}
        for class_id, mean, inverse in modes.get(int(object_id), ()):
            delta = point - mean
            distance = float(delta @ inverse @ delta)
            if distance <= config.support_sigma ** 2:
                scores[class_id] = max(scores.get(class_id, 0.0), np.exp(-.5 * distance))
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        if not ranked:
            continue
        winner, score = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        if score >= config.override_minimum_score and score - runner_up >= config.override_margin:
            expected[index] = winner
    actual = bank.decode(query, query_objects, native)
    np.testing.assert_array_equal(actual, expected)


def test_confidence_bayes_keeps_object_prior_against_weak_local_mode():
    bank = SparseRADSegModeBank(SparseRADSegModeConfig(
        enabled=True, minimum_views=1, minimum_cells_per_mode=2,
        maximum_modes_per_object_class=2, decode_policy="confidence_bayes",
        override_minimum_score=.4, override_minimum_posterior=.5,
        override_bayes_factor=5.0,
    ))
    points = np.asarray([
        [-.04, -.02, 0.], [.04, -.02, 0.],
        [-.04, .02, 0.], [.04, .02, 0.],
    ], np.float32)
    objects = np.ones(4, np.uint32)
    # Class 3 is a slightly stronger local winner at the same location, but its
    # evidence ratio is far below the declared 5x requirement over OVI class 2.
    classes = np.column_stack((
        np.full(4, 2, np.uint16), np.full(4, 3, np.uint16)
    ))
    confidence = np.column_stack((
        np.full(4, .5, np.float32), np.full(4, .6, np.float32)
    ))
    bank.observe(
        points, objects, classes, confidence, np.ones(4, bool), view_key=1,
    )
    labels = bank.decode(points, objects, {1: 2})
    assert labels.tolist() == [2, 2, 2, 2]
    assert bank.statistics()["semantic_mode_prior_preservations"] > 0


def test_confidence_bayes_overrides_only_with_decisive_spatial_evidence():
    bank = SparseRADSegModeBank(SparseRADSegModeConfig(
        enabled=True, voxel_m=.05, minimum_views=1,
        minimum_cells_per_mode=2, maximum_modes_per_object_class=2,
        decode_policy="confidence_bayes", override_minimum_score=.4,
        override_minimum_posterior=.5, override_bayes_factor=5.0,
    ))
    base_points = np.asarray([
        [-1.04, -.02, 0.], [-.96, -.02, 0.],
        [-1.04, .02, 0.], [-.96, .02, 0.],
    ], np.float32)
    detail_points = np.asarray([
        [.96, -.02, 0.], [1.04, -.02, 0.],
        [.96, .02, 0.], [1.04, .02, 0.],
    ], np.float32)
    points = np.concatenate((base_points, detail_points))
    objects = np.ones(8, np.uint32)
    bank.observe(
        base_points, np.ones(4, np.uint32), np.full((4, 1), 2, np.uint16),
        np.full((4, 1), .9, np.float32), np.ones(4, bool), view_key=1,
    )
    bank.observe(
        detail_points, np.ones(4, np.uint32), np.full((4, 1), 3, np.uint16),
        np.full((4, 1), .9, np.float32), np.ones(4, bool), view_key=1,
    )
    labels = bank.decode(points, objects, {1: 2})
    assert labels[:4].tolist() == [2, 2, 2, 2]
    assert labels[4:].tolist() == [3, 3, 3, 3]
