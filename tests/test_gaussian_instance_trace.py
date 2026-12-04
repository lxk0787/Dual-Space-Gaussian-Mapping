import numpy as np

from gmmapro.tracking import (
    GaussianInstanceTrace,
    GaussianInstanceTraceConfig,
)


def test_shared_component_is_not_positive_identity_evidence():
    trace = GaussianInstanceTrace(GaussianInstanceTraceConfig(enabled=True, window=5))
    conditioned = trace.condition_frame((
        ((10, 1.0), (11, 1.0)),
        ((10, 1.0), (12, 1.0)),
    ))
    assert conditioned == (((11, 1.0),), ((12, 1.0),))
    assert trace.last_current_purity[10] == 0.0
    assert trace.last_current_purity[11] == 1.0


def test_cross_view_distribution_is_bounded_and_reversible():
    trace = GaussianInstanceTrace(GaussianInstanceTraceConfig(enabled=True, window=2))
    trace.observe_frame(0, (((10, 1.0),),), (1,))
    trace.observe_frame(1, (((10, 1.0),),), (2,))
    assert trace.historical_distribution(10) == {1: 0.5, 2: 0.5}
    assert trace.historical_purity(10) == 0.0
    assert trace.condition_frame((((10, 1.0),),)) == ((),)

    trace.withdraw_instance(2)
    assert trace.historical_distribution(10) == {1: 1.0}
    assert trace.condition_frame((((10, 1.0),),)) == (((10, 1.0),),)

    trace.observe_frame(2, (((10, 1.0),),), (3,))
    assert [frame for frame, _ in trace._history[10]] == [0, 2]


def test_lineage_and_instance_merge_are_deterministic():
    trace = GaussianInstanceTrace(GaussianInstanceTraceConfig(enabled=True, window=5))
    trace.observe_frame(0, (((10, 2.0), (20, 1.0)),), (7,))
    trace.observe_frame(1, (((10, 1.0),), ((20, 1.0),)), (7, 8))
    trace.migrate_component_events(((30, (20, 10)),))
    assert sorted(trace._history) == [30]
    assert [frame for frame, _ in trace._history[30]] == [0, 1]
    assert trace.historical_distribution(30) == {7: 0.75, 8: 0.25}

    trace.merge_instances(8, 7)
    assert trace.historical_distribution(30) == {7: 1.0}
    trace.migrate_component_events(((0, (30,)),))
    assert trace._history == {}


def test_serialization_roundtrip_preserves_sparse_distribution():
    config = GaussianInstanceTraceConfig(enabled=True, window=3)
    original = GaussianInstanceTrace(config)
    original.observe_frame(4, (((7, 1.0),), ((7, 3.0), (9, 2.0))), (2, 5))
    original.observe_frame(6, (((9, 1.0),),), (5,))

    restored = GaussianInstanceTrace(config)
    restored.load_arrays(original.to_arrays())
    assert restored.to_arrays().keys() == original.to_arrays().keys()
    for key, values in original.to_arrays().items():
        np.testing.assert_allclose(restored.to_arrays()[key], values)
    assert restored.byte_accounting() > 0


def test_top_k_distribution_and_pair_overlap_are_bounded():
    trace = GaussianInstanceTrace(GaussianInstanceTraceConfig(
        enabled=True, window=3, maximum_instances=2,
    ))
    trace.observe_frame(
        0,
        (((7, 4.0),), ((7, 3.0),), ((7, 2.0),)),
        (10, 20, 30),
    )
    distribution = trace.historical_distribution(7)
    assert list(distribution) == [10, 20]
    assert np.isclose(sum(distribution.values()), 1.0)
    assert trace.instance_signature(30) == {}

    trace.observe_frame(1, (((8, 1.0),), ((8, 1.0),)), (10, 20))
    assert trace.pair_overlap(10, 20) > 0.0
    assert trace.pair_overlap(10, 99) == 0.0


def test_signature_tolerates_component_retired_after_key_snapshot():
    class RetiredAfterSnapshot(dict):
        def __iter__(self):
            keys = tuple(super().keys())
            self.clear()
            return iter(keys)

    trace = GaussianInstanceTrace(GaussianInstanceTraceConfig(enabled=True))
    trace._history = RetiredAfterSnapshot({10: [(0, {7: 1.0})]})
    assert trace.instance_signature(7) == {}
