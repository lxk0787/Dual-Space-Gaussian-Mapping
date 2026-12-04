import numpy as np
import pytest

from gmmapro.outdoor.local_core_refinement import refine_local_cores


def test_no_local_override_is_exact_identity_even_when_tracks_span_cores():
    core = np.array([1, 1, 2, 2, 0])
    tracks = np.array([3, 7, 3, 7, 0])
    result = refine_local_cores(core, tracks, tracks)
    np.testing.assert_array_equal(result.instance_ids, core)
    assert not result.changed.any()


def test_only_accepted_point_recovers_existing_core():
    core = np.array([1, 1, 2, 2, 3])
    base = np.array([10, 10, 20, 20, 30])
    local = np.array([20, 10, 20, 20, 30])
    result = refine_local_cores(core, base, local)
    np.testing.assert_array_equal(result.instance_ids, [2, 1, 2, 2, 3])
    np.testing.assert_array_equal(core, [1, 1, 2, 2, 3])
    assert result.statistics['changed_points'] == 1


def test_ambiguous_track_does_not_merge_its_existing_cores():
    result = refine_local_cores(np.array([1, 2, 3, 4]),
                                np.array([10, 20, 20, 30]),
                                np.array([20, 20, 20, 30]))
    np.testing.assert_array_equal(result.instance_ids, [1, 2, 3, 4])
    assert result.statistics['ambiguous_core_abstentions'] == 1


def test_new_track_has_one_id_for_all_local_support_not_one_per_parent():
    result = refine_local_cores(np.array([1, 2, 3, 3]),
                                np.array([10, 20, 30, 30]),
                                np.array([80, 80, 90, 30]))
    np.testing.assert_array_equal(result.instance_ids, [4, 4, 5, 3])
    assert result.statistics['new_publication_ids'] == 2


def test_free_background_unknown_and_auxiliary_regions_are_never_assigned():
    auxiliary = 1 << 40
    core = np.array([0, 1, 2, 3])
    result = refine_local_cores(core, np.array([1, 0, 2, 3]),
                                np.array([10, 10, 0, auxiliary]))
    np.testing.assert_array_equal(result.instance_ids, core)


def test_point_order_does_not_change_publication_ids():
    core = np.array([1, 2, 3, 3])
    base = np.array([10, 20, 30, 30])
    local = np.array([90, 80, 90, 30])
    order = np.array([3, 2, 0, 1])
    a = refine_local_cores(core, base, local).instance_ids
    b = refine_local_cores(core[order], base[order], local[order]).instance_ids
    np.testing.assert_array_equal(a[order], b)


@pytest.mark.parametrize('values', [[-1], [1.1], [[1]]])
def test_reject_invalid_identity(values):
    with pytest.raises(ValueError):
        refine_local_cores(np.asarray(values), np.array([1]), np.array([1]))


def test_overflow_is_explicit_not_wrapped_into_background():
    with pytest.raises(OverflowError):
        refine_local_cores(np.array([np.iinfo(np.int64).max]),
                           np.array([1]), np.array([2]))


def test_surface_control_uses_base_tracks_and_preserves_geometry_semantics(monkeypatch):
    from types import SimpleNamespace
    from gmmapro.outdoor.local_core_refinement import decode_local_surface
    import gmmapro.outdoor.identity_core_partition as original
    xyz = np.column_stack((np.arange(4), np.zeros((4, 2))))
    labels = np.array([1, 1, 1, 1])
    confidence = np.array([.8, .7, .9, .6])
    cores = np.array([1, 1, 2, 2])
    base = np.array([10, 10, 20, 20])
    local = np.array([20, 10, 20, 20])
    def control(points, refs, semantic, tracks, parents, **kwargs):
        np.testing.assert_array_equal(tracks, base)
        return refs.copy(), {}
    monkeypatch.setattr(original, 'decode_identity_cores', control)
    backend = SimpleNamespace(
        config=SimpleNamespace(stage='F', query_chunk_points=2, device='cpu'), snapshot=None,
        index=SimpleNamespace(query=lambda points, **kw: SimpleNamespace(
            hard=lambda snapshot: (points[:, 0].astype(np.uint64), None))),
        graph=SimpleNamespace(decode=lambda parents: base[parents]),
        decode=lambda points, **kw: (local[points[:, 0].astype(int)], None, None))
    result = decode_local_surface(backend, xyz, labels, confidence, cores, {}, {})
    for old, new in zip((xyz, labels, confidence), result[:3]):
        np.testing.assert_array_equal(old, new)
    np.testing.assert_array_equal(result[3], [2, 1, 2, 2])
    np.testing.assert_array_equal(result[4], cores)
