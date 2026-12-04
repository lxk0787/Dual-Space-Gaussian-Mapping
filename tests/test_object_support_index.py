import numpy as np
import pytest

from gmmapro.outdoor.ellipsoid_instances import (
    ComponentEntityEvidence, OnlineEllipsoidInstanceGraph, OnlineEllipsoidInstanceGraphConfig,
)
from gmmapro.outdoor.object_support_index import ObjectSupportIndex


def graph():
    return OnlineEllipsoidInstanceGraph(OnlineEllipsoidInstanceGraphConfig(negative_evidence_scale=0))


def update(g, frame, components=(10, 20)):
    g.update(frame, [ComponentEntityEvidence(1, ((10, 3.0), (20, 1.0))),
                     ComponentEntityEvidence(2, ((10, 1.0), (20, 3.0)))],
             occupied_component_ids=components)


def test_sparse_competition_and_unpublished_mass():
    g = graph(); update(g, 0); update(g, 1)
    idx = ObjectSupportIndex.from_graph(g, occupied_component_ids=[10, 20], stable_track_ids=[1])
    np.testing.assert_array_equal(idx.component_ids, [10, 20])
    np.testing.assert_allclose(idx.weights, [.75, .25])
    assert idx.statistics()["language_feature_bytes"] == 0
    assert idx.for_track(1, limit=1)["truncated"]


def test_no_free_or_stale_support_after_rollback_and_lineage():
    g = graph(); update(g, 0); update(g, 1)
    before = g.decode(np.asarray([10, 20], np.uint64))
    idx = ObjectSupportIndex.from_graph(g, occupied_component_ids=[10], stable_track_ids=[1, 2])
    assert set(idx.component_ids) == {10}  # component 20 is not in occupied snapshot
    np.testing.assert_array_equal(g.decode(np.asarray([10, 20], np.uint64)), before)
    g.rollback(1)
    assert not g.committed_support_rows([10, 20], [1, 2])
    update(g, 1)
    g.migrate_lineage(30, [10, 20])
    assert {row[0] for row in g.committed_support_rows([30], [1, 2])} == {30}
    g.migrate_lineage(0, [30], removed=True)
    assert not g.committed_support_rows([30], [1, 2])


def test_roundtrip_and_content_binding(tmp_path):
    native = tmp_path / "native"; native.write_bytes(b"native-map")
    bank = tmp_path / "bank"; bank.write_bytes(b"object-language")
    path = tmp_path / "support.npz"
    index = ObjectSupportIndex([(20, 1, .25), (10, 1, .75), (10, 2, .25)])
    stats = index.save(path, native_map=native, language_bank=bank, frame_index=3)
    loaded = ObjectSupportIndex.load(path, native_map=native, language_bank=bank)
    assert loaded.for_track(1) == index.for_track(1)
    assert stats["serialized_bytes"] == path.stat().st_size
    native.write_bytes(b"post-fusion-map")
    with pytest.raises(ValueError, match="stale"):
        ObjectSupportIndex.load(path, native_map=native, language_bank=bank)


@pytest.mark.parametrize("rows", [[(0, 1, 1)], [(1, 0, 1)], [(1, 1, float("nan"))],
                                  [(1, 1, .8), (1, 2, .8)], [(1, 1, .2), (1, 1, .2)]])
def test_invalid_support(rows):
    with pytest.raises(ValueError):
        ObjectSupportIndex(rows)
