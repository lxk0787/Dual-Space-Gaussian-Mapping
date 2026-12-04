from dataclasses import asdict
import json

import numpy as np
import pytest

from gmmapro.outdoor.compact_instance_field import export_instance_query, InstanceQuerySnapshot
from gmmapro.outdoor.field_evidence import FieldConfig
from gmmapro.outdoor.field_snapshot import QuerySnapshot


def source(path, stage='F'):
    row = dict(ids=[0, 7, 8], q=[[.001, .998, .001], [.001, .001, .998]],
        raw=[[.001, .998, .001], [.001, .001, .998]], means=[[-.5, 0, 0], [.5, 0, 0]],
        cov=[(np.eye(3)*.01).tolist()]*2, masses=[1, 1], colors=[[0, 0, 0]]*2,
        support=[[[-.5, 0, 0]], [[.5, 0, 0]]], active=True)
    meta = dict(schema='outdoor_field_query_v1', field=asdict(FieldConfig(stage=stage)),
                latest=1, decoder={'1': row, '2': dict(row, active=False)})
    np.savez_compressed(path, metadata=np.asarray(json.dumps(meta)),
        component_ids=np.array([1, 2], np.uint64), means=[[0., 0, 0], [10, 0, 0]],
        covariance=np.tile(np.eye(3), (2, 1, 1)), base_ids=[7, 9], base_confidence=[.4, .7],
        feature_ids=[7, 8, 9], features=np.eye(3, dtype=np.float32))


def test_compact_labels_confidence_overrides_equal_full_archive(tmp_path):
    original, compact = tmp_path/'full.npz', tmp_path/'instance.npz'
    source(original)
    receipt = export_instance_query(original, compact)
    full, small = QuerySnapshot.load(original), InstanceQuerySnapshot.load(compact)
    points = np.array([[-.5, 0, 0], [.5, 0, 0], [10, 0, 0], [100, 0, 0]])
    a, b = full.decode(points), small.decode(points)
    for first, second in zip(a, b):
        np.testing.assert_array_equal(first, second)
    assert a[0].tolist() == [7, 8, 9, 0]
    assert receipt['active_parents'] == receipt['omitted_inactive_parents'] == 1
    for a, b in zip(full.bank.records(), small.bank.records()):
        np.testing.assert_array_equal(a['prototype'], b['prototype'])
        assert a['track_id'] == b['track_id']


def test_capabilities_cannot_silently_change_semantic_queries(tmp_path):
    original, compact = tmp_path/'full.npz', tmp_path/'instance.npz'
    source(original); export_instance_query(original, compact)
    with pytest.raises(ValueError):
        QuerySnapshot.load(compact)
    small = InstanceQuerySnapshot.load(compact)
    with pytest.raises(NotImplementedError):
        small.query_text(np.zeros((1, 3)), np.eye(3), np.arange(3))
    with pytest.raises(NotImplementedError):
        small.probabilities(np.zeros((1, 3)))
    with pytest.raises(RuntimeError):
        small.update(None)
    with pytest.raises(FileExistsError):
        export_instance_query(original, compact)


def test_object_only_semantic_condition_cannot_use_instance_only_compaction(tmp_path):
    path = tmp_path/'full.npz'; source(path, stage='O')
    with pytest.raises(ValueError):
        export_instance_query(path, tmp_path/'compact.npz')
