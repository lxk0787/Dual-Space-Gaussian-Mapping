"""Exact runtime optimization: no new support, identity or semantic rule."""
from dataclasses import replace
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from gmmapro.core.gaussian_object_query import GaussianObjectQuery
from gmmapro.core.object_responsibility import ObjectResponsibilityTable
from gmmapro.outdoor.field_support import GeometrySnapshot, EllipsoidSupportIndex


def fixture():
    spec = importlib.util.spec_from_file_location('field_fixture', Path(__file__).with_name('test_outdoor_field.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('threads', [1, 4])
def test_values_only_exact_native_support_and_budget(threads):
    import gmmap_cpp
    assert hasattr(gmmap_cpp.EllipsoidSupportQuery, 'query_values'), 'rebuild CPU binding'
    rng = np.random.default_rng(420)
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    cov = rotation @ np.diag([100., .04, .09]) @ rotation.T
    snapshot = GeometrySnapshot(0, [1, 9], [[0, 0, 0]] * 2, [cov, cov])
    index = EllipsoidSupportIndex(snapshot, engine='native', threads=threads)
    for points in (rng.normal(size=(3000, 3)), np.zeros((2, 3)), np.empty((0, 3)), [[1e4, 0, 0]]):
        full, values = index.query(points), index.query(points, gradients=False)
        for name in ('indptr', 'columns', 'likelihood'):
            np.testing.assert_array_equal(getattr(values, name), getattr(full, name))
        assert values.gradient.shape == (0, 3)
        assert values.source is index
    with pytest.raises(RuntimeError, match='memory budget'):
        index.native.query_values(np.zeros((10, 3)), threads, 1)
    with pytest.raises(ValueError, match='nonfinite'):
        index.native.query_values([[float('nan'), 0, 0]])


def test_shared_geometry_rejects_stale_same_ids_and_different_thresholds():
    snap = GeometrySnapshot(0, [2], [[0, 0, 0]], [np.eye(3)])
    index = EllipsoidSupportIndex(snap, engine='native')
    table = ObjectResponsibilityTable([2], [7], [[1.]])
    kwargs = dict(support_sigma=3., regularizer=1e-5, minimum_likelihood=1e-4, support_index=index)
    query = GaussianObjectQuery(snap.ids, snap.means, snap.covariances, table, **kwargs)
    support = index.query([[0., 0, 0]], gradients=False)
    assert query.operator is index.native
    assert query.query_from_support(support).labels().tolist() == [7]
    for change in ({'support_sigma': 2.}, {'minimum_likelihood': .1}, {'regularizer': 1e-4}):
        with pytest.raises(ValueError, match='incompatible shared'):
            GaussianObjectQuery(snap.ids, snap.means, snap.covariances, table, **{**kwargs, **change})
    with pytest.raises(ValueError, match='incompatible shared'):
        GaussianObjectQuery(snap.ids, snap.means + 1., snap.covariances, table, **kwargs)
    newer_index = EllipsoidSupportIndex(replace(snap, revision=1), engine='native')
    with pytest.raises(ValueError, match='stale or foreign'):
        query.query_from_support(newer_index.query([[0, 0, 0]]))


def test_online_uses_one_index_one_query_per_frame_and_invalidates(monkeypatch):
    from gmmapro.outdoor.field_backend import FieldBackend
    from gmmapro.outdoor.field_evidence import FieldConfig
    from gmmapro.core.gaussian_object_query import from_occupied_graph
    backend = FieldBackend(FieldConfig(stage='R', object_query_policy='unified_causal', support_engine='native'))
    calls = []
    original = EllipsoidSupportIndex.query
    def counted(self, *args, **kwargs):
        calls.append(self)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(EllipsoidSupportIndex, 'query', counted)
    previous_support = None
    for observation, snapshot, lineage in fixture().backend_observations(13):
        before = len(calls)
        labels, _ = backend.update(observation, snapshot, lineage)
        assert len(calls) == before + 1
        query = backend.object_field_query()
        assert query.operator is backend.index.native
        expected = from_occupied_graph(snapshot, backend.graph, backend.config, causal_exclusion=True)
        np.testing.assert_array_equal(labels, expected.decode(observation.points)[0])
        if previous_support is not None:
            with pytest.raises(ValueError, match='stale or foreign'):
                query.query_from_support(previous_support)
        previous_support = backend.index.query(observation.points, gradients=False)
        pts = np.vstack((observation.points, [[1000., 0, 0]]))
        actual = backend.decode(pts)
        ref = expected.decode(pts)
        np.testing.assert_array_equal(actual[0], ref[0])
        np.testing.assert_array_equal(actual[1], ref[1])
    # Rollback changes only evidence. The index remains valid; R must rebuild.
    # Backend intentionally commits/clears its graph journal each frame. Make
    # one explicitly journaled graph transaction; do not invent full rollback.
    from gmmapro.outdoor.field_backend import component_observations
    backend.graph.update(13, component_observations([7], [5], [1.]), occupied_component_ids=[5])
    old = backend.object_field_query()
    backend.graph.rollback(13)
    assert backend.object_field_query() is not old
    assert backend.object_field_query().operator is backend.index.native


def test_free_geometry_excluded_and_remove_never_reuses_old_support():
    snap = GeometrySnapshot.from_records([
        dict(component_id=2, mean=[0, 0, 0], covariance=np.eye(3), is_free=False),
        dict(component_id=3, mean=[0, 0, 0], covariance=np.eye(3), is_free=True)], 0)
    index = EllipsoidSupportIndex(snap, engine='native')
    assert snap.ids.tolist() == [2]
    empty = GeometrySnapshot(1, [], [], [])
    new = EllipsoidSupportIndex(empty, engine='native')
    query = GaussianObjectQuery([], np.empty((0,3)), np.empty((0,3,3)),
        ObjectResponsibilityTable([], [], np.empty((0,0))), regularizer=1e-5,
        minimum_likelihood=1e-4, support_index=new)
    assert query.decode([[0, 0, 0]])[0].tolist() == [0]
    with pytest.raises(ValueError, match='stale or foreign'):
        query.query_from_support(index.query([[0, 0, 0]]))


def test_compact_exclusion_codes_match_pairwise_rule_for_large_sparse_ids():
    from gmmapro.core.causal_exclusion import CausalExclusion
    from gmmapro.core.object_responsibility import ObjectQuery
    from scipy.sparse import csr_matrix
    objects = np.array([1, 17, 2**62], np.int64)
    owners = np.array([0, 17, 2**62, 500], np.int64)
    views = {1: {0}, 17: {0, 1}, 2**62: {2}, 500: {1, 2}}
    rng = np.random.default_rng(6)
    prob = rng.uniform(size=(100, 3)); prob /= prob.sum(1, keepdims=True) * 1.2
    columns = rng.integers(-1, len(owners), len(prob))
    query = ObjectQuery(objects, csr_matrix(prob), 1-prob.sum(1))
    expected = prob.copy()
    for row, col in enumerate(columns):
        owner = 0 if col < 0 else owners[col]
        for j, donor in enumerate(objects):
            expected[row, j] *= bool(owner > 0 and (owner == donor or
                views.get(owner, set()).isdisjoint(views.get(donor, set()))))
    actual = CausalExclusion(owners, views).apply(query, columns)
    np.testing.assert_array_equal(actual.probabilities.toarray(), expected)
    np.testing.assert_allclose(actual.unknown, 1-expected.sum(1), atol=1e-15)
    np.testing.assert_array_equal(query.probabilities.toarray(), prob)


def test_runtime_profile_only_changes_binary_provenance_not_algorithms():
    import json
    root = Path(__file__).resolve().parents[1]
    old = json.loads((root/'configs/benchmark/outdoor_three_branch_v1.json').read_text())
    new = json.loads((root/'configs/benchmark/outdoor_three_branch_query_reuse_v1.json').read_text())
    assert set(old) == set(new)
    assert {k for k in old if old[k] != new[k]} == {'native_build'}
    spec = importlib.util.spec_from_file_location('runtime_launcher', root/'scripts/run-three-branch.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    command = module.resolve('outdoor', ['--mode', 'replay'], 'query_reuse')['command']
    assert command[command.index('--stage')+1] == 'R'
    assert command[command.index('--config')+1].endswith('outdoor_three_branch_query_reuse_v1.json')
    command = module.resolve('indoor', ['--gmmap-cuda'], 'query_reuse')['command']
    assert command[command.index('--gmmap-config-preset')+1] == 'three_branch_indoor_v1'
    assert command[command.index('--gmmap-native-build-dir')+1] == new['native_build']
