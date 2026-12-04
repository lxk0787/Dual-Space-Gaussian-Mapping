"""Actual backend readout integration; no GT, network or GPU required."""
import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gmmapro.core.readout_cache import RevisionedReadout


def fixture(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_revision_cache_discards_stale_value_even_when_rebuild_fails():
    cache = RevisionedReadout()
    first = cache.get(1, object)
    assert cache.get(1, object) is first
    def fail():
        raise RuntimeError('failed rebuild')
    with pytest.raises(RuntimeError):
        cache.get(2, fail)
    assert cache.value is None and cache.revision is None
    assert cache.get(2, object) is not first
    cache.invalidate()
    assert cache.value is None and cache.builds == 2


def test_indoor_actual_decode_resolver_resume_and_revision_parity():
    f = fixture('test_lineage_gmm')
    from gmmapro.representation import LineageGaussianBank
    config = f._config(incremental=True, weighted_cells=True,
                       component_weight_mode='responsibility_confidence',
                       decode_score_mode='occupancy_support')
    legacy = LineageGaussianBank(config)
    shared = LineageGaussianBank(replace(config, decode_score_mode='unified_responsibility'))
    points = np.concatenate([f._cluster((0, 0, 0)), f._cluster((1, 0, 0)), [[100, 0, 0]]])
    for frame in range(4):
        resolver = {101: 7 if frame < 2 else 9, 201: 8}
        for bank in (legacy, shared):
            bank.observe(101, f._cluster((frame * .001, 0, 0)), view_key=frame)
            bank.observe(201, f._cluster((1, 0, 0)), view_key=frame)
            bank.set_label_resolver(resolver)
        np.testing.assert_array_equal(shared.decode(points), legacy.decode(points))
        builds = shared._shared_readout.builds
        np.testing.assert_array_equal(shared.decode(points), legacy.decode(points))
        assert shared._shared_readout.builds == builds
    assert shared._shared_readout.builds >= 4
    shared.load_arrays(legacy.to_arrays())
    shared.set_label_resolver(resolver)
    assert shared._shared_readout.value is None
    np.testing.assert_array_equal(shared.decode(points), legacy.decode(points))


def test_outdoor_causal_updates_checkpoint_and_query_snapshot(tmp_path):
    f = fixture('test_outdoor_field')
    from gmmapro.outdoor.field_backend import FieldBackend, graph_state
    from gmmapro.outdoor.field_evidence import FieldConfig
    from gmmapro.outdoor.field_snapshot import QuerySnapshot
    from gmmapro.core.gaussian_object_query import from_occupied_graph
    config = FieldConfig(stage='R', support_engine='native', object_query_policy='unified_causal')
    shared = FieldBackend(config)
    legacy = FieldBackend(replace(config, object_query_policy='legacy'))
    points = np.array([[-.8, 0, 0], [.8, 0, 0], [100, 0, 0]])
    observations = list(f.backend_observations(13))
    for obs, snap, events in observations[:12]:
        shared.update(obs, snap, events)
        legacy.update(obs, snap, events)
        expected = from_occupied_graph(snap, shared.graph, config, causal_exclusion=True)
        np.testing.assert_array_equal(shared.decode(points)[0], expected.decode(points)[0])
        # Readout cannot change the upstream identity graph or language bank.
        assert graph_state(shared.graph) == graph_state(legacy.graph)
        first = shared.object_field_query()
        assert shared.object_field_query() is first
    shared.save(tmp_path / 'map')
    restored = FieldBackend.load(tmp_path / 'map')
    published = QuerySnapshot.load(tmp_path / 'map/field_query.npz')
    for bank in (restored, published):
        np.testing.assert_array_equal(bank.decode(points)[0], shared.decode(points)[0])
        np.testing.assert_allclose(bank.probabilities(points)[0].toarray(), shared.probabilities(points)[0].toarray())
        np.testing.assert_array_equal(bank.query_text(points, np.eye(2), [11, 22])[0],
                                      shared.query_text(points, np.eye(2), [11, 22])[0])
    with pytest.raises(NotImplementedError):
        shared.probabilities(points, return_gradient=True)
    previous = restored.object_field_query()
    args = observations[12]
    restored.update(*args)
    shared.update(*args)
    assert restored.object_field_query() is not previous
    np.testing.assert_array_equal(restored.decode(points)[0], shared.decode(points)[0])


def test_unified_policy_requires_compatible_representation():
    from gmmapro.outdoor.field_evidence import FieldConfig
    from gmmapro.representation import LineageGMMConfig
    with pytest.raises(ValueError):
        FieldConfig(stage='F', object_query_policy='unified_causal')
    with pytest.raises(ValueError):
        LineageGMMConfig(decode_score_mode='unified_responsibility')


def test_indoor_preset_changes_only_query_algorithm():
    spec = importlib.util.spec_from_file_location('replica_runner', Path(__file__).resolve().parents[1] / 'scripts/run-replica-benchmark.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    old = module.GMMAP_PRESETS['indoor_ovi_instance_gmm_2048_incremental_v25_responsibility_decoder']
    new = module.GMMAP_PRESETS['three_branch_indoor_v1']
    assert set(old) == set(new)
    assert {k for k in old if old[k] != new[k]} == {'gmmap_lineage_gmm_decode_score_mode'}


def test_unified_launcher_pins_stage_and_rejects_silent_threshold_changes():
    spec = importlib.util.spec_from_file_location('three_branch_runner', Path(__file__).resolve().parents[1] / 'scripts/run-three-branch.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    command = module.resolve('outdoor', ['--mode', 'replay'])['command']
    assert command[command.index('--stage') + 1] == 'R'
    assert 'outdoor_three_branch_v1.json' in command[command.index('--config') + 1]
    with pytest.raises(ValueError):
        module.resolve('outdoor', ['--stage=F'])
    with pytest.raises(ValueError):
        module.resolve('indoor', ['--gmmap-config-preset=another'])
    with pytest.raises(ValueError):
        module.resolve('indoor', ['--semantic-text-prompt-policy=bare'])
    with pytest.raises(ValueError):
        module.resolve('outdoor', ['--sta=F'])
    command = module.resolve('indoor', ['--gmmap-cuda'])['command']
    assert command[command.index('--gmmap-native-build-dir') + 1] == '/runs/gmmap-build-field-v1-cuda'
