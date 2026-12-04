"""Release selection is frozen per domain, never routed by scene or score."""
import importlib.util
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]


def launcher():
    spec = importlib.util.spec_from_file_location('converged_launcher', ROOT/'scripts/run-three-branch.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_converged_profiles_are_the_accepted_online_profiles():
    release = json.loads((ROOT/'configs/system/three_branch_converged_v1.json').read_text())
    accepted = json.loads((ROOT/release['runtime_reference']).read_text())
    assert release['profiles'] == accepted['profiles']
    assert release['upstream']['ovi_commit'] == accepted['upstream']['ovi_commit']
    assert release['upstream']['gmmap_commit'] == accepted['upstream']['gmmap_commit']
    assert not release['development_extensions']['finite_observed_support']['enabled_in_online_default']
    assert not release['shared_core']['free_identity_or_language']
    assert not release['shared_core']['per_gaussian_language_embeddings']
    assert not release['accepted_engineering']['auxiliary_receipts_created_by_online_default']


@pytest.mark.parametrize('profile,args', [
    ('indoor', ['--scenes', 'office0,room0', '--gmmap-cuda', '--gpu', '2']),
    ('indoor', ['--dataset', 'scannet', '--scenes', 'scene0050_01']),
    ('outdoor', ['--mode', 'replay', '--dataset', 'kitti360']),
    ('outdoor', ['--mode', 'online', '--dataset', 'semantickitti', '--gpu', '3']),
])
def test_release_command_identical_to_accepted_runtime(profile, args):
    module = launcher()
    old = module.resolve(profile, args, 'coherent'); new = module.resolve(profile, args, 'converged')
    assert old['command'] == new['command']
    assert new['release_lock']['validated_files'] > 10


def test_release_rejects_altered_locked_source(monkeypatch):
    module = launcher(); original = Path.read_bytes
    def corrupted(path):
        value = original(path)
        return value+b'changed' if path == ROOT/'src/gmmapro/core/observed_surface.py' else value
    monkeypatch.setattr(Path, 'read_bytes', corrupted)
    with pytest.raises(ValueError, match='lock mismatch'):
        module.resolve('indoor', [], 'converged')


@pytest.mark.parametrize('args', [['--stage', 'F'], ['--config=x'], ['--gmmap-config-preset=x']])
def test_no_algorithm_override_through_release(args):
    with pytest.raises(ValueError, match='cannot override'):
        launcher().resolve('outdoor', args, 'converged')
