import copy
import importlib.util
import json
from pathlib import Path

import pytest


def script(name):
    path = Path(__file__).parents[1] / 'scripts' / name
    spec = importlib.util.spec_from_file_location(name.replace('-', '_'), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_depth_scope_retains_small_defaults_and_requires_exact_full_opt_in():
    module = script('build-foundation-stereo-smoke-cache.py')
    module.validate_frame_scope(0, 100)
    module.validate_frame_scope(0, 4071, True)
    for start, end, allowed in [(0, 4071, False), (0, 4070, True), (1, 4071, True), (-1, 2, True), (3, 3, True)]:
        with pytest.raises(ValueError):
            module.validate_frame_scope(start, end, allowed)


def test_native_runtime_full_scope_is_explicit():
    module = script('run-findanything-gt-smoke.py')
    module.validate_runtime_scope(100)
    module.validate_runtime_scope(4071, True)
    for count, allowed in [(4071, False), (4070, True), (1, True), (201, False)]:
        with pytest.raises(ValueError):
            module.validate_runtime_scope(count, allowed)


def test_reuse_requires_same_sensor_model_and_execution_provenance(tmp_path):
    module = script('build-foundation-stereo-smoke-cache.py')
    manifest = dict(schema='stereo-depth-cache-v1', status='complete', sequence=8,
        camera=2, depth_quantity='camera_z_metres', max_depth_m=80., upstream_commit='abc',
        gt_semantics_instances_accessed=False, models={name: dict(sha256=name) for name in ('cfg.yaml', 'model_best_bp2.pth')},
        calibration=dict(sha256='calib'), runtime_module=dict(sha256='runtime'),
        frames=[dict(frame_id=0)])
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(manifest))
    assert module.compatible_reuse_rows(tmp_path, manifest) == {0: dict(frame_id=0)}
    for key, value in [('max_depth_m', 10.), ('camera', 0), ('upstream_commit', 'different'),
                       ('status', 'running'), ('gt_semantics_instances_accessed', True),
                       ('runtime_module', dict(sha256='changed'))]:
        altered = copy.deepcopy(manifest)
        altered[key] = value
        path.write_text(json.dumps(altered))
        with pytest.raises(ValueError):
            module.compatible_reuse_rows(tmp_path, manifest)
    altered = copy.deepcopy(manifest)
    altered['models']['cfg.yaml']['sha256'] = 'different'
    path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match='reuse model'):
        module.compatible_reuse_rows(tmp_path, manifest)
