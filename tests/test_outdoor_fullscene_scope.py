import copy
import importlib.util
from pathlib import Path

import pytest


def module(name):
    path = Path(__file__).parents[1]/'scripts'/name
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_fullscene_rejects_prefix_missing_order_and_gt():
    runner = module('run-ovi-outdoor-fullscene.py')
    source = dict(source_frame_ids=list(range(4071)), dense_ovi_indices=list(range(4071)),
                  semantic_or_instance_ground_truth_exported=False)
    assert runner.validate_frames(source, 'seq08') == 4071
    for key, value in [('source_frame_ids', list(range(100))),
                       ('source_frame_ids', list(reversed(range(4071)))),
                       ('source_frame_ids', [0]*4071),
                       ('dense_ovi_indices', list(range(4070))),
                       ('semantic_or_instance_ground_truth_exported', True)]:
        altered = copy.deepcopy(source)
        altered[key] = value
        with pytest.raises(ValueError):
            runner.validate_frames(altered, 'seq08')


def test_fullscene_masks_cannot_silently_overwrite_previous_cache(tmp_path):
    import json
    reuse = module('reuse-outdoor-cropformer-cache.py')
    # Early GT gate must fail before any output directory is created.
    source = tmp_path/'source.json'
    source.write_text(json.dumps(dict(semantic_or_instance_ground_truth_exported=True)))
    masks = tmp_path/'masks.json'
    masks.write_text('{}')
    with pytest.raises(ValueError, match='sensor-only'):
        reuse.reuse(source, masks, source, tmp_path/'output')
    assert not (tmp_path/'output').exists()


def test_findanything_full_tartan_rejects_short_or_wrong_trajectory():
    exporter = module('export-findanything-outdoor-surface.py')
    source = dict(status='complete', gt_semantics_instances_accessed=False,
        dataset='TartanGround', scene='Downtown', trajectory='Data_omni/P0000', max_depth_m=100.,
        frames=[dict(frame_id=i) for i in range(0,1125,11)])
    assert exporter.validate(source, 'tartanground_Downtown_P0000') == 103
    for key, value in [('frames', source['frames'][:-1]), ('trajectory', 'Data_omni/P0001'),
                       ('max_depth_m', 80.), ('gt_semantics_instances_accessed', True)]:
        changed = copy.deepcopy(source)
        changed[key] = value
        with pytest.raises(ValueError):
            exporter.validate(changed, 'tartanground_Downtown_P0000')


def test_findanything_kitti_full_authorization_is_narrow():
    runner = module('run-findanything-gt-smoke.py')
    runner.validate_runtime_scope(955, True, 'kitti360_0000')
    for count, allow, scene in [(955, False, 'kitti360_0000'), (955, True, None),
                               (954, True, 'kitti360_0000')]:
        with pytest.raises(ValueError):
            runner.validate_runtime_scope(count, allow, scene)


def test_frozen_suite_requires_all_three_and_distinguishes_instance_metrics():
    import json
    suite = json.loads((Path(__file__).parents[1]/'configs/benchmark/outdoor_three_fullscene_v1.json').read_text())
    assert suite['promotion_requires_all_three_complete']
    assert not suite['short_smoke_is_accuracy_evidence']
    scenes = suite['scenes']
    assert [s['expected_frames'] for s in scenes.values()] == [955,4071,103]
    assert scenes['tartanground_Downtown_P0000']['instance_metrics'] is None
    assert 'AP50' in scenes['kitti360_0000']['instance_metrics']
    assert 'F1@50' in scenes['semantickitti_08']['instance_metrics']


def test_worker_plan_contains_full_ranges_and_no_parameter_sweep():
    worker = module('run-outdoor-fullscene-worker.py')
    kitti = dict(worker.plan('kitti', 6))
    assert kitti['findanything_native'][kitti['findanything_native'].index('--expected-frames')+1] == '955'
    assert kitti['trident'][kitti['trident'].index('--end')+1] == '11468'
    sk = dict(worker.plan('semantickitti', 7))
    assert sk['ovi_evaluate'][sk['ovi_evaluate'].index('--end')+1] == '4071'
    assert '--device' in sk['ovi_evaluate'] and 'cpu' in sk['ovi_evaluate']


def test_parallel_scan_projection_is_exact_including_ties_and_radius_boundary():
    import numpy as np
    from gmmapro.evaluation.semantic_kitti import SurfaceScanProjector
    rng = np.random.RandomState(4)
    xyz = rng.randn(10000,3).astype(np.float32)
    xyz[0] = xyz[1] = [0,0,0]
    labels = rng.randint(1,20,len(xyz)).astype(np.uint16)
    instances = rng.randint(1,100,len(xyz)).astype(np.uint32)
    projector = SurfaceScanProjector(xyz, labels, instances)
    query = np.r_[xyz[:4000], np.array([[0,0,0],[100,0,0]])]
    reference = projector.project(query, max_distance_m=.5, query_workers=1)
    parallel = projector.project(query, max_distance_m=.5, query_workers=4)
    for a,b in zip(reference,parallel):
        np.testing.assert_array_equal(a,b)
