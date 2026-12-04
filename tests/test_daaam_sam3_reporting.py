import importlib.util
from pathlib import Path

import numpy as np
import pytest


def module():
    source = Path(__file__).resolve().parents[1] / 'scripts/report-u7-sam3-daaam.py'
    spec = importlib.util.spec_from_file_location('sam3_report_test', source)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_overlay_respects_per_mask_bit_padding_and_hash(tmp_path):
    m = module()
    masks = np.zeros((2, 3, 3), bool)
    masks[0, 0, 0] = True
    masks[1, 2, 2] = True
    p = tmp_path / 'm.npz'
    np.savez(p, packed_masks=np.packbits(masks.reshape(2, 9), axis=1), mask_shape=masks.shape)
    item = {'output': m.record(p)}
    rgb = np.zeros((3, 3, 3), np.uint8)
    result = m.overlay(rgb, item)
    assert np.array_equal(np.any(result > 0, axis=-1), masks.any(axis=0))
    with pytest.raises(ValueError, match='resolution'):
        m.overlay(np.zeros((4, 4, 3), np.uint8), item)
    p.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Source changed'):
        m.overlay(rgb, item)


def test_summary_empty_is_missing_not_zero():
    m = module()
    assert m.stats([]) is None
    assert m.stats([1., 3.])['mean'] == 2.


def test_native_depth_range_prevents_uint16_wrap():
    source = Path(__file__).resolve().parents[1] / 'scripts/run-daaam-rosfree-adapter.py'
    spec = importlib.util.spec_from_file_location('daaam_transport_test', source)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    depth = np.array([[np.nan, 70., 65.536, 1.5, 20., -.1]], np.float32)
    bounded = m.bounded_depth(depth, .05, 20.)
    assert np.array_equal(bounded, [[0., 0., 0., 1.5, 20., 0.]])
    assert np.array_equal((bounded * 1000).astype(np.uint16), [[0, 0, 0, 1500, 20000, 0]])
    r = m.native_world_from_protocol('tartanground')[:3, :3]
    assert np.allclose(r.T @ r, np.eye(3))
    assert np.isclose(np.linalg.det(r), 1.)
    assert np.array_equal(r @ [0., -1., 0.], [0., 0., 1.])
    assert np.array_equal(m.native_world_from_protocol('kitti360'), np.eye(4))
    assert m.native_timestamp(0) * 1e9 > 10 * 1e9
    assert np.isclose(m.native_timestamp(.1) - m.native_timestamp(0), .1, atol=1e-9)
    assert np.isclose(m.native_timestamp(71.5) - m.native_timestamp(10), 61.5)
    with pytest.raises(ValueError, match='timestamp'):
        m.native_timestamp(-1)


def test_supervisor_never_cleans_up_running_or_incomplete_mapping(tmp_path):
    source = Path(__file__).resolve().parents[1] / 'scripts/supervise-daaam-run.py'
    spec = importlib.util.spec_from_file_location('daaam_supervisor_test', source)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    s = dict(status='mapping_complete_needs_evaluation', frames_processed=10, expected_frames=10, failures=[])
    assert not m.artifacts_saved(tmp_path, s)
    for name in ('final_drained/dsg.json', 'hydra_output/backend/dsg_with_mesh.json'):
        target = tmp_path / name; target.parent.mkdir(parents=True, exist_ok=True); target.write_text('{}')
    assert m.artifacts_saved(tmp_path, s)
    assert not m.artifacts_saved(tmp_path, dict(s, status='running'))
    assert not m.artifacts_saved(tmp_path, dict(s, frames_processed=9))
    assert not m.artifacts_saved(tmp_path, dict(s, failures=['failure']))
