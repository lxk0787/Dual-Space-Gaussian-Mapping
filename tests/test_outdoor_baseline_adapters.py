import importlib.util
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('outdoor_ovo',ROOT/'scripts/run-outdoor-ovo-static-baseline.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_calibration_timestamp_is_not_a_matrix(tmp_path):
    path=tmp_path/'perspective.txt'
    path.write_text('calib_time: 17-Feb-2016 14:23:48\nR: 1 0 0 0 1 0 0 0 1\nS: 1392 512\n')
    result=module.numeric_calibration(path)
    assert 'calib_time' not in result
    np.testing.assert_array_equal(result['R'],np.eye(4))
    np.testing.assert_array_equal(result['S'],[1392,512])


def test_malformed_real_calibration_fails(tmp_path):
    path=tmp_path/'bad.txt';path.write_text('R: 1 nope 0\n')
    with pytest.raises(ValueError):module.numeric_calibration(path)


def test_sparse_adapter_preserves_association_and_schedules():
    import copy
    original=dict(mapping=dict(k_pooling=3,map_every=5),semantic=dict(depth_filter=True,match_distance_th=.05,track_th=100,segment_every=10))
    unchanged=copy.deepcopy(original);module.configure_sparse_input(unchanged)
    assert unchanged==original
    adapted=copy.deepcopy(original);module.configure_sparse_input(adapted,full_adapter=True)
    expected=copy.deepcopy(original);expected['mapping']['k_pooling']=1;expected['semantic']['depth_filter']=False
    assert adapted==expected


def test_geometry_wrapper_disables_only_local_autocast():
    from contextlib import contextmanager
    from types import SimpleNamespace
    active=[]
    @contextmanager
    def autocast(**kwargs):
        active.append(kwargs)
        try:yield
        finally:active.pop()
    def function(value):
        assert active==[dict(device_type='cuda',enabled=False)]
        return value+1
    geometry=SimpleNamespace(**{name:function for name in ['compute_camera_frustum_corners','compute_frustum_point_ids','match_3d_points_to_2d_pixels']})
    matmul=SimpleNamespace(allow_tf32=True)
    fake_torch=SimpleNamespace(autocast=autocast,backends=SimpleNamespace(cuda=SimpleNamespace(matmul=matmul)))
    module.install_float32_geometry(fake_torch,geometry)
    assert geometry.match_3d_points_to_2d_pixels(41)==42
    assert active==[]
    assert matmul.allow_tf32 is True
