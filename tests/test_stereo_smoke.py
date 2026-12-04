import numpy as np
import pytest

from gmmapro.outdoor.stereo_depth import RectifiedStereoCalibration
from gmmapro.outdoor.stereo_smoke import StereoSmokeConfig, stereo_smoke_depth


def test_dense_smoke_known_rectified_shift_and_input_immutability():
    rng=np.random.RandomState(6)
    gray=rng.randint(0,256,(80,240),dtype=np.uint8)
    left=np.repeat(gray[:,:,None],3,axis=2)
    right=np.zeros_like(left);right[:,:-8]=left[:,8:]
    snapshot=left.copy()
    config=StereoSmokeConfig(num_disparities=32,speckle_window_size=0)
    depth,stats=stereo_smoke_depth(left,right,RectifiedStereoCalibration(80.,.5,0.),config)
    interior=depth[10:-10,50:-15]
    assert np.isfinite(interior).mean()>.9
    assert np.nanmedian(interior)==pytest.approx(5.,abs=.05)
    assert stats['valid_pixels']>0 and 'NOT FoundationStereo' in stats['algorithm']
    assert np.array_equal(left,snapshot)
    repeat,_=stereo_smoke_depth(left,right,RectifiedStereoCalibration(80.,.5,0.),config)
    assert np.array_equal(depth,repeat,equal_nan=True)


def test_dense_smoke_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        StereoSmokeConfig(num_disparities=17)
    with pytest.raises(ValueError):
        stereo_smoke_depth(np.zeros((10,30,3)),np.zeros((10,30,3)),
            RectifiedStereoCalibration(80.,.5,0.))


def test_cache_preflight_failure_has_a_durable_manifest(tmp_path):
    import importlib.util
    import json
    from pathlib import Path
    from types import SimpleNamespace
    path=Path(__file__).resolve().parents[1]/'scripts/build-stereo-smoke-cache.py'
    spec=importlib.util.spec_from_file_location('stereo_smoke_cache_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    args=SimpleNamespace(dataset_root=tmp_path/'missing',right_dir=tmp_path/'right',output=tmp_path/'output')
    with pytest.raises(FileNotFoundError):
        module.main(args)
    report=json.loads((args.output/'manifest.json').read_text())
    assert report['status']=='failed' and report['failures'][0]['type']=='FileNotFoundError'
    assert report['frames']==[] and report['benchmark_metrics_valid'] is False
