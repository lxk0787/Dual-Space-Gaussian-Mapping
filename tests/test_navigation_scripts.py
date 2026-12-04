import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest


@pytest.mark.parametrize('name',['_image_path','image_path'])
def test_navigation_rgb_adapter_supports_both_sensor_apis(name):
    path=Path(__file__).resolve().parents[1]/'scripts/run-ellipsoid-retrieval.py'
    spec=importlib.util.spec_from_file_location('retrieval_script',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    sensor=SimpleNamespace(**{name:lambda frame:Path('/data/example')/(str(frame)+'.png')})
    assert module.sensor_image_path(sensor,4)==Path('/data/example/4.png')
