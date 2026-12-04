import importlib.util
from pathlib import Path

import pytest


def test_geometry_contract_uses_prefix_without_truncating_native_input():
    spec = importlib.util.spec_from_file_location("findanything_prefix_runner", Path(__file__).parents[1]/"scripts/run-findanything-gt-smoke.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    info = dict(frames=[dict(frame_id=i) for i in range(100)], selected_frame_count=100)
    result = module.geometry_contract_input(info)
    assert len(result["frames"]) == result["selected_frame_count"] == 2
    assert len(info["frames"]) == info["selected_frame_count"] == 100
    assert result["frames"] == info["frames"][:2]
    with pytest.raises(ValueError): module.geometry_contract_input(dict(frames=[]))
