import importlib.util
import json
from pathlib import Path
import sys

import pytest

from gmmapro.outdoor import GaussianSemanticConfig, GaussianSemanticMap


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts/profile-outdoor-native-stages.py"
)
SPEC = importlib.util.spec_from_file_location("outdoor_native_profile", SCRIPT)
PROFILE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROFILE)


class _Target:
    def __init__(self):
        self.value = 3
        self.calls = []
        self.error = RuntimeError("native failure")

    def combine(self, first, second=0, *, scale=1):
        self.calls.append((first, second, scale))
        return (first + second) * scale

    def fail(self, *, marker):
        self.calls.append(("fail", marker))
        raise self.error


def test_timed_native_proxy_forwards_attributes_args_kwargs_and_return_exactly():
    clock = iter((0.0, 0.25, 1.0, 1.75)).__next__
    target = _Target()
    proxy = PROFILE.TimedNativeMapProxy(target, clock)

    assert proxy.value == 3
    proxy.value = 4
    assert target.value == 4
    assert proxy.combine is proxy.combine
    assert proxy.combine(2, 5, scale=3) == 21
    assert target.calls == [(2, 5, 3)]
    with pytest.raises(RuntimeError) as raised:
        proxy.fail(marker="kept")
    assert raised.value is target.error
    assert target.calls[-1] == ("fail", "kept")

    summary = proxy.summary()
    assert summary["methods"]["combine"] == {
        "calls": 1,
        "exception_count": 0,
        "total_seconds": 0.25,
        "mean_seconds": 0.25,
        "minimum_seconds": 0.25,
        "p50_seconds": 0.25,
        "p95_seconds": 0.25,
        "maximum_seconds": 0.25,
        "durations_seconds": [0.25],
    }
    assert summary["methods"]["fail"]["durations_seconds"] == [0.75]
    assert summary["methods"]["fail"]["exception_count"] == 1


def test_gaussian_constructor_patch_is_scoped_and_preserves_positional_config():
    original_init = GaussianSemanticMap.__init__
    target = _Target()
    config = GaussianSemanticConfig()
    with PROFILE.time_gaussian_native_maps() as proxies:
        mapper = GaussianSemanticMap(target, config)
        assert mapper.config is config
        assert mapper.native_map.timed_target is target
        assert mapper.native_map.combine(2, second=4, scale=2) == 12
        assert proxies == [mapper.native_map]
    assert GaussianSemanticMap.__init__ is original_init

    with pytest.raises(LookupError):
        with PROFILE.time_gaussian_native_maps():
            raise LookupError("restore on failure")
    assert GaussianSemanticMap.__init__ is original_init


def test_profile_runner_uses_runpy_and_writes_explicit_instrumentation_warning(
    tmp_path, monkeypatch
):
    runner = tmp_path / "runner.py"
    runner.write_text(
        "\n".join(
            (
                "from gmmapro.outdoor import GaussianSemanticConfig, GaussianSemanticMap",
                "class Native:",
                "    def ping(self, value, *, offset=0): return value + offset",
                "mapper = GaussianSemanticMap(Native(), GaussianSemanticConfig())",
                "assert mapper.native_map.ping(4, offset=5) == 9",
            )
        )
        + "\n"
    )
    output = tmp_path / "timing.json"
    original_init = GaussianSemanticMap.__init__
    monkeypatch.setattr(
        sys,
        "argv",
        [str(SCRIPT), "--output", str(output), "--runner", str(runner), "--"],
    )
    PROFILE.main()

    payload = json.loads(output.read_text())
    assert payload["status"] == "success"
    assert payload["proxy_count"] == 1
    assert payload["aggregate_methods"]["ping"]["calls"] == 1
    assert "must not be reported as normal FPS" in payload["warning"]
    assert GaussianSemanticMap.__init__ is original_init
