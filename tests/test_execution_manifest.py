from argparse import Namespace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gmmapro.evaluation.execution_manifest import (
    build_execution_metadata,
    capture_cuda_mapping,
    sanitized_argv,
    selected_environment,
)


def fake_torch(tmp_path):
    torch_python = tmp_path / "torch/__init__.py"
    torch_binding = tmp_path / "torch/_C.so"
    torch_python.parent.mkdir(parents=True)
    torch_python.write_bytes(b"torch python")
    torch_binding.write_bytes(b"torch native")
    return SimpleNamespace(
        __file__=str(torch_python),
        __version__="test-torch",
        version=SimpleNamespace(cuda="test-cuda"),
        _C=SimpleNamespace(__file__=str(torch_binding)),
        get_num_threads=lambda: 6,
        get_num_interop_threads=lambda: 2,
    )


def test_execution_metadata_is_deterministic_redacted_and_does_not_hash_cache(
    tmp_path,
):
    python = tmp_path / "python"
    native = tmp_path / "gmmap_native.so"
    cache = tmp_path / "large-cache"
    python.write_bytes(b"python")
    native.write_bytes(b"native")
    cache.mkdir()
    (cache / "must-not-be-read.bin").write_bytes(b"cache payload")
    args = Namespace(
        config=tmp_path / "config.json",
        prediction_cache=cache,
        gpu=3,
        service_token="sensitive-value",
    )
    module = SimpleNamespace(__file__=str(native))
    environment = {
        "CUDA_VISIBLE_DEVICES": "3",
        "OMP_NUM_THREADS": "6",
        "AWS_SECRET_ACCESS_KEY": "never-record-this",
    }
    kwargs = dict(
        parsed_args=args,
        argv=["runner.py", "--service-token", "sensitive-value",
              "--prediction-cache", str(cache)],
        selected_frames=[0, 2, 4],
        effective_frame_range={"start": 0, "end": 6, "step": 2},
        effective_values={"semantic_source": "cached"},
        cuda_mapping={"requested": True, "requested_physical_index": 3},
        native_module=module,
        environment=environment,
        python_executable=python,
        python_version="test-python",
        torch_module=fake_torch(tmp_path),
    )
    first = build_execution_metadata(**kwargs)
    second = build_execution_metadata(**kwargs)
    assert first == second
    assert first["argv"][2] == "<redacted>"
    assert first["parsed_args"]["service_token"] == "<redacted>"
    assert first["parsed_args"]["prediction_cache"] == str(cache.resolve())
    assert first["environment"] == {
        "CUDA_VISIBLE_DEVICES": "3", "OMP_NUM_THREADS": "6"
    }
    assert "AWS_SECRET_ACCESS_KEY" not in json.dumps(first)
    assert "must-not-be-read" not in json.dumps(first["dependencies"])
    assert first["selected_frames"] == [0, 2, 4]
    assert first["selected_frame_summary"] == {
        "count": 3,
        "first": 0,
        "last": 4,
        "regular_step": 2,
        "realized_exclusive_end": 6,
    }
    assert first["dependencies"]["gmmap_native_binding"]["sha256"] == (
        hashlib.sha256(b"native").hexdigest()
    )
    assert first["dependencies"]["python_executable"]["sha256"] == (
        hashlib.sha256(b"python").hexdigest()
    )
    assert first["dependencies"]["torch_python"]["sha256"] == (
        hashlib.sha256(b"torch python").hexdigest()
    )
    assert first["dependencies"]["torch_native_binding"]["sha256"] == (
        hashlib.sha256(b"torch native").hexdigest()
    )
    assert first["runtime"]["torch_num_threads"] == 6
    assert first["runtime"]["torch_num_interop_threads"] == 2
    unhashed = dict(first)
    recorded_hash = unhashed.pop("sha256")
    canonical = json.dumps(
        unhashed, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    assert recorded_hash == hashlib.sha256(canonical).hexdigest()


def test_cuda_is_not_queried_without_an_explicit_cuda_command():
    class ForbiddenCuda:
        def is_available(self):
            raise AssertionError("CUDA was queried")

    result = capture_cuda_mapping(
        None, cuda_requested=False,
        torch_module=SimpleNamespace(cuda=ForbiddenCuda()),
        nvidia_query=lambda unused: (_ for _ in ()).throw(
            AssertionError("nvidia-smi was queried")
        ),
    )
    assert result == {"requested": False}


def test_explicit_cuda_mapping_records_physical_logical_uuid_and_properties():
    class Cuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def current_device():
            return 0

        @staticmethod
        def get_device_name(index):
            assert index == 0
            return "Test GPU"

        @staticmethod
        def get_device_properties(index):
            assert index == 0
            return SimpleNamespace(
                major=9, minor=0, total_memory=123456, uuid="GPU-abc"
            )

    queried = []
    result = capture_cuda_mapping(
        7, cuda_requested=True,
        environment={"CUDA_VISIBLE_DEVICES": "7"},
        torch_module=SimpleNamespace(cuda=Cuda()),
        nvidia_query=lambda index: queried.append(index) or "7, GPU-abc, Test GPU",
    )
    assert queried == [7]
    assert result == {
        "requested": True,
        "requested_physical_index": 7,
        "cuda_visible_devices": "7",
        "torch_logical_index": 0,
        "torch_device_name": "Test GPU",
        "torch_device_uuid": "GPU-abc",
        "torch_device_uuid_status": "reported_and_matched",
        "compute_capability": [9, 0],
        "total_memory_bytes": 123456,
        "nvidia_smi": {
            "physical_index": 7,
            "uuid": "GPU-abc",
            "name": "Test GPU",
        },
    }
    with pytest.raises(RuntimeError, match="does not match"):
        capture_cuda_mapping(
            7, cuda_requested=True,
            environment={"CUDA_VISIBLE_DEVICES": "6"},
            torch_module=SimpleNamespace(cuda=Cuda()),
        )
    with pytest.raises(RuntimeError, match="device UUID"):
        capture_cuda_mapping(
            7, cuda_requested=True,
            environment={"CUDA_VISIBLE_DEVICES": "7"},
            torch_module=SimpleNamespace(cuda=Cuda()),
            nvidia_query=lambda unused: "7, GPU-different, Test GPU",
        )


def test_explicit_cuda_mapping_records_missing_torch_uuid():
    class OldCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def current_device():
            return 0

        @staticmethod
        def get_device_name(index):
            return "Old Test GPU"

        @staticmethod
        def get_device_properties(index):
            return SimpleNamespace(major=7, minor=5, total_memory=654321)

    result = capture_cuda_mapping(
        2, cuda_requested=True,
        environment={"CUDA_VISIBLE_DEVICES": "2"},
        torch_module=SimpleNamespace(cuda=OldCuda()),
        nvidia_query=lambda unused: "2, GPU-old, Old Test GPU",
    )
    assert result["torch_device_uuid"] is None
    assert result["torch_device_uuid_status"] == (
        "unavailable_in_torch_properties"
    )


def test_argv_and_environment_use_allowlists():
    assert sanitized_argv([
        "runner", "--api-key=value", "--password", "value", "--seed", "0",
    ]) == [
        "runner", "--api-key=<redacted>", "--password", "<redacted>",
        "--seed", "0",
    ]
    assert selected_environment({
        "PYTHONHASHSEED": "0", "MKL_NUM_THREADS": "4", "HOME": "/secret",
    }) == {"PYTHONHASHSEED": "0", "MKL_NUM_THREADS": "4"}


def test_outdoor_runner_captures_execution_before_gpu_work_and_writes_it():
    runner = (
        Path(__file__).resolve().parents[1]
        / "scripts/run-semantickitti-outdoor-benchmark.py"
    ).read_text(encoding="utf-8")
    env_position = runner.index('os.environ["CUDA_VISIBLE_DEVICES"]')
    capture_position = runner.index("cuda_mapping = capture_cuda_mapping(")
    native_position = runner.index("module = load_native_module()")
    provider_position = runner.index("provider = NARadioSemanticProvider(")
    execution_position = runner.index("execution = build_execution_metadata(")
    write_position = runner.index('write_json(output / "execution.json", execution)')
    frame_loop_position = runner.index(
        "for selected_frame_index, (frame, frame_input_s) in enumerate("
    )
    assert env_position < capture_position < native_position
    assert env_position < capture_position < provider_position
    assert native_position < execution_position < write_position < frame_loop_position
    assert runner.count("execution = build_execution_metadata(") == 1
    assert '"selected_frames": selected_frames' in runner
    assert '"execution": execution' in runner
    assert '"gmmap_native_build": str(build_dir.resolve())' in runner
    assert '"gmmap_native_build": build,' not in runner
