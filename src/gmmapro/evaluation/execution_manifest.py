"""Small, deterministic execution-provenance records for benchmark runners.

The helper deliberately hashes only executable code/bindings and the resolved
configuration. Dataset and cache paths are recorded through parsed arguments;
their potentially huge contents remain covered by each runner's existing weak
or strong cache fingerprint policy.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Mapping, Optional, Sequence


ENVIRONMENT_ALLOWLIST = (
    "CUDA_DEVICE_ORDER",
    "CUDA_VISIBLE_DEVICES",
    "CUBLAS_WORKSPACE_CONFIG",
    "PYTHONHASHSEED",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
SECRET_MARKERS = (
    "password", "passwd", "secret", "token", "api_key", "api-key",
    "access_key", "access-key", "credential", "private_key", "private-key",
)


def _is_secret_name(name: str) -> bool:
    normalized = str(name).strip().lower().replace("-", "_")
    return any(marker.replace("-", "_") in normalized for marker in SECRET_MARKERS)


def json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, Mapping):
        return {
            str(key): "<redacted>" if _is_secret_name(str(key)) else json_ready(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def sanitized_argv(argv: Sequence[str]) -> list[str]:
    """Return argv with values of credential-like options redacted."""
    result = []
    redact_next = False
    for raw in argv:
        value = str(raw)
        if redact_next:
            result.append("<redacted>")
            redact_next = False
            continue
        if value.startswith("--") and "=" in value:
            name, option_value = value.split("=", 1)
            result.append(
                "{}={}".format(name, "<redacted>")
                if _is_secret_name(name) else value
            )
            continue
        result.append(value)
        if value.startswith("--") and _is_secret_name(value):
            redact_next = True
    return result


def selected_environment(
    environment: Optional[Mapping[str, str]] = None,
) -> dict[str, str]:
    source = os.environ if environment is None else environment
    return {
        key: str(source[key]) for key in ENVIRONMENT_ALLOWLIST if key in source
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Optional[Path]) -> Optional[dict]:
    if path is None:
        return None
    requested = Path(path)
    resolved = requested.resolve()
    if not resolved.is_file():
        raise FileNotFoundError("execution dependency is not a file: {}".format(resolved))
    return {
        "path": str(requested),
        "resolved_path": str(resolved),
        "bytes": int(resolved.stat().st_size),
        "sha256": sha256_file(resolved),
    }


def capture_cuda_mapping(
    requested_physical_gpu: Optional[int],
    cuda_requested: bool,
    *,
    environment: Optional[Mapping[str, str]] = None,
    torch_module=None,
    nvidia_query: Optional[Callable[[int], str]] = None,
) -> dict:
    """Capture logical/physical CUDA mapping only for an explicit CUDA run."""
    if not cuda_requested:
        return {"requested": False}
    if requested_physical_gpu is None or int(requested_physical_gpu) < 0:
        raise ValueError("CUDA execution metadata requires an explicit physical GPU")
    environment = os.environ if environment is None else environment
    visible = environment.get("CUDA_VISIBLE_DEVICES")
    if visible != str(int(requested_physical_gpu)):
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES={} does not match requested GPU {}".format(
                visible, requested_physical_gpu
            )
        )
    if torch_module is None:
        import torch as torch_module
    if not torch_module.cuda.is_available():
        raise RuntimeError("explicit CUDA run has no available logical CUDA device")
    logical_device = int(torch_module.cuda.current_device())
    properties = torch_module.cuda.get_device_properties(logical_device)
    torch_uuid_value = getattr(properties, "uuid", None)
    if isinstance(torch_uuid_value, bytes):
        torch_uuid_value = torch_uuid_value.decode("ascii")
    torch_uuid = (
        None if torch_uuid_value is None or not str(torch_uuid_value).strip()
        else str(torch_uuid_value).strip()
    )
    if nvidia_query is None:
        def nvidia_query(index: int) -> str:
            return subprocess.check_output(
                [
                    "nvidia-smi", "--id={}".format(index),
                    "--query-gpu=index,uuid,name", "--format=csv,noheader,nounits",
                ],
                text=True,
            ).strip()
    nvidia_record = str(nvidia_query(int(requested_physical_gpu))).strip()
    nvidia_fields = [field.strip() for field in nvidia_record.split(",", 2)]
    if len(nvidia_fields) != 3:
        raise RuntimeError(
            "unexpected nvidia-smi GPU mapping record: {}".format(nvidia_record)
        )
    try:
        reported_physical_index = int(nvidia_fields[0])
    except ValueError as error:
        raise RuntimeError(
            "invalid nvidia-smi physical GPU index: {}".format(nvidia_fields[0])
        ) from error
    if reported_physical_index != int(requested_physical_gpu):
        raise RuntimeError(
            "nvidia-smi returned GPU {} for requested GPU {}".format(
                reported_physical_index, requested_physical_gpu
            )
        )
    nvidia_uuid = nvidia_fields[1]
    if torch_uuid is not None and torch_uuid.lower() != nvidia_uuid.lower():
        raise RuntimeError(
            "Torch device UUID {} does not match nvidia-smi UUID {}".format(
                torch_uuid, nvidia_uuid
            )
        )
    return {
        "requested": True,
        "requested_physical_index": int(requested_physical_gpu),
        "cuda_visible_devices": visible,
        "torch_logical_index": logical_device,
        "torch_device_name": str(torch_module.cuda.get_device_name(logical_device)),
        "torch_device_uuid": torch_uuid,
        "torch_device_uuid_status": (
            "reported_and_matched"
            if torch_uuid is not None else "unavailable_in_torch_properties"
        ),
        "compute_capability": [int(properties.major), int(properties.minor)],
        "total_memory_bytes": int(properties.total_memory),
        "nvidia_smi": {
            "physical_index": reported_physical_index,
            "uuid": nvidia_uuid,
            "name": nvidia_fields[2],
        },
    }


def _module_path(module) -> Optional[Path]:
    value = getattr(module, "__file__", None) if module is not None else None
    return None if value is None else Path(value)


def build_execution_metadata(
    parsed_args,
    argv: Sequence[str],
    selected_frames: Sequence[int],
    effective_frame_range: Mapping[str, Optional[int]],
    *,
    effective_values: Optional[Mapping[str, Any]] = None,
    cuda_mapping: Optional[Mapping[str, Any]] = None,
    native_module=None,
    environment: Optional[Mapping[str, str]] = None,
    python_executable: Optional[Path] = None,
    python_version: Optional[str] = None,
    torch_module=None,
) -> dict:
    """Build a self-hashed execution block without hashing caches or datasets."""
    if torch_module is None:
        import torch as torch_module
    python_executable = Path(python_executable or sys.executable)
    torch_c = getattr(torch_module, "_C", None)
    dependencies = {
        "python_executable": file_record(python_executable),
        "torch_python": file_record(_module_path(torch_module)),
        "torch_native_binding": file_record(_module_path(torch_c)),
        "gmmap_native_binding": file_record(_module_path(native_module)),
    }
    args_mapping = vars(parsed_args) if hasattr(parsed_args, "__dict__") else parsed_args
    frame_ids = [int(value) for value in selected_frames]
    regular_step = None
    if len(frame_ids) >= 2:
        deltas = [right - left for left, right in zip(frame_ids, frame_ids[1:])]
        if deltas and len(set(deltas)) == 1:
            regular_step = deltas[0]
    elif len(frame_ids) == 1:
        configured_step = effective_frame_range.get("step")
        regular_step = None if configured_step is None else int(configured_step)
    selected_frame_summary = {
        "count": len(frame_ids),
        "first": None if not frame_ids else frame_ids[0],
        "last": None if not frame_ids else frame_ids[-1],
        "regular_step": regular_step,
        "realized_exclusive_end": (
            None if not frame_ids or regular_step is None
            else frame_ids[-1] + regular_step
        ),
    }
    torch_num_threads = getattr(torch_module, "get_num_threads", None)
    torch_num_interop_threads = getattr(
        torch_module, "get_num_interop_threads", None
    )
    payload = {
        "schema_version": 1,
        "argv": sanitized_argv(argv),
        "parsed_args": json_ready(args_mapping),
        "effective_values": json_ready(effective_values or {}),
        "effective_frame_range": json_ready(effective_frame_range),
        "selected_frames": frame_ids,
        "selected_frame_summary": selected_frame_summary,
        "environment": selected_environment(environment),
        "cuda_mapping": json_ready(cuda_mapping or {"requested": False}),
        "runtime": {
            "python_version": str(python_version or sys.version),
            "torch_version": str(torch_module.__version__),
            "torch_cuda_version": str(getattr(torch_module.version, "cuda", None)),
            "torch_num_threads": (
                None if not callable(torch_num_threads) else int(torch_num_threads())
            ),
            "torch_num_interop_threads": (
                None if not callable(torch_num_interop_threads)
                else int(torch_num_interop_threads())
            ),
        },
        "dependencies": dependencies,
        "cache_hash_policy": (
            "cache and dataset paths are recorded in parsed_args; contents are not "
            "rehashed here and remain governed by the runner's existing fingerprints"
        ),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    payload["sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload
