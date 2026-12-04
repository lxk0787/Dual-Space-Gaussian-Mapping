"""Auditable construction of outdoor semantic-map runtime configuration."""

from __future__ import annotations

from dataclasses import fields
import json
from pathlib import Path
from typing import Any, Mapping, Optional

from .semantic_map import GaussianSemanticConfig


def load_extended_benchmark_json(path: Path, *, resolved: bool = False) -> dict:
    """Load a strict JSON config with deterministic relative inheritance."""

    path = Path(path).resolve()

    def reject_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r} in {path}")
            result[key] = value
        return result

    payload = json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicates
    )
    if not isinstance(payload, dict):
        raise ValueError(f"benchmark config must be a JSON object: {path}")
    if resolved:
        # Older archives contain an already-expanded payload AND a relative
        # `extends`. Never reload a potentially changed parent for frozen replay.
        if not isinstance(payload.get("resolved"), dict) or not all(
            isinstance(payload.get(key), dict) for key in ("dataset", "gmmap", "input")
        ):
            raise ValueError("explicit resolved input requires an archived runtime config")
        return {key: value for key, value in payload.items() if key != "extends"}
    parent = payload.get("extends")
    if parent is None:
        return payload
    parent_path = (path.parent / str(parent)).resolve()
    if parent_path == path:
        raise ValueError(f"benchmark config cannot extend itself: {path}")
    merged = load_extended_benchmark_json(parent_path)

    def update(base, change):
        result = dict(base)
        for key, value in change.items():
            if (
                key in result
                and isinstance(result[key], dict)
                and isinstance(value, dict)
            ):
                result[key] = update(result[key], value)
            else:
                result[key] = value
        return result

    return update(merged, payload)


def gaussian_semantic_config_from_mapping(
    parameters: Mapping[str, Any],
    *,
    semantic_stride: Optional[int] = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> GaussianSemanticConfig:
    """Build the complete semantic runtime config from a benchmark mapping.

    Benchmark JSON files also contain native-geometry, evaluator, and disclosure
    keys.  Only exact ``GaussianSemanticConfig`` field names are forwarded.  By
    deriving that set from the dataclass, newly added semantic controls cannot
    silently fall back to defaults in one dataset runner, which previously made
    a KITTI-360 run labelled "v17" behave like the early outdoor configuration.
    """

    accepted = {field.name for field in fields(GaussianSemanticConfig)}
    values = {key: value for key, value in parameters.items() if key in accepted}
    if semantic_stride is not None:
        values["semantic_stride"] = int(semantic_stride)
    if overrides:
        unknown = set(overrides) - accepted
        if unknown:
            raise KeyError(f"unknown Gaussian semantic override(s): {sorted(unknown)}")
        values.update(overrides)
    return GaussianSemanticConfig(**values)
