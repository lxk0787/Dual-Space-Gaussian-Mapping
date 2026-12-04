"""Utilities for auditable cross-protocol benchmark coverage matrices.

The module deliberately treats missing, blocked, failed and inapplicable cells as
different states.  In particular, it never turns unavailable instance metrics on
semantic-only TartanGround into numerical zeros.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping


VALID_CELL_STATES = frozenset({"success", "failed", "missing", "blocked", "not_applicable"})


def filtered_source_manifest_sha256(
    path: Path,
    *,
    include_prefixes: Iterable[str] = (),
    include_paths: Iterable[str] = (),
) -> str:
    """Hash the frozen runtime subset of a ``root-source.sha256`` manifest.

    Historical experiment trees can contain concurrently edited report or
    documentation files that never enter the mapper process.  Identity checks
    therefore hash explicitly named runtime paths while preserving the exact
    manifest lines and order written by ``capture-run-manifest.sh``.
    """
    prefixes = tuple(include_prefixes)
    exact = frozenset(include_paths)
    selected: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split(maxsplit=1)
        if len(fields) != 2:
            raise ValueError(f"malformed source manifest line: {line!r}")
        source_path = fields[1]
        if source_path in exact or source_path.startswith(prefixes):
            selected.append(line)
    if not selected:
        raise ValueError("source manifest contains no selected runtime paths")
    payload = ("\n".join(selected) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class BenchmarkCell:
    dataset: str
    method: str
    scene: str
    seed: int
    status: str
    artifact: str | None = None
    reason: str | None = None
    metrics: Mapping[str, float | None] | None = None

    def __post_init__(self) -> None:
        if self.status not in VALID_CELL_STATES:
            raise ValueError(f"invalid benchmark cell state: {self.status}")
        if self.status == "success" and self.artifact is None:
            raise ValueError("a successful benchmark cell must name its artifact")
        if self.status in {"failed", "blocked"} and not self.reason:
            raise ValueError(f"a {self.status} benchmark cell must explain why")

    def as_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "method": self.method,
            "scene": self.scene,
            "seed": self.seed,
            "status": self.status,
            "artifact": self.artifact,
            "reason": self.reason,
            "metrics": None if self.metrics is None else dict(self.metrics),
        }


def summarize_cells(cells: Iterable[BenchmarkCell]) -> dict[str, Any]:
    materialized = list(cells)
    counts = Counter(cell.status for cell in materialized)
    return {
        "expected_cells": len(materialized),
        "status_counts": {state: counts.get(state, 0) for state in sorted(VALID_CELL_STATES)},
        "complete": bool(materialized) and all(
            cell.status in {"success", "not_applicable"} for cell in materialized
        ),
    }


def read_scene_metrics(path: Path) -> tuple[str, Mapping[str, float | None]]:
    import json

    payload = json.loads(path.read_text())
    status = str(payload.get("status", "failed"))
    metrics = payload.get("metrics", {})
    if not isinstance(metrics, dict):
        raise ValueError(f"metrics must be an object: {path}")
    return status, metrics


def select_metrics(
    metrics: Mapping[str, Any], expected_names: Iterable[str]
) -> dict[str, float | None]:
    selected: dict[str, float | None] = {}
    for name in expected_names:
        value = metrics.get(name)
        if value is None:
            selected[name] = None
        elif isinstance(value, (int, float)):
            selected[name] = float(value)
        else:
            raise ValueError(f"metric {name!r} is not numeric or null")
    return selected
