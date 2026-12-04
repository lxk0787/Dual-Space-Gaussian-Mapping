from pathlib import Path

import pytest

from gmmapro.evaluation.benchmark_matrix import (
    BenchmarkCell,
    filtered_source_manifest_sha256,
    read_scene_metrics,
    select_metrics,
    summarize_cells,
)


def test_filtered_source_manifest_hash_ignores_nonruntime_files(tmp_path: Path):
    source = tmp_path / "root-source.sha256"
    source.write_text(
        "a  docs/report.md\n"
        "b  scripts/run-replica-benchmark.py\n"
        "c  src/gmmapro/backend.py\n",
        encoding="utf-8",
    )
    digest = filtered_source_manifest_sha256(
        source,
        include_prefixes=("src/",),
        include_paths=("scripts/run-replica-benchmark.py",),
    )
    source.write_text(
        "changed  docs/report.md\n"
        "b  scripts/run-replica-benchmark.py\n"
        "c  src/gmmapro/backend.py\n",
        encoding="utf-8",
    )
    assert filtered_source_manifest_sha256(
        source,
        include_prefixes=("src/",),
        include_paths=("scripts/run-replica-benchmark.py",),
    ) == digest


def test_filtered_source_manifest_requires_selected_paths(tmp_path: Path):
    source = tmp_path / "root-source.sha256"
    source.write_text("a  docs/report.md\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no selected runtime paths"):
        filtered_source_manifest_sha256(source, include_prefixes=("src/",))


def test_states_remain_distinct_and_missing_is_not_complete():
    cells = [
        BenchmarkCell("replica", "ovi", "office0", 0, "success", artifact="a.json"),
        BenchmarkCell("replica", "ovi", "office0", 1, "missing"),
        BenchmarkCell("tartanground", "ovi", "Downtown", 0, "not_applicable"),
        BenchmarkCell("scannet", "ovi", "scene0011_00", 0, "blocked", reason="no data"),
    ]
    summary = summarize_cells(cells)
    assert summary["complete"] is False
    assert summary["status_counts"]["success"] == 1
    assert summary["status_counts"]["missing"] == 1
    assert summary["status_counts"]["not_applicable"] == 1
    assert summary["status_counts"]["blocked"] == 1


def test_success_requires_artifact_and_blocked_requires_reason():
    with pytest.raises(ValueError):
        BenchmarkCell("replica", "ovi", "office0", 0, "success")
    with pytest.raises(ValueError):
        BenchmarkCell("scannet", "ovi", "scene0011_00", 0, "blocked")


def test_read_and_select_metrics_preserves_null(tmp_path: Path):
    source = tmp_path / "scene_metrics.json"
    source.write_text('{"status":"success","metrics":{"semantic_miou":0.5}}')
    status, metrics = read_scene_metrics(source)
    assert status == "success"
    assert select_metrics(metrics, ["semantic_miou", "instance_ap50"]) == {
        "semantic_miou": 0.5,
        "instance_ap50": None,
    }
