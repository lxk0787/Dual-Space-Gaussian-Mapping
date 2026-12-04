import importlib.util
from pathlib import Path
import sys


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download-scannet-ovi18.py"
SPEC = importlib.util.spec_from_file_location("download_scannet_ovi18", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_ovi18_download_manifest_is_minimal_and_pinned(tmp_path: Path):
    tasks = MODULE.build_tasks(tmp_path)
    assert len(MODULE.SCENE_SIZES) == 18
    assert len(tasks) == 18 * 4 + 1
    assert sum(task.expected_bytes for task in tasks) == 20_214_178_798
    assert {task.kind for task in tasks} == {
        "sens",
        "labels",
        "segments",
        "aggregation",
        "label_map",
    }
    assert all("/v1/scans/" in task.url for task in tasks if task.kind == "sens")
    assert all("/v2/scans/" in task.url for task in tasks if task.kind in {"labels", "segments", "aggregation"})


def test_existing_file_is_size_checked(tmp_path: Path):
    destination = tmp_path / "tiny"
    destination.write_bytes(b"123")
    task = MODULE.DownloadTask("scene", "kind", "https://invalid", str(destination), 3)
    result = MODULE.download_one(task)
    assert result["status"] == "existing"
    assert result["actual_bytes"] == 3
