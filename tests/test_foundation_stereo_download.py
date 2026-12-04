import importlib.util
import json
from pathlib import Path
import subprocess

import pytest


def module():
    path = Path(__file__).resolve().parents[1]/"scripts/fetch-official-foundation-stereo.py"
    spec = importlib.util.spec_from_file_location("download_test", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.mark.parametrize("failure", [False, True])
def test_actual_subprocess_failure_is_preserved_and_no_fallback(tmp_path, monkeypatch, failure):
    mod = module()
    monkeypatch.setitem(mod.FILES, "test", (("cfg.yaml", "fixture", 4),))

    def run(argv, *, stdout, **kwargs):
        stdout.write("fixture original stdout/stderr\n")
        if not failure:
            Path(argv[-1]).write_bytes(b"1234")
        return subprocess.CompletedProcess(argv, 1 if failure else 0)

    monkeypatch.setattr(mod.subprocess, "run", run)
    assert mod.fetch("test", tmp_path/"weights", tmp_path/"audit") == int(failure)
    manifest = json.loads((tmp_path/"audit/manifest.json").read_text())
    assert manifest["commands"][0]["returncode"] == int(failure)
    assert manifest["status"] == ("failed" if failure else "complete")
    assert bool(manifest["failures"]) is failure
    assert (tmp_path/"weights/test/cfg.yaml").exists() is not failure
    assert "original stdout/stderr" in (tmp_path/"audit/cfg.yaml.download.log").read_text()
    with pytest.raises(FileExistsError):
        mod.fetch("test", tmp_path/"weights", tmp_path/"audit")


def test_independent_artifact_does_not_claim_complete_checkpoint(tmp_path, monkeypatch):
    mod = module()
    monkeypatch.setitem(mod.FILES, "test", (("cfg.yaml", "cfg", 4), ("model_best_bp2.pth", "model", 4)))
    def run(argv, **kwargs):
        assert "model" in argv and "cfg" not in argv
        Path(argv[-1]).write_bytes(b"1234")
        return subprocess.CompletedProcess(argv, 0)
    monkeypatch.setattr(mod.subprocess, "run", run)
    assert mod.fetch("test", tmp_path/"weights", tmp_path/"audit", selected_file="model_best_bp2.pth") == 0
    manifest = json.loads((tmp_path/"audit/manifest.json").read_text())
    assert manifest["selected_files"] == ["model_best_bp2.pth"]
    assert manifest["checkpoint_ready"] is False
