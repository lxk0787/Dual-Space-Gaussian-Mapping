import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "prepare-findanything-build.py"
PATCH = ROOT / "patches" / "findanything" / "0001-build-use-hashed-external-model-directory.patch"


def _load_script():
    spec = importlib.util.spec_from_file_location("prepare_findanything_build", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_findanything_profile_requires_only_selected_esam_and_clip():
    module = _load_script()
    original = module.required_models("original")
    fast = module.required_models("fast")
    assert [item.filename for item in original] == [
        "esam-model-original.pt",
        "vl-vision-model.pt",
    ]
    assert [item.filename for item in fast] == [
        "esam-model-fast.pt",
        "vl-vision-model.pt",
    ]
    assert sum(item.expected_bytes for item in original) == 1_011_769_681
    assert sum(item.expected_bytes for item in fast) == 935_817_375


def test_model_audit_rejects_corruption_without_copying(tmp_path):
    module = _load_script()
    selected = module.required_models("original")
    for item in selected:
        path = tmp_path / item.filename
        path.write_bytes(b"not the checkpoint")
    records, blockers = module.inspect_models(tmp_path, "original")
    selected_records = {row["filename"]: row for row in records if row["required_for_selected_target"]}
    assert set(selected_records) == {item.filename for item in selected}
    assert all(row["status"] == "size_mismatch" for row in selected_records.values())
    assert len(blockers) == 2
    assert {path.name for path in tmp_path.iterdir()} == {item.filename for item in selected}


def test_artifact_audit_requires_external_model_links_and_vocabulary(tmp_path, monkeypatch):
    module = _load_script()
    build = tmp_path / "build"
    models = tmp_path / "models"
    build.mkdir()
    models.mkdir()
    executable = build / module.TARGET
    executable.write_bytes(Path("/bin/true").read_bytes())
    executable.chmod(0o755)
    for item in module.required_models("original"):
        checkpoint = models / item.filename
        checkpoint.write_bytes(b"synthetic checkpoint")
        (build / item.runtime_name).symlink_to(checkpoint)
    (build / "small_voc.yml.gz").write_bytes(b"synthetic vocabulary")

    artifact, blockers = module.inspect_build_artifact(build, models, "original")
    assert blockers == []
    assert artifact["exists"] is True
    assert artifact["executable_bit"] is True
    assert artifact["missing_shared_libraries"] == []
    assert all(
        row.get("correct_target", True) for row in artifact["runtime_assets"]
    )

    (build / "esam-model.pt").unlink()
    _, blockers = module.inspect_build_artifact(build, models, "original")
    assert any("runtime model link" in blocker for blocker in blockers)


def test_generated_commands_are_native_targeted_and_disable_downloads(tmp_path):
    module = _load_script()
    source = tmp_path / "source"
    build = tmp_path / "build"
    models = tmp_path / "models"
    torch = tmp_path / "torch"
    configure, compile_command = module.cmake_commands(
        source, build, models, torch, "original", False, 6
    )
    assert "-DUSE_NN=ON" in configure
    assert "-DUSE_COLIDMAP=ON" in configure
    assert "-DBUILD_ROS2=OFF" in configure
    assert "-DHAVE_LIBREALSENSE=OFF" in configure
    assert "-DOKVIS_DOWNLOAD_MODELS=OFF" in configure
    assert "-DOKVIS_MODEL_PROFILE=findanything" in configure
    assert f"-DOKVIS_MODEL_DIR={models}" in configure
    assert "-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc" in configure
    assert "-DCMAKE_CUDA_ARCHITECTURES=89" in configure
    assert module.torch_cuda_arch_list("89") == "8.9"
    assert module.torch_cuda_arch_list("75;89") == "7.5;8.9"
    assert compile_command == [
        "cmake",
        "--build",
        str(build),
        "--target",
        module.TARGET,
        "--parallel",
        "6",
    ]


def test_default_parallelism_is_pinned_to_six(monkeypatch):
    module = _load_script()
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)])
    assert module.parse_args().jobs == 6


def test_upstream_audit_accepts_only_reviewed_cmake_edit(tmp_path, monkeypatch):
    module = _load_script()
    repository = tmp_path / "upstream"
    repository.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
    subprocess.run(["git", "checkout", "-q", "-b", "main"], cwd=repository, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=repository, check=True)
    subprocess.run(["git", "config", "user.name", "FindAnything test"], cwd=repository, check=True)
    cmake = repository / "CMakeLists.txt"
    cmake.write_text("project(upstream)\n", encoding="utf-8")
    subprocess.run(["git", "add", "CMakeLists.txt"], cwd=repository, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=repository, check=True)
    pinned = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip()
    baseline = "baseline/test"
    development = "dev/test"
    subprocess.run(["git", "branch", baseline, pinned], cwd=repository, check=True)
    subprocess.run(["git", "switch", "-q", "-c", development], cwd=repository, check=True)
    cmake.write_text("project(upstream)\nset(OKVIS_MODEL_DIR)\n", encoding="utf-8")
    diff = subprocess.check_output(
        ["git", "diff", "--binary", pinned, "--", "CMakeLists.txt"], cwd=repository
    )
    monkeypatch.setattr(module, "PINNED_COMMIT", pinned)
    monkeypatch.setattr(module, "BASELINE_BRANCH", baseline)
    monkeypatch.setattr(module, "DEVELOPMENT_BRANCH", development)
    monkeypatch.setattr(module, "EXPECTED_CMAKE_DIFF_SHA256", hashlib.sha256(diff).hexdigest())
    monkeypatch.setattr(module, "SUBMODULES", {})

    state, blockers = module.inspect_upstream(repository)
    assert state["head"] == pinned
    assert state["branch"] == module.DEVELOPMENT_BRANCH
    assert state["baseline_commit"] == pinned
    assert state["dirty_entries"] == [" M CMakeLists.txt"]
    assert state["adapted_cmake_diff_sha256"] == module.EXPECTED_CMAKE_DIFF_SHA256
    assert blockers == []

    (repository / "README.md").write_text("unrelated\n", encoding="utf-8")
    _, blockers = module.inspect_upstream(repository)
    assert any("unrelated dirty paths" in item for item in blockers)


def test_expected_configure_patch_requires_exact_reviewed_copy(tmp_path):
    module = _load_script()
    child = tmp_path / "external" / "DBoW2"
    reviewed = tmp_path / "external" / "patches" / "DBoW2"
    child.mkdir(parents=True)
    reviewed.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=child, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=child, check=True)
    subprocess.run(["git", "config", "user.name", "FindAnything test"], cwd=child, check=True)
    generated_cmake = child / "CMakeLists.txt"
    generated_cmake.write_text("project(original)\n", encoding="utf-8")
    subprocess.run(["git", "add", "CMakeLists.txt"], cwd=child, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=child, check=True)
    generated_cmake.write_text("project(reviewed)\n", encoding="utf-8")
    (reviewed / "CMakeLists.txt").write_text("project(reviewed)\n", encoding="utf-8")

    assert module.is_expected_configure_patch(tmp_path, "external/DBoW2")
    generated_cmake.write_text("project(unreviewed)\n", encoding="utf-8")
    assert not module.is_expected_configure_patch(tmp_path, "external/DBoW2")


def test_cmake_external_model_path_is_opt_in_and_default_download_path_remains():
    source = PATCH.read_text(encoding="utf-8")
    assert 'set(OKVIS_MODEL_DIR "" CACHE PATH' in source
    assert "elseif(NOT OKVIS_DOWNLOAD_MODELS)" in source
    assert '-  set(DEPTH_ACCURACY_URL "https://cvg.cit.tum.de/' not in source
    assert "-    file(DOWNLOAD" not in source
    assert "create_symlink" in source
    assert "COPY_ON_ERROR" not in source
    assert "+    if(USE_COLIDMAP)" in source
    assert "+      add_executable(okvis2x_app_language_synchronous" in source


def test_dry_run_is_read_only_and_payload_is_self_consistent(tmp_path, monkeypatch, capsys):
    module = _load_script()
    build_dir = tmp_path / "build-never-created"
    manifest = tmp_path / "manifest-never-written.json"
    monkeypatch.setattr(
        module,
        "inspect_upstream",
        lambda source: (
            {
                "path": str(source),
                "submodules": [
                    {"path": "external/a", "status": "initialized"},
                    {"path": "external/b", "status": "uninitialized"},
                ],
            },
            [],
        ),
    )
    monkeypatch.setattr(
        module,
        "inspect_models",
        lambda model_dir, variant: ([{"filename": "synthetic", "status": "verified"}], []),
    )
    monkeypatch.setattr(
        module,
        "inspect_system",
        lambda torch_dir, use_gpu: ([{"name": "synthetic", "available": True}], [], 1),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--dry-run",
            "--source",
            str(tmp_path / "source"),
            "--build-dir",
            str(build_dir),
            "--model-dir",
            str(tmp_path / "models"),
            "--manifest",
            str(manifest),
        ],
    )
    assert module.main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "dry-run"
    assert payload["configuration"]["auto_download_models"] is False
    assert payload["configuration"]["torch_cuda_arch_list"] == "8.9"
    assert payload["configuration"]["cuda_visible_devices"] == ""
    assert payload["expected_downloads"]["submodules"] == ["external/b"]
    assert payload["blockers"] == [
        "uninitialized pinned submodules (pass --init-submodules only after approving their network/disk cost): external/b"
    ]
    assert not build_dir.exists()
    assert not manifest.exists()


def test_preflight_failure_is_written_to_manifest(tmp_path, monkeypatch, capsys):
    module = _load_script()
    manifest = tmp_path / "preflight" / "manifest.json"
    monkeypatch.setattr(
        module,
        "inspect_upstream",
        lambda source: ({"path": str(source), "submodules": []}, []),
    )
    monkeypatch.setattr(module, "inspect_models", lambda model_dir, variant: ([], []))
    monkeypatch.setattr(
        module,
        "inspect_system",
        lambda torch_dir, use_gpu: ([], ["missing system dependency: synthetic"], 1),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--source",
            str(tmp_path / "source"),
            "--model-dir",
            str(tmp_path / "models"),
            "--manifest",
            str(manifest),
        ],
    )
    assert module.main() == 2
    capsys.readouterr()
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["ready"] is False
    assert payload["failure_stage"] == "preflight"
    assert payload["returncode"] == 2
    assert payload["blockers"] == ["missing system dependency: synthetic"]


def test_model_catalog_hashes_match_cmake_constants():
    module = _load_script()
    cmake = PATCH.read_text(encoding="utf-8")
    for item in module.MODEL_SPECS:
        assert item.sha256 in cmake
        assert len(item.sha256) == hashlib.sha256().digest_size * 2
