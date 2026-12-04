#!/usr/bin/env python3
"""Audit and drive a no-auto-download native FindAnything build.

This script never installs packages or downloads checkpoints.  Git submodules
are initialized only with the explicit ``--init-submodules`` flag; their
checked-out commits remain under the upstream tree in /data.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Sequence


PINNED_COMMIT = "38043e4afe56d9b32a98434cc74e723737dd2bce"
BASELINE_BRANCH = "baseline/findanything-38043e4"
DEVELOPMENT_BRANCH = "dev/findanything-external-model-build"
TARGET = "okvis2x_app_language_synchronous"

# Updated together with patches/findanything/0001-*.patch.  This permits the
# one reviewable uncommitted upstream edit while rejecting unrelated dirt.
EXPECTED_CMAKE_DIFF_SHA256 = "f6876797ec0d6e3f9888359b435e18d16a9dbae67715e4d6aea03ab79243ab0f"


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    runtime_name: str | None
    sha256: str
    expected_bytes: int
    url: str
    role: str


MODEL_SPECS = (
    ModelSpec(
        "stereo-mix-sigma.pt",
        "depth-model.pt",
        "33e7016865560adca17e4402624abfa495d0016ea0a6fb3091c18ed73f439165",
        32_708_556,
        "https://cvg.cit.tum.de/webshare/g/srl-models/unimatch/stereo-mix-sigma.pt",
        "depth-accuracy",
    ),
    ModelSpec(
        "stereo-indoor-sigma.pt",
        "depth-model.pt",
        "75d3a68b0a18e8ff1b20ac1e4b75a094d595c57cf52482485d4e8049782fe4c8",
        10_159_820,
        "https://cvg.cit.tum.de/webshare/g/srl-models/unimatch/stereo-indoor-sigma.pt",
        "depth-fast",
    ),
    ModelSpec(
        "mvs-model.pt",
        "mvs-model.pt",
        "1f37ee7499b1b38dfdb11208b859cf02c127e5f120e9db3ed34847ff14eb6633",
        279_142_161,
        "https://cvg.cit.tum.de/webshare/g/srl-models/mvs/mvs-sigma.pt",
        "depth-fusion",
    ),
    ModelSpec(
        "esam-model-original.pt",
        "esam-model.pt",
        "428d6c0409fffa6f9b5ce713ca635d22b2f4800817c1e4daed323d5c2e38735e",
        155_358_862,
        "https://cvg.cit.tum.de/webshare/g/srl-models/findanything/esam-model-original.pt",
        "findanything-required-original",
    ),
    ModelSpec(
        "esam-model-fast.pt",
        "esam-model.pt",
        "dd76bfa171b70ea580be5361c04f936051f1be5780e57e369c310c8610c24d0f",
        79_406_556,
        "https://cvg.cit.tum.de/webshare/g/srl-models/findanything/esam-model-fast.pt",
        "findanything-alternative-fast",
    ),
    ModelSpec(
        "vl-vision-model.pt",
        "vl-vision-model.pt",
        "fbd6423f00f9389a3c9ada9d5b49205ac935afcc6a32230d2c061f057e3907fa",
        856_410_819,
        "https://cvg.cit.tum.de/webshare/g/srl-models/findanything/vl-vision-model.pt",
        "findanything-required",
    ),
)

SUBMODULES = {
    "external/DBoW2": "3924753db6145f12618e7de09b7e6b258db93c6e",
    "external/brisk": "1ef8b42a5c2fdd0e0c976f3ab7b179806381f570",
    "external/ceres-solver": "85331393dc0dff09f6fb9903ab0c4bfa3e134b01",
    "external/googletest": "58d77fa8070e8cec2dc1ed015d66b454c8d78850",
    "external/opengv": "91f4b19c73450833a40e463ad3648aae80b3a7f3",
    "external/opengv/python/pybind11": "9a19306fbf30642ca331d0ec88e7da54a96860f9",
    "external/opengv/python/pybind11/tools/clang": "6a00cbc4a9b8e68b71caf7f774b3f9c753ae84d5",
    "supereight2": "f98c56405e83605334da691f22a88dae84ffe6f1",
    "supereight2/third_party/googletest": "e2239ee6043f73722e7aa812a459f54a28552929",
    "supereight2/third_party/srl_projection": "2f1de25fff2a5f4351344a60cd5ee8fc42f971c7",
}

SYSTEM_REQUIREMENTS = (
    ("cmake>=3.17", ("cmake",)),
    ("ninja", ("ninja",)),
    ("gcc/g++", ("g++",)),
    ("git", ("git",)),
    ("OpenCV", ("/usr/lib/x86_64-linux-gnu/cmake/opencv4/OpenCVConfig.cmake",)),
    ("Eigen3", ("/usr/lib/cmake/eigen3/Eigen3Config.cmake",)),
    ("Boost filesystem", ("/usr/lib/x86_64-linux-gnu/libboost_filesystem.so",)),
    ("LAPACK/BLAS", ("/usr/lib/x86_64-linux-gnu/liblapack.so",)),
    ("PCL", ("/usr/lib/x86_64-linux-gnu/cmake/pcl/PCLConfig.cmake",)),
    ("google-glog", ("/usr/include/glog/logging.h", "/usr/lib/x86_64-linux-gnu/libglog.so")),
    ("GeographicLib", ("/usr/include/GeographicLib", "/usr/lib/x86_64-linux-gnu/libGeographic.so")),
)

# external/CMakeLists.txt deliberately copies these reviewed wrappers into the
# checked-out submodules during configure.  Treat only an exact copy as an
# expected generated change; every other nested edit remains a blocker.
CONFIGURE_PATCHES = {
    "external/DBoW2": ("CMakeLists.txt", "external/patches/DBoW2/CMakeLists.txt"),
    "external/opengv": ("CMakeLists.txt", "external/patches/opengv/CMakeLists.txt"),
}


def run(command: Sequence[str], *, cwd: Path | None = None) -> str:
    return subprocess.check_output(command, cwd=cwd, text=True, stderr=subprocess.STDOUT).strip()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def run_logged(
    command: Sequence[str],
    *,
    cwd: Path,
    log_path: Path,
    env_overrides: dict[str, str] | None = None,
) -> None:
    """Run one build stage while streaming and retaining its complete output."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(env_overrides or {})
    with log_path.open("a", encoding="utf-8") as log:
        environment_prefix = " ".join(
            f"{name}={value}" for name, value in sorted((env_overrides or {}).items())
        )
        log.write("$ " + (environment_prefix + " " if environment_prefix else "") + " ".join(command) + "\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=environment,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        returncode = process.wait()
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)


def required_models(esam_variant: str) -> tuple[ModelSpec, ...]:
    esam_name = f"esam-model-{esam_variant}.pt"
    return tuple(
        spec for spec in MODEL_SPECS if spec.filename in {esam_name, "vl-vision-model.pt"}
    )


def inspect_build_artifact(
    build_dir: Path, model_dir: Path, esam_variant: str
) -> tuple[dict, list[str]]:
    blockers: list[str] = []
    executable = build_dir / TARGET
    artifact: dict = {
        "executable": str(executable),
        "exists": executable.is_file(),
        "executable_bit": os.access(executable, os.X_OK),
        "bytes": executable.stat().st_size if executable.is_file() else None,
        "sha256": sha256_file(executable) if executable.is_file() else None,
    }
    if not executable.is_file() or not os.access(executable, os.X_OK):
        blockers.append(f"built target missing or not executable: {executable}")

    runtime_assets: list[dict] = []
    for spec in required_models(esam_variant):
        runtime_path = build_dir / spec.runtime_name
        expected_path = model_dir / spec.filename
        correct_target = (
            runtime_path.is_symlink()
            and runtime_path.exists()
            and runtime_path.resolve() == expected_path.resolve()
        )
        runtime_assets.append(
            {
                "path": str(runtime_path),
                "expected_target": str(expected_path),
                "is_symlink": runtime_path.is_symlink(),
                "correct_target": correct_target,
            }
        )
        if not correct_target:
            blockers.append(f"runtime model link is missing or incorrect: {runtime_path}")
    vocabulary = build_dir / "small_voc.yml.gz"
    runtime_assets.append(
        {
            "path": str(vocabulary),
            "required_role": "DBoW2 vocabulary",
            "exists": vocabulary.is_file(),
        }
    )
    if not vocabulary.is_file():
        blockers.append(f"runtime vocabulary missing: {vocabulary}")
    artifact["runtime_assets"] = runtime_assets

    if executable.is_file():
        ldd = subprocess.run(["ldd", str(executable)], text=True, capture_output=True, check=False)
        missing = [line.strip() for line in ldd.stdout.splitlines() if "not found" in line]
        artifact["ldd_returncode"] = ldd.returncode
        artifact["missing_shared_libraries"] = missing
        if ldd.returncode or missing:
            blockers.append(
                f"built target has unresolved dynamic dependencies: returncode={ldd.returncode}, missing={missing}"
            )
    return artifact, blockers


def inspect_models(model_dir: Path, esam_variant: str) -> tuple[list[dict], list[str]]:
    required = {spec.filename for spec in required_models(esam_variant)}
    records: list[dict] = []
    blockers: list[str] = []
    for spec in MODEL_SPECS:
        path = model_dir / spec.filename
        record = {**asdict(spec), "path": str(path), "required_for_selected_target": spec.filename in required}
        if not path.is_file():
            record["status"] = "missing"
            record["actual_bytes"] = None
            record["actual_sha256"] = None
            if spec.filename in required:
                blockers.append(f"missing required model: {path}")
        else:
            record["actual_bytes"] = path.stat().st_size
            record["actual_sha256"] = sha256_file(path)
            if record["actual_bytes"] != spec.expected_bytes:
                record["status"] = "size_mismatch"
                if spec.filename in required:
                    blockers.append(
                        f"model size mismatch: {path}: {record['actual_bytes']} != {spec.expected_bytes}"
                    )
            elif record["actual_sha256"] != spec.sha256:
                record["status"] = "hash_mismatch"
                if spec.filename in required:
                    blockers.append(f"model SHA256 mismatch: {path}")
            else:
                record["status"] = "verified"
        records.append(record)
    return records, blockers


def inspect_system(torch_dir: Path, use_gpu: bool) -> tuple[list[dict], list[str], int | None]:
    records: list[dict] = []
    blockers: list[str] = []
    for name, probes in SYSTEM_REQUIREMENTS:
        found = []
        for probe in probes:
            if probe.startswith("/"):
                found.append(Path(probe).exists())
            else:
                found.append(shutil.which(probe) is not None)
        status = all(found)
        records.append({"name": name, "available": status, "probes": list(probes)})
        if not status:
            blockers.append(f"missing system dependency: {name}")

    torch_config = torch_dir / "TorchConfig.cmake"
    torch_abi: int | None = None
    if not torch_config.is_file():
        blockers.append(f"missing TorchConfig.cmake: {torch_config}")
    else:
        match = re.search(
            r"_GLIBCXX_USE_CXX11_ABI=(\d)", torch_config.read_text(encoding="utf-8", errors="replace")
        )
        if match:
            torch_abi = int(match.group(1))
        else:
            blockers.append(f"could not determine LibTorch C++ ABI from {torch_config}")
    records.append(
        {
            "name": "LibTorch",
            "available": torch_config.is_file(),
            "torch_dir": str(torch_dir),
            "glibcxx_use_cxx11_abi": torch_abi,
            "readme_required_abi": 1,
        }
    )
    torch_root = torch_dir.parents[2] if len(torch_dir.parents) >= 3 else torch_dir
    torch_uses_cuda = (torch_root / "lib" / "libtorch_cuda.so").is_file()
    if use_gpu or torch_uses_cuda:
        nvcc_path = Path("/usr/local/cuda/bin/nvcc")
        nvcc = str(nvcc_path) if nvcc_path.is_file() else shutil.which("nvcc")
        records.append(
            {
                "name": "CUDA toolkit/nvcc",
                "available": nvcc is not None,
                "path": nvcc,
                "required_by_cuda_libtorch": torch_uses_cuda,
            }
        )
        if nvcc is None:
            blockers.append("CUDA LibTorch requires nvcc, which is not available")
    return records, blockers, torch_abi


def is_expected_configure_patch(source: Path, submodule_path: str) -> bool:
    generated_name, reviewed_name = CONFIGURE_PATCHES[submodule_path]
    generated = source / submodule_path / generated_name
    reviewed = source / reviewed_name
    if not generated.is_file() or not reviewed.is_file() or generated.read_bytes() != reviewed.read_bytes():
        return False
    child_status = subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=source / submodule_path,
        text=True,
    ).splitlines()
    return child_status == [f" M {generated_name}"]


def inspect_upstream(source: Path) -> tuple[dict, list[str]]:
    blockers: list[str] = []
    try:
        run(["git", "rev-parse", "--git-dir"], cwd=source)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"path": str(source), "status": "not_git"}, [f"not a Git checkout: {source}"]
    head = run(["git", "rev-parse", "HEAD"], cwd=source)
    branch = run(["git", "branch", "--show-current"], cwd=source)
    baseline = ""
    try:
        baseline = run(["git", "rev-parse", BASELINE_BRANCH], cwd=source)
    except subprocess.CalledProcessError:
        blockers.append(f"missing baseline branch: {BASELINE_BRANCH}")
    if baseline and baseline != PINNED_COMMIT:
        blockers.append(f"baseline branch moved: {baseline} != {PINNED_COMMIT}")
    ancestry = subprocess.run(
        ["git", "merge-base", "--is-ancestor", PINNED_COMMIT, head], cwd=source, check=False
    )
    if ancestry.returncode != 0:
        blockers.append(f"upstream HEAD does not descend from pinned commit: {head}")
    if branch != DEVELOPMENT_BRANCH:
        blockers.append(f"unexpected upstream branch: {branch} != {DEVELOPMENT_BRANCH}")

    porcelain = subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"], cwd=source, text=True
    ).rstrip("\n")
    entries = [line for line in porcelain.splitlines() if line]
    expected_generated_changes: list[str] = []
    unexpected_entries: list[str] = []
    for entry in entries:
        path = entry[3:] if len(entry) >= 4 else ""
        if entry == " M CMakeLists.txt":
            continue
        if path in CONFIGURE_PATCHES and is_expected_configure_patch(source, path):
            expected_generated_changes.append(path)
            continue
        unexpected_entries.append(entry)
    if unexpected_entries:
        blockers.append(f"upstream has unrelated dirty paths: {unexpected_entries}")
    diff = subprocess.check_output(
        ["git", "diff", "--binary", PINNED_COMMIT, "--", "CMakeLists.txt"], cwd=source
    )
    cmake_diff_sha = hashlib.sha256(diff).hexdigest()
    if cmake_diff_sha != EXPECTED_CMAKE_DIFF_SHA256:
        blockers.append("CMakeLists.txt does not match the reviewed FindAnything adaptation")

    raw_submodules = subprocess.check_output(
        ["git", "submodule", "status", "--recursive"], cwd=source, text=True
    ).rstrip("\n")
    submodules = []
    for line in raw_submodules.splitlines():
        match = re.match(r"^(.)([0-9a-f]{40})\s+(\S+)", line)
        if not match:
            blockers.append(f"unparsed submodule status: {line}")
            continue
        marker, commit, path = match.groups()
        expected = SUBMODULES.get(path)
        status = "initialized" if marker == " " else "uninitialized" if marker == "-" else "mismatch"
        submodules.append(
            {"path": path, "commit": commit, "expected_commit": expected, "marker": marker, "status": status}
        )
        if expected != commit:
            blockers.append(f"submodule commit mismatch: {path}: {commit} != {expected}")
    missing_paths = sorted(set(SUBMODULES) - {row["path"] for row in submodules})
    if missing_paths:
        blockers.append(f"submodule declarations missing from status: {missing_paths}")
    return (
        {
            "path": str(source),
            "head": head,
            "branch": branch,
            "expected_development_branch": DEVELOPMENT_BRANCH,
            "baseline_branch": BASELINE_BRANCH,
            "baseline_commit": baseline,
            "dirty_entries": entries,
            "expected_configure_generated_changes": expected_generated_changes,
            "adapted_cmake_diff_sha256": cmake_diff_sha,
            "submodules": submodules,
        },
        blockers,
    )


def cmake_commands(
    source: Path,
    build_dir: Path,
    model_dir: Path,
    torch_dir: Path,
    esam_variant: str,
    use_gpu: bool,
    jobs: int,
    cuda_architectures: str = "89",
) -> tuple[list[str], list[str]]:
    configure = [
        "cmake",
        "-S",
        str(source),
        "-B",
        str(build_dir),
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_APPS=ON",
        "-DBUILD_TESTS=OFF",
        "-DBUILD_ROS2=OFF",
        "-DHAVE_LIBREALSENSE=OFF",
        "-DUSE_NN=ON",
        f"-DUSE_GPU={'ON' if use_gpu else 'OFF'}",
        "-DUSE_COLIDMAP=ON",
        f"-DOKVIS_MODEL_DIR={model_dir}",
        "-DOKVIS_DOWNLOAD_MODELS=OFF",
        "-DOKVIS_MODEL_PROFILE=findanything",
        f"-DOKVIS_ESAM_MODEL_VARIANT={esam_variant}",
        f"-DTorch_DIR={torch_dir}",
        "-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc",
        f"-DCMAKE_CUDA_ARCHITECTURES={cuda_architectures}",
    ]
    build = ["cmake", "--build", str(build_dir), "--target", TARGET, "--parallel", str(jobs)]
    return configure, build


def torch_cuda_arch_list(cmake_architectures: str) -> str:
    """Translate pinned CMake integer architectures to LibTorch's dotted syntax."""
    translated: list[str] = []
    for architecture in cmake_architectures.split(";"):
        if not architecture.isdigit() or len(architecture) < 2:
            raise ValueError(f"unsupported CUDA architecture: {architecture!r}")
        translated.append(f"{architecture[:-1]}.{architecture[-1]}")
    return ";".join(translated)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/data/external/OKVIS2-X"))
    parser.add_argument("--build-dir", type=Path, default=Path("/data/build/OKVIS2-X-findanything"))
    parser.add_argument("--model-dir", type=Path, default=Path("/checkpoints/FindAnything"))
    parser.add_argument(
        "--torch-dir",
        type=Path,
        default=Path("/opt/conda/envs/gmmappro/lib/python3.8/site-packages/torch/share/cmake/Torch"),
    )
    parser.add_argument("--manifest", type=Path, default=Path("/runs/findanything-build-prep/manifest.json"))
    parser.add_argument("--esam-variant", choices=("original", "fast"), default="original")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--use-gpu", action="store_true", help="Enable CMake CUDA language; requires nvcc")
    parser.add_argument(
        "--cuda-architectures",
        default="89",
        help="Semicolon-separated CMake CUDA architectures; 89 is the pinned RTX 4090 build target",
    )
    parser.add_argument("--allow-torch-abi-zero", action="store_true")
    parser.add_argument("--init-submodules", action="store_true")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--configure", action="store_true")
    action.add_argument("--build", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.jobs < 1:
        raise SystemExit("--jobs must be positive")
    if args.jobs > 6:
        raise SystemExit("--jobs must not exceed the pinned build limit of 6")
    source = args.source.resolve()
    build_dir = args.build_dir.resolve()
    model_dir = args.model_dir.resolve()
    torch_dir = args.torch_dir.resolve()

    upstream, upstream_blockers = inspect_upstream(source)
    models, model_blockers = inspect_models(model_dir, args.esam_variant)
    system, system_blockers, torch_abi = inspect_system(torch_dir, args.use_gpu)
    blockers = upstream_blockers + model_blockers + system_blockers
    if torch_abi == 0 and not args.allow_torch_abi_zero:
        blockers.append(
            "installed LibTorch uses _GLIBCXX_USE_CXX11_ABI=0; upstream README requires the C++11 ABI build (=1)"
        )
    uninitialized = [row["path"] for row in upstream.get("submodules", []) if row["status"] == "uninitialized"]
    if uninitialized and not args.init_submodules:
        blockers.append(
            "uninitialized pinned submodules (pass --init-submodules only after approving their network/disk cost): "
            + ", ".join(uninitialized)
        )

    configure_command, build_command = cmake_commands(
        source,
        build_dir,
        model_dir,
        torch_dir,
        args.esam_variant,
        args.use_gpu,
        args.jobs,
        args.cuda_architectures,
    )
    try:
        torch_architectures = torch_cuda_arch_list(args.cuda_architectures)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    required = required_models(args.esam_variant)
    missing_downloads = [
        {
            "url": spec.url,
            "destination": str(model_dir / spec.filename),
            "expected_bytes": spec.expected_bytes,
            "sha256": spec.sha256,
        }
        for spec in required
        if not (model_dir / spec.filename).is_file()
    ]
    payload = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "dry-run" if args.dry_run else "build" if args.build else "configure" if args.configure else "check",
        "ready": not blockers,
        "blockers": blockers,
        "upstream": upstream,
        "paths": {
            "source": str(source),
            "build": str(build_dir),
            "models": str(model_dir),
            "manifest": str(args.manifest.resolve()),
            "build_log": str(args.manifest.resolve().parent / "findanything-build.log"),
        },
        "target": TARGET,
        "configuration": {
            "use_nn": True,
            "use_colidmap": True,
            "use_gpu": args.use_gpu,
            "cuda_architectures": args.cuda_architectures,
            "torch_cuda_arch_list": torch_architectures,
            "cuda_visible_devices": "",
            "build_ros2": False,
            "realsense": False,
            "model_profile": "findanything",
            "esam_variant": args.esam_variant,
            "auto_download_models": False,
            "torch_abi_exception": bool(torch_abi == 0 and args.allow_torch_abi_zero),
        },
        "system_dependencies": system,
        "models": models,
        "expected_downloads": {
            "model_files": missing_downloads,
            "model_bytes": sum(item["expected_bytes"] for item in missing_downloads),
            "submodules": uninitialized,
            "submodule_bytes": None,
            "submodule_size_note": "Git object negotiation has no stable Content-Length; each path and pinned commit is listed above.",
            "official_default_all_model_bytes": sum(spec.expected_bytes for spec in MODEL_SPECS),
        },
        "commands": {"configure": configure_command, "build": build_command},
        "gt_pose_scope": {
            "existing_hook": "SubmappingInterface::addGtPoses/setUseGtPoses/predict",
            "synchronous_findanything_app_wires_hook": False,
            "included_in_this_build_patch": False,
        },
    }

    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.dry_run:
        return 0
    payload["preflight_completed_utc"] = datetime.now(timezone.utc).isoformat()
    if blockers:
        payload["failure_stage"] = "preflight"
        payload["returncode"] = 2
    atomic_json(args.manifest.resolve(), payload)
    if blockers:
        return 2

    log_path = Path(payload["paths"]["build_log"])
    stage = "preflight"
    try:
        if args.init_submodules and uninitialized:
            stage = "submodule_init"
            run_logged(
                [
                    "git",
                    "-c",
                    "url.https://github.com/.insteadOf=git@github.com:",
                    "submodule",
                    "update",
                    "--init",
                    "--recursive",
                ],
                cwd=source,
                log_path=log_path,
            )
        if args.configure or args.build:
            build_dir.mkdir(parents=True, exist_ok=True)
            stage = "configure"
            run_logged(
                configure_command,
                cwd=source,
                log_path=log_path,
                env_overrides={
                    "CUDA_VISIBLE_DEVICES": "",
                    "TORCH_CUDA_ARCH_LIST": torch_architectures,
                },
            )
            payload["configured"] = True
            if args.build:
                stage = "build"
                run_logged(build_command, cwd=source, log_path=log_path)
                payload["built"] = True
                stage = "artifact_verification"
                artifact, artifact_blockers = inspect_build_artifact(
                    build_dir, model_dir, args.esam_variant
                )
                payload["artifact"] = artifact
                if artifact_blockers:
                    raise RuntimeError("; ".join(artifact_blockers))
        payload["completed_utc"] = datetime.now(timezone.utc).isoformat()
        payload["failure_stage"] = None
        payload["returncode"] = 0
        atomic_json(args.manifest.resolve(), payload)
        return 0
    except subprocess.CalledProcessError as error:
        payload["failed_utc"] = datetime.now(timezone.utc).isoformat()
        payload["failure_stage"] = stage
        payload["returncode"] = error.returncode
        payload["failed_command"] = list(error.cmd)
        atomic_json(args.manifest.resolve(), payload)
        return error.returncode or 1
    except (OSError, RuntimeError) as error:
        payload["failed_utc"] = datetime.now(timezone.utc).isoformat()
        payload["failure_stage"] = stage
        payload["returncode"] = 3
        payload["failure_message"] = str(error)
        atomic_json(args.manifest.resolve(), payload)
        return 3


if __name__ == "__main__":
    sys.exit(main())
