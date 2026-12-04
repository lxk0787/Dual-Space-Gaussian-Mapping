#!/usr/bin/env python3
"""Download explicitly selected public official files, retaining actual failures.

No cookies, credentials, mirrors, dependency installation or GPU work. Expected
sizes are official Drive metadata, not a cryptographic authenticity signature.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from gmmapro.outdoor.findanything_gt_input import record


FILES = {
    "11-33-40": (("cfg.yaml", "1kVuORLuJI0aqz6u5ZrbyE960IBLTw3P9", 514),
                 ("model_best_bp2.pth", "1Ei-EBaF3EQA977zdjbXdmoXE7WuyJ1ib", 787711942)),
    "23-51-11": (("cfg.yaml", "1tidGICH1_kTUUqi42aboKscuMY4IK_Xr", 499),
                 ("model_best_bp2.pth", "1Yh_2o9QCUrVqZrnAXZ7RUr0zTp3JrMKe", 3298527334)),
}


def fetch(model, checkpoint_root, output, timeout_s=1800, selected_file=None):
    checkpoint_root, output = Path(checkpoint_root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite audit {output}")
    target = checkpoint_root / model
    files = tuple(row for row in FILES[model] if selected_file is None or row[0] == selected_file)
    if not files:
        raise ValueError("file is not in the selected official release")
    for name, _, _ in files:
        if (target/name).exists() or (target/(name+".partial")).exists():
            raise FileExistsError(f"refusing to overwrite checkpoint/partial {target/name}")
    output.mkdir(parents=True)
    target.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": "official-foundation-stereo-download-v1", "model": model,
        "source": "https://github.com/NVlabs/FoundationStereo#model-weights",
        "status": "running", "commands": [], "files": [], "failures": [],
        "selected_files": [row[0] for row in files], "checkpoint_ready": False,
        "script": record(__file__), "started_unix_s": time.time()}

    def save():
        (output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")

    save()
    try:
        for name, file_id, expected_size in files:
            partial = target / (name+".partial")
            command = [sys.executable, "-m", "gdown", "--no-cookies", file_id, "-O", str(partial)]
            log_path = output / (name+".download.log")
            entry = {"argv": command, "file_id": file_id, "expected_bytes": expected_size,
                     "started_unix_s": time.time(), "returncode": None}
            manifest["commands"].append(entry)
            save()
            try:
                with log_path.open("w") as log:
                    completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                               timeout=timeout_s, check=False)
                entry["returncode"] = completed.returncode
            except subprocess.TimeoutExpired:
                entry["timeout"] = True
                raise
            finally:
                entry["elapsed_s"] = time.time() - entry["started_unix_s"]
                if log_path.is_file():
                    entry["log"] = record(log_path)
                save()
            if completed.returncode != 0:
                raise RuntimeError(f"official download failed for {name}; see {log_path}")
            if not partial.is_file() or partial.stat().st_size != expected_size:
                raise ValueError(f"official file size mismatch for {name}; partial retained")
            partial.rename(target/name)
            manifest["files"].append(record(target/name))
            save()
        manifest["status"] = "complete"
    except Exception as error:
        manifest["status"] = "failed"
        manifest["failures"].append({"type": type(error).__name__, "message": str(error)})
    finally:
        manifest["checkpoint_ready"] = all((target/name).is_file() and
            (target/name).stat().st_size == size for name, _, size in FILES[model])
        manifest["ended_unix_s"] = time.time()
        save()
    print(json.dumps({"status": manifest["status"], "audit": str(output), "files": manifest["files"]}))
    return 0 if manifest["status"] == "complete" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(FILES), required=True)
    parser.add_argument("--checkpoint-root", type=Path, default=Path("/checkpoints/FoundationStereo"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--file", choices=("cfg.yaml", "model_best_bp2.pth"),
                        help="Attempt one official artifact independently; success does not imply a complete checkpoint")
    args = parser.parse_args()
    raise SystemExit(fetch(args.model, args.checkpoint_root, args.output, selected_file=args.file))
