#!/usr/bin/env python3
"""Check real-run bank-on/off equality, without revising predictions."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/latest/ellipsoid_system_review/outdoor_upgrade/language_independence.json"
PAIRS = (
    ("10m legacy journal", "semantickitti-v30-object-language-bank-dev100", "semantickitti-v30-language-control-dev100"),
    ("80m schema2 journal", "semantickitti-v33-object-language-bank-dev100", "semantickitti-v33-range-evidence-lightweight-dev100"),
)


def content_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    records = []
    for name, bank_name, control_name in PAIRS:
        bank = Path("/runs") / bank_name / "seq08/seed-0"
        control = Path("/runs") / control_name / "seq08/seed-0"
        if not all((path / "scene_metrics.json").is_file() for path in (bank, control)):
            records.append({"condition": name, "status": "incomplete"})
            continue
        manifests = [json.loads((path / "manifest.json").read_text()) for path in (bank, control)]
        if manifests[0]["selected_frames"] != manifests[1]["selected_frames"]:
            raise AssertionError("frame selection mismatch")
        frames = manifests[0]["selected_frames"]
        different_labels = []
        for frame in frames:
            relative = f"official_predictions/gmmap/sequences/08/predictions/{frame:06d}.label"
            if content_digest(bank / relative) != content_digest(control / relative):
                different_labels.append(frame)
        different_geometry = content_digest(bank / "maps/gmmap/map.gmmap") != content_digest(control / "maps/gmmap/map.gmmap")
        raw_differences = []
        with np.load(bank / "raw_predictions/gmmap.npz") as left, np.load(control / "raw_predictions/gmmap.npz") as right:
            if set(left.files) != set(right.files):
                raise AssertionError("surface schema mismatch")
            for field in left.files:
                if not np.array_equal(left[field], right[field], equal_nan=True):
                    raw_differences.append(field)
        records.append({"condition": name, "bank_run": str(bank), "control_run": str(control), "frame_count": len(frames), "different_label_frames": different_labels, "different_native_geometry": different_geometry, "different_raw_surface_arrays": raw_differences, "status": "pass" if not different_labels and not different_geometry and not raw_differences else "fail", "scope": "bank cannot affect this paired run's semantic/instance predictions; not proof of retrieval accuracy"})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(records, indent=2) + "\n")
    print(json.dumps(records, indent=2))
    if any(row["status"] != "pass" for row in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
