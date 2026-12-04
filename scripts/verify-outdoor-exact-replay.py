#!/usr/bin/env python3
"""Fail closed on any map/prediction change in a performance-only replay."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(reference, candidate):
    rows = []
    for directory in ("maps", "raw_predictions", "official_predictions"):
        left = sorted(p.relative_to(reference) for p in (reference / directory).rglob("*")
                      if p.is_file())
        right = sorted(p.relative_to(candidate) for p in (candidate / directory).rglob("*")
                       if p.is_file())
        rows.append(dict(check=directory + " file set", equal=left == right))
        for relative in left:
            a, b = reference / relative, candidate / relative
            row = dict(path=str(relative), reference_sha256=sha(a), equal=False)
            if b.is_file():
                row["candidate_sha256"] = sha(b)
                if a.suffix == ".npz":
                    with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
                        row["array_checks"] = {
                            key: key in y.files and x[key].dtype == y[key].dtype
                            and x[key].shape == y[key].shape
                            and x[key].tobytes() == y[key].tobytes()
                            for key in x.files}
                        row["equal"] = set(x.files) == set(y.files) and all(row["array_checks"].values())
                else:
                    row["equal"] = row["reference_sha256"] == row["candidate_sha256"]
            rows.append(row)
    for name in ("selected_frames", "seed"):
        a = json.loads((reference / "manifest.json").read_text())
        b = json.loads((candidate / "manifest.json").read_text())
        rows.append(dict(check="manifest." + name, equal=a.get(name) == b.get(name)))
    a = json.loads((reference / "scene_metrics.json").read_text())
    b = json.loads((candidate / "scene_metrics.json").read_text())
    for method, values in a.items():
        for name, value in values.items():
            if name.startswith(("semantic_", "instance_")) or name == "statistics":
                rows.append(dict(check=method + "." + name, equal=value == b.get(method, {}).get(name)))
    return dict(schema="outdoor_exact_performance_replay_v1", reference=str(reference),
                candidate=str(candidate), passed=all(row["equal"] for row in rows), checks=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.reference, args.candidate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    failures = [row for row in result["checks"] if not row["equal"]]
    print(json.dumps(dict(passed=result["passed"], checks=len(result["checks"]), failures=failures)))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
