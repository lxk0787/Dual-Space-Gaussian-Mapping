#!/usr/bin/env python3
"""Keep the small/negative local-mode sampling test separate from v37."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/latest/outdoor_v38_local_residual"
V38 = Path("/runs/semantickitti-v38-residual-local-dev100/seq08/seed-0")
V37 = ROOT / "reports/latest/outdoor_v37_residual_surface/scene_wise.json"


def record(path):
    path = Path(path)
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def main():
    metrics = json.loads((V38 / "scene_metrics.json").read_text())["gmmap"]
    manifest = json.loads((V38 / "manifest.json").read_text())
    prior = json.loads(V37.read_text())
    if manifest["status"] != "complete" or manifest["failures"]:
        raise ValueError("v38 incomplete or failed")
    if manifest["selected_frames"] != list(range(100)) or (manifest["sequence"], manifest["seed"]) != (8, 0):
        raise ValueError("not the fixed development case")
    for section in ("source_code", "inputs"):
        for source in manifest[section].values():
            if record(source["path"]) != source:
                raise ValueError(f"changed provenance: {source['path']}")
    if metrics["counts"]["primary_mismatches"] or metrics["counts"]["instance_mismatches"]:
        raise ValueError("primary/identity invariants failed")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ("v34", "v37 residual", "RayFronts 80m adapter"):
        before = prior["cases"][name]["semantic"]
        rows.append({"condition": name, "fixed19_miou": before["fixed19_miou"],
                     "fmiou": before["frequency_weighted_iou"],
                     "unlabeled_fraction": before["unlabeled_fraction"]})
    s = metrics["semantic_official"]
    c = np.asarray(s["confusion"])
    rows.insert(2, {"condition": "v38 local residual", "fixed19_miou": s["fixed_class_miou"],
                   "fmiou": s["frequency_weighted_iou"],
                   "unlabeled_fraction": float(c[-1, :19].sum() / c[:, :19].sum())})
    write(OUT / "scene_wise.json", {"scope": "SemanticKITTI08 0:100 seed0; frozen final-map diagnostic", "rows": rows, "v38": metrics,
                                   "failures": [], "decision": "not promoted: negligible accuracy benefit; local modes were already small"})
    write(OUT / "aggregate.json", {"scene_count": 1, "seed_count": 1, "rows": rows,
                                   "scene_std": None, "seed_std": None, "bootstrap_ci": None,
                                   "uncertainty": "one development sequence, not sufficient for superiority or generalization claims"})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    for axis, key in zip(axes, ("fixed19_miou", "fmiou", "unlabeled_fraction")):
        axis.bar(range(4), [row[key] for row in rows])
        axis.set_xticks(range(4), [row["condition"] for row in rows], rotation=30, ha="right")
        axis.set_title(key); axis.grid(axis="y", alpha=.2)
    fig.suptitle("Frozen input; local-mode uncapping is not a substantial accuracy improvement")
    fig.tight_layout(); fig.savefig(OUT / "comparison.png", dpi=170); plt.close(fig)
    lines = ["# Outdoor v38 — local-mode sampling hypothesis test", "",
             "SemanticKITTI sequence 08, frames 0–99, seed 0. This is a frozen final-map CPU diagnostic, not online remapping or a held-out test.", "",
             "| condition | fixed-19 mIoU | f-mIoU | unlabeled |", "|---|---:|---:|---:|"]
    lines += [f"| {r['condition']} | {r['fixed19_miou']:.6f} | {r['fmiou']:.6f} | {r['unlabeled_fraction']:.6f} |" for r in rows]
    lines += ["", "![comparison](comparison.png)", "",
              f"The eligible capped local surface has {metrics['capped_local_samples']:,} samples; removing the cap gives only {metrics['uncapped_local_samples']:,}. All capped samples reproduce a same-label primary sample within {metrics['reproduction']['maximum_roundtrip_distance_m']:.8f} m (persisted float32 roundtrip), with zero geometry/label mismatches at the recorded 0.0001 m audit tolerance. That tolerance is not the evaluation gate: kNN remains 0.5 m.", "",
              f"Only {metrics['counts']['recovered']:,} of {metrics['counts']['queried']:,} raw scan misses are filled. Primary winners and packed instance IDs remain unchanged. Full per-range, semantic and fixed-threshold instance F1 results remain in scene_wise.json and the /runs source.", "",
              "The implementation includes committed-region membership and uses the same active/observation/parent-ratio eligibility. Free and evidence-free geometry cannot acquire a semantic mode. It is an offline diagnostic module, not a new enabled online preset.", "",
              "## Decision", "", "Do not promote v38 or run a full-dataset sweep. Unlike large native parents, local modes are already sufficiently sampled. The parent-only v37 gains coverage but spreads road labels into sidewalks; the mode-only fix scarcely affects that error. The next accuracy change must address evidence/identity attribution and visual boundary support rather than keep increasing sample counts. No new class-specific thresholds were selected.", "",
              "Fixed occupied/free and local-mode ellipsoid figures are unchanged and retained in [v37 visuals](../outdoor_v37_residual_surface/README.md); no visually indistinguishable new copies are manufactured as evidence of improvement.", "",
              "## Reproduce", "", "```bash", "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONPATH=src python scripts/evaluate-outdoor-local-residual-dev.py", "OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/generate-outdoor-v38-local-residual-report.py", "```", ""]
    (OUT / "README.md").write_text("\n".join(lines))
    write(OUT / "manifest.json", {"status": "complete", "failures": [],
        "inputs": {"v37": record(V37), "v38_metrics": record(V38 / "scene_metrics.json"),
                   "v38_manifest": record(V38 / "manifest.json"), "generator": record(__file__)},
        "outputs": {p.name: record(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "manifest.json"}})
    print(OUT)


if __name__ == "__main__":
    main()
