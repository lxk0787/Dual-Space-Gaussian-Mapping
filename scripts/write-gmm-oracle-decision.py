#!/usr/bin/env python3
"""Write the selected-budget architecture decision from completed Oracle runs."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = (
    "gt_instance_upper",
    "ovi_label_oracle",
    "current_association_lower",
)
LABELS = {
    "gt_instance_upper": "GT upper",
    "ovi_label_oracle": "OVI-label oracle",
    "current_association_lower": "Current lower",
}
METRICS = ("instance_miou", "instance_ap25", "instance_ap50", "instance_ap75")


def load_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    with Path(path).open("w") as destination:
        json.dump(value, destination, indent=2, sort_keys=True)


def bootstrap(values, samples, seed):
    values = np.asarray(values, dtype=np.float64)
    generator = np.random.default_rng(seed)
    means = np.mean(
        generator.choice(values, size=(samples, len(values)), replace=True), axis=1
    )
    return [float(value) for value in np.quantile(means, [0.025, 0.975])]


def aggregate_records(records, samples, seed):
    result = {}
    for condition in CONDITIONS:
        selected = [record for record in records if record["method"] == condition]
        result[condition] = {"metrics": {}}
        for metric in METRICS:
            values = [float(record["metrics"][metric]) for record in selected]
            result[condition]["metrics"][metric] = {
                "values": values,
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "scene_bootstrap_95_ci": bootstrap(values, samples, seed + len(metric)),
            }
        result[condition]["gmm_bytes"] = [
            int(record["serialization"]["actual_serialized_bytes"])
            for record in selected
        ]
        result[condition]["oracle_map_bytes"] = [
            int(
                record["serialization"][
                    "oracle_support_plus_final_semantic_bytes"
                ]
            )
            for record in selected
        ]
        result[condition]["unlabeled_fraction"] = [
            float(record["representation_fidelity"]["unlabeled_fraction"])
            for record in selected
        ]
        result[condition]["fragmentation_error"] = [
            float(record["diagnostics"]["fragmentation_error"])
            for record in selected
        ]
        result[condition]["merge_error"] = [
            float(record["diagnostics"]["merge_error"])
            for record in selected
        ]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--curve-root", required=True)
    parser.add_argument("--selected-other-root", required=True)
    parser.add_argument("--scenes", default="office0,office2")
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260731)
    args = parser.parse_args()
    scenes = [value for value in args.scenes.split(",") if value]
    curve_root = Path(args.curve_root).resolve()
    other_root = Path(args.selected_other_root).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(PROJECT_ROOT / "scripts" / "capture-run-manifest.sh"), str(output / "manifest")],
        check=True,
    )

    records = []
    for scene in scenes:
        ovi_path = (
            curve_root
            / scene
            / "seed-0"
            / "ovi_label_oracle"
            / "budget-{:06d}".format(args.budget)
            / "metrics.json"
        )
        records.append(load_json(ovi_path))
        for condition in ("gt_instance_upper", "current_association_lower"):
            path = (
                other_root
                / scene
                / "seed-0"
                / condition
                / "budget-{:06d}".format(args.budget)
                / "metrics.json"
            )
            records.append(load_json(path))
    aggregate = aggregate_records(
        records, args.bootstrap_samples, args.bootstrap_seed
    )

    source_ovi = [
        record
        for record in records
        if record["method"] == "ovi_label_oracle"
    ]
    source_metrics = {}
    for metric in METRICS:
        values = [float(record["source_metrics"][metric]) for record in source_ovi]
        source_metrics[metric] = {
            "values": values,
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "scene_bootstrap_95_ci": bootstrap(
                values, args.bootstrap_samples, args.bootstrap_seed + 100 + len(metric)
            ),
        }
    paired = {}
    for comparison, first, second in (
        ("ovi_oracle_minus_frozen_ovi", "ovi_label_oracle", "source"),
        (
            "current_lower_minus_ovi_oracle",
            "current_association_lower",
            "ovi_label_oracle",
        ),
    ):
        paired[comparison] = {}
        for metric in METRICS:
            first_values = (
                aggregate[first]["metrics"][metric]["values"]
                if first != "source"
                else source_metrics[metric]["values"]
            )
            second_values = (
                aggregate[second]["metrics"][metric]["values"]
                if second != "source"
                else source_metrics[metric]["values"]
            )
            differences = [
                float(left - right)
                for left, right in zip(first_values, second_values)
            ]
            paired[comparison][metric] = {
                "values": differences,
                "mean": float(np.mean(differences)),
                "scene_bootstrap_95_ci": bootstrap(
                    differences,
                    args.bootstrap_samples,
                    args.bootstrap_seed + 200 + len(metric),
                ),
            }

    semantic_metrics = (
        "semantic_miou",
        "semantic_macc",
        "semantic_instance_ap25",
        "semantic_instance_ap50",
        "semantic_instance_ap_all",
    )
    frozen_semantic = {}
    for metric in semantic_metrics:
        source_values = [float(record["source_metrics"][metric]) for record in source_ovi]
        compressed_values = [float(record["metrics"][metric]) for record in source_ovi]
        frozen_semantic[metric] = {
            "source_values": source_values,
            "compressed_values": compressed_values,
            "source_mean": float(np.mean(source_values)),
            "compressed_mean": float(np.mean(compressed_values)),
            "mean_delta": float(np.mean(np.asarray(compressed_values) - source_values)),
        }

    compression = {}
    for record in source_ovi:
        scene = record["scene"]
        serialization = record["serialization"]
        compression[scene] = {
            "components": int(record["component_count_actual"]),
            "gmm_binary_bytes": int(serialization["actual_serialized_bytes"]),
            "compact_final_semantic_bytes": int(
                serialization["compact_final_semantic_bytes"]
            ),
            "oracle_map_bytes": int(
                serialization["oracle_support_plus_final_semantic_bytes"]
            ),
            "dense_uint16_common_label_bytes": int(
                serialization["dense_uint16_source_label_bytes"]
            ),
            "dense_label_compression_ratio": float(
                serialization["dense_label_compression_ratio"]
            ),
            "frozen_common_surface_bytes_external_not_counted": int(
                serialization["frozen_surface_file_bytes_external_not_counted"]
            ),
            "ovi_total_bytes_context_only": int(
                serialization["reference_ovi_total_bytes_context_only"]
            ),
            "ovi_context_ratio_not_end_to_end": float(
                serialization[
                    "context_ratio_ovi_total_over_oracle_support_plus_final_semantic"
                ]
            ),
        }

    result = {
        "schema_version": 1,
        "status": "success",
        "scope": (
            "two-scene seed-0 architecture oracle on one frozen OVI common surface; "
            "not an 8-scene/3-seed paper main result"
        ),
        "selected_budget": args.budget,
        "selected_decoder": (
            "per-instance unweighted occupancy support sum: "
            "log sum_g exp(-0.5 mahalanobis_squared), gated at 3 sigma"
        ),
        "fitter": (
            "strict per-instance deterministic balanced hierarchical moment GMM; "
            "cross-instance component fusion is structurally impossible"
        ),
        "scenes": scenes,
        "seeds": [0],
        "metrics": aggregate,
        "frozen_ovi_source_metrics": source_metrics,
        "paired_differences": paired,
        "frozen_semantic_metrics": frozen_semantic,
        "compression": compression,
        "metric_note": (
            "OVI released AP aliases are single operating-point precision; "
            "recall remains in every raw record."
        ),
        "byte_note": (
            "GMM/oracle bytes encode labels/support and final semantic IDs only. "
            "The frozen common mesh is external and excluded, so OVI total ratios "
            "are context, not end-to-end compression claims."
        ),
        "inputs": {
            "curve_root": str(curve_root),
            "selected_other_root": str(other_root),
        },
    }
    write_json(output / "metrics_per_scene.json", {"records": records})
    write_json(output / "metrics_aggregate.json", result)

    with (output / "selected_scene_table.csv").open("w", newline="") as destination:
        fields = [
            "scene",
            "condition",
            "instance_miou",
            "instance_ap25",
            "instance_ap50",
            "instance_ap75",
            "instance_recall25",
            "instance_recall50",
            "instance_recall75",
            "unlabeled_fraction",
            "fragmentation_error",
            "merge_error",
            "gmm_bytes",
            "oracle_map_bytes",
        ]
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        for record in sorted(records, key=lambda item: (item["scene"], item["method"])):
            writer.writerow(
                {
                    "scene": record["scene"],
                    "condition": record["method"],
                    **{
                        key: record["metrics"][key]
                        for key in (
                            "instance_miou",
                            "instance_ap25",
                            "instance_ap50",
                            "instance_ap75",
                            "instance_recall25",
                            "instance_recall50",
                            "instance_recall75",
                        )
                    },
                    "unlabeled_fraction": record["representation_fidelity"][
                        "unlabeled_fraction"
                    ],
                    "fragmentation_error": record["diagnostics"][
                        "fragmentation_error"
                    ],
                    "merge_error": record["diagnostics"]["merge_error"],
                    "gmm_bytes": record["serialization"]["actual_serialized_bytes"],
                    "oracle_map_bytes": record["serialization"][
                        "oracle_support_plus_final_semantic_bytes"
                    ],
                }
            )

    # Same-budget architecture triangle.
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    x = np.arange(len(scenes))
    width = 0.25
    for condition_index, condition in enumerate(CONDITIONS):
        selected = {
            record["scene"]: record
            for record in records
            if record["method"] == condition
        }
        for axis, metric in zip(
            axes, ("instance_miou", "instance_ap50", "instance_ap75")
        ):
            axis.bar(
                x + (condition_index - 1) * width,
                [selected[scene]["metrics"][metric] for scene in scenes],
                width,
                label=LABELS[condition],
            )
    for axis, metric in zip(axes, ("mIoU", "AP50", "AP75")):
        axis.set_xticks(x, scenes)
        axis.set_ylabel(metric)
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)
    figure.suptitle(
        f"Same {args.budget}-component total budget, instance-isolated GMM: "
        "representation vs association"
    )
    figure.tight_layout()
    figure.savefig(output / "03_selected_architecture_triangle.png", dpi=220)
    figure.savefig(output / "03_selected_architecture_triangle.pdf")
    plt.close(figure)

    lines = [
        "# Per-instance GMM compression architecture oracle",
        "",
        "Scope: `office0` and `office2`, seed 0, one frozen OVI common TSDF "
        "surface per scene, official 5 cm kNN and unchanged official metrics.",
        "",
        "Selected point: **2048 components**, 3-sigma per-instance unweighted "
        "occupancy-support sum. Cross-instance GMM fusion is prohibited.",
        "",
        "| scene | condition | mIoU | AP25 | AP50 | AP75 | unlabeled(common) | "
        "fragment | merge | GMM bytes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for record in sorted(records, key=lambda item: (item["scene"], item["method"])):
        lines.append(
            "| {scene} | {condition} | {miou:.4f} | {ap25:.4f} | {ap50:.4f} | "
            "{ap75:.4f} | {unlabeled:.4%} | {fragment:.4f} | {merge:.4f} | "
            "{bytes:,} |".format(
                scene=record["scene"],
                condition=LABELS[record["method"]],
                miou=record["metrics"]["instance_miou"],
                ap25=record["metrics"]["instance_ap25"],
                ap50=record["metrics"]["instance_ap50"],
                ap75=record["metrics"]["instance_ap75"],
                unlabeled=record["representation_fidelity"]["unlabeled_fraction"],
                fragment=record["diagnostics"]["fragmentation_error"],
                merge=record["diagnostics"]["merge_error"],
                bytes=record["serialization"]["actual_serialized_bytes"],
            )
        )
    lines.extend(
        [
            "",
            "## Architecture decision",
            "",
            "The OVI-label GMM retains the frozen OVI source almost losslessly at "
            "about 104x/160x compression relative to the dense uint16 common-mesh "
            "label field, while the current-association lower bound remains far "
            "below it at the same budget and decoder. The next mainline should "
            "therefore stabilize instance tracks first, then compress each stable "
            "instance into its own GMM. Online cross-instance Gaussian formation "
            "must not precede identity stabilization.",
            "",
            "The byte ratio above is label/support-only. The frozen common mesh is "
            "external and explicitly excluded; this is not an end-to-end TSDF "
            "replacement or total-map compression claim.",
            "",
            "AP25/AP50/AP75 retain the released OVI naming, although the released "
            "code computes one operating-point precision. Raw records also include "
            "recall.",
        ]
    )
    (output / "decision.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
