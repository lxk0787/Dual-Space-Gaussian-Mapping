#!/usr/bin/env python3
"""Export aggregate JSON as machine-readable CSV and a compact paper table."""

import argparse
import csv
import json
from pathlib import Path


DEFAULT_METRICS = (
    "instance_miou,instance_ap25,instance_ap50,instance_ap75,"
    "semantic_miou,semantic_macc,semantic_instance_ap25,"
    "semantic_instance_ap50,semantic_instance_ap_all"
)


def methods_from(payload):
    return (
        payload["by_method"]
        if "by_method" in payload
        else {payload.get("method", "method"): payload}
    )


def format_cell(metric):
    low, high = metric["scene_bootstrap_95_ci"]
    return "{:.4f} ± {:.4f} [{:.4f}, {:.4f}]".format(
        metric["macro_mean"], metric["std_across_scenes"], low, high
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="metrics_aggregate.json")
    parser.add_argument("output_prefix", help="path prefix for .summary.csv/.scene.csv/.md")
    parser.add_argument("--metrics", default=DEFAULT_METRICS)
    args = parser.parse_args()

    with Path(args.input).open() as source:
        payload = json.load(source)
    methods = methods_from(payload)
    metrics = [metric for metric in args.metrics.split(",") if metric]
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    with prefix.with_suffix(".summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("method", "metric", "mean", "std_across_scenes", "ci95_low", "ci95_high", "num_scenes"),
        )
        writer.writeheader()
        for method, aggregate in methods.items():
            for metric in metrics:
                values = aggregate.get("aggregate", {}).get(metric)
                if values is None:
                    continue
                writer.writerow(
                    {
                        "method": method,
                        "metric": metric,
                        "mean": values["macro_mean"],
                        "std_across_scenes": values["std_across_scenes"],
                        "ci95_low": values["scene_bootstrap_95_ci"][0],
                        "ci95_high": values["scene_bootstrap_95_ci"][1],
                        "num_scenes": values["num_scenes"],
                    }
                )

    with prefix.with_suffix(".scene.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("method", "scene", "metric", "seed_mean", "std_across_seeds", "successful_seeds"),
        )
        writer.writeheader()
        for method, aggregate in methods.items():
            for scene, scene_values in sorted(aggregate.get("per_scene", {}).items()):
                for metric in metrics:
                    values = scene_values.get("metrics", {}).get(metric)
                    if values is None:
                        continue
                    writer.writerow(
                        {
                            "method": method,
                            "scene": scene,
                            "metric": metric,
                            "seed_mean": values["mean"],
                            "std_across_seeds": values["std_across_seeds"],
                            "successful_seeds": values["successful_seeds"],
                        }
                    )

    lines = [
        "| Method | " + " | ".join(metrics) + " |",
        "|---|" + "---:|" * len(metrics),
    ]
    for method, aggregate in methods.items():
        cells = []
        for metric in metrics:
            values = aggregate.get("aggregate", {}).get(metric)
            cells.append(format_cell(values) if values is not None else "NA")
        lines.append("| {} | {} |".format(method, " | ".join(cells)))
    lines.extend(
        [
            "",
            "Values are scene macro mean ± standard deviation across scenes [scene-bootstrap 95% CI].",
        ]
    )
    prefix.with_suffix(".md").write_text("\n".join(lines) + "\n")

    failures = {
        method: aggregate.get("failures", []) for method, aggregate in methods.items()
    }
    prefix.with_suffix(".failures.json").write_text(
        json.dumps(failures, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
