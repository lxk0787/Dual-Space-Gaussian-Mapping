#!/usr/bin/env python3
"""Read-only integrity audit for the frozen indoor v25 report."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path,
                        default=Path("reports/latest/indoor_ovi_protocol_v25/scene_wise.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.source.read_text())
    output: dict[str, object] = {"source": str(args.source), "protocols": {}}
    for protocol, methods in report.items():
        protocol_result: dict[str, object] = {}
        for method, rows in methods.items():
            checked = []
            for row in rows:
                source = Path(row["source"])
                inputs = {name: Path(value) for name, value in row.get("inputs", {}).items()}
                entry = {
                    "scene": row["scene"], "seed": row["seed"], "status": row["status"],
                    "source": str(source), "source_exists": source.is_file(),
                    "source_sha256_matches": source.is_file() and digest(source) == row["source_sha256"],
                    "inputs_exist": {name: path.is_file() for name, path in inputs.items()},
                }
                checked.append(entry)
            protocol_result[method] = {
                "expected_cells": len(rows),
                "successful_cells": sum(row["status"] == "success" for row in rows),
                "source_complete": sum(row["source_exists"] for row in checked),
                "source_sha256_complete": sum(row["source_sha256_matches"] for row in checked),
                "input_files_complete": sum(all(row["inputs_exist"].values()) for row in checked),
                "cells": checked,
            }
        output["protocols"][protocol] = protocol_result
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
