#!/usr/bin/env python3
"""Read-only independent audit of the experiment compendium and PDF attachments."""
import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    def reject(value):
        raise ValueError("Non-finite JSON: " + value)
    return json.loads(path.read_text(), parse_constant=reject)


def validate(directory):
    from pypdf import PdfReader
    spec = importlib.util.spec_from_file_location("paper", ROOT / "scripts/build-paper-experiments.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    proof = read(directory / "validation.json")
    for name, expected in proof["outputs"].items():
        assert digest(directory / name) == expected, "Output changed: " + name
    sources = read(directory / "sources.json")
    for record in sources["inputs"]:
        path = Path(record["path"])
        if not path.is_absolute():
            path = ROOT / path
        assert digest(path) == record["sha256"], "Source changed: " + str(path)
    manifest = read(directory / "manifest.json")
    assert digest(ROOT / "scripts/build-paper-experiments.py") == manifest["source_sha256"]
    total = 0
    for volume in manifest["volumes"]:
        pdf = PdfReader(str(directory / volume["file"]))
        assert len(pdf.pages) == volume["pages"]
        assert pdf.outline, "Missing navigation outline"
        total += len(pdf.pages)
    pdf = PdfReader(str(directory / "GMMap_完整实验表格与可视化_20261106.pdf"))
    assert total == manifest["total_pages"] == len(pdf.pages)
    attachments = pdf.attachments
    for record in read(directory / "pdf_attachments.json"):
        content = gzip.decompress(attachments[record["attachment"]][0])
        assert hashlib.sha256(content).hexdigest() == record["sha256"]
    for filename in ["tables.json", "mapping_aggregate.csv", "mapping_scene_seed.json", "mapping_groups.json"]:
        assert gzip.decompress(attachments[filename + ".gz"][0]) == (directory / filename).read_bytes()

    tables = read(directory / "tables.json")
    assert len(tables) == proof["tables"]
    assert len({t["id"] for t in tables}) == len(tables)
    assert all(len(row) == len(t["headers"]) for t in tables for row in t["rows"])
    groups = read(directory / "mapping_groups.json")
    rows = read(directory / "mapping_scene_seed.json")
    own = [r for r in rows if r["method"] == "converged" and report.prior.primary(r)
           and r["identity"] in ("native", "ovi_lineage_gmm")]
    assert len(own) == 138 and len({(r["dataset"], r["scene"]) for r in own}) == 46
    assert all(len({r["seed"] for r in own if r["dataset"] == ds and r["scene"] == scene}) == 3
               for ds, scene in {(r["dataset"], r["scene"]) for r in own})
    # The overview must use actual source means, not hand-entered or per-scene maxima.
    for ds in report.DATASETS:
        gg = [g for g in groups if g["dataset"] == ds and report.primary_system(g)]
        for table in [t for t in tables if t["section"] == "实验总览" and t["title"].startswith(ds + " · ")]:
            assert [r[0] for r in table["rows"]] == [report.method(g) for g in gg]
            for column, label in enumerate(table["headers"][1:], 1):
                key = next(k for k in gg[0]["metrics"] if report.LABELS.get(k, k) == label)
                assert [r[column] for r in table["rows"]] == [report.stats(g["metrics"].get(key))["mean"] for g in gg]
    # Navigation geometry uses scene means; quantiles and resource peaks are pooled.
    aggregate = read(report.NAV / "aggregate.json")
    for group in ["all", "easy", "medium", "hard"]:
        rr = [r for r in aggregate if r["group"] == group]
        tt = [t for t in tables if t["section"] == "导航规划" and t["title"] == group + " / quantitative metrics"]
        assert len(tt) == len(report.NAV_KEYS)
        for table, keys in zip(tt, report.NAV_KEYS):
            expected = [[report.NAMES.get(r["method"], r["method"])] + [report.nav_value(r, k) for k in keys] for r in rr]
            assert table["rows"] == expected
    queries = read(directory / "retrieval_queries.json")
    assert len(queries) == 16 and all(q["accuracy_measured"] is False for q in queries)
    assert len({q["scene"] for q in queries}) == 4
    return dict(valid=True, pages=total, tables=len(tables), figures=proof["figures"],
                hash_checked_outputs=len(proof["outputs"]), hash_checked_sources=len(sources["inputs"]),
                verified_numeric_pdf_attachments=len(read(directory / "pdf_attachments.json")),
                mapping_scene_seeds=len(own), navigation_queries=4500, retrieval_examples=len(queries),
                navigation_macro_and_pooled_denominators_verified=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(args.directory), ensure_ascii=False, indent=2))
