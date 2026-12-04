import copy
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "deadline_overview", Path(__file__).parents[1]/"scripts/report-outdoor-deadline-overview.py")
REPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORT)


def report(candidate):
    rows = [dict(scene=s, method="GMMap-"+candidate, metrics={"semantic_miou": .2})
            for _, s in REPORT.SCENES]
    rows.append(dict(scene="kitti360_0000", method="RayFronts", metrics={"semantic_miou": .3}))
    return dict(candidate=candidate, status="complete", failures=[], rows=rows)


def test_preserves_all_candidates_and_deduplicates_identical_baseline():
    rows = REPORT.merge_reports([report(c) for c in REPORT.CANDIDATES])
    assert len(rows) == 16
    assert sum(r["method"] == "RayFronts" for r in rows) == 1
    assert all(sum(r["method"] == "GMMap-"+c for r in rows) == 5 for c in REPORT.CANDIDATES)


def test_never_silently_discards_failed_or_missing_scene():
    base = report("U8")
    for changed in (dict(base, status="incomplete"), dict(base, failures=["error"])):
        with pytest.raises(ValueError, match="incomplete or failed"):
            REPORT.merge_reports([changed])
    missing = copy.deepcopy(base)
    missing["rows"].pop(0)
    with pytest.raises(ValueError, match="all five"):
        REPORT.merge_reports([missing])


def test_conflicting_reused_baseline_is_rejected_not_overwritten():
    changed = report("U9")
    changed["rows"][-1]["metrics"]["semantic_miou"] = .31
    with pytest.raises(ValueError, match="Conflicting reused baseline"):
        REPORT.merge_reports([report("U8"), changed])
