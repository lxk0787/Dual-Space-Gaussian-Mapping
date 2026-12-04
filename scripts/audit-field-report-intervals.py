#!/usr/bin/env python3
"""Write corrected intervals separately; never overwrite frozen scorer output."""
import argparse
from pathlib import Path
from gmmapro.evaluation.field_suite import read
from gmmapro.evaluation.field_report_audit import paired_full_cohort
from gmmapro.outdoor.field_replay import atomic_json, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = args.report / 'scene_wise.json'
    if args.output.resolve().parent == args.report.resolve():
        raise ValueError('use a separate audit directory to preserve original report')
    atomic_json(args.output, dict(schema='full_cohort_interval_audit_v1',
        source_report_sha256=digest(rows), plan_sha256=digest(args.plan),
        reporting_change_only=True, correction='24 displayed hypotheses; enumerate all missing cells; no partial headline',
        intervals=paired_full_cohort(read(rows), read(args.plan)['scenes'])))


if __name__ == '__main__':
    main()
