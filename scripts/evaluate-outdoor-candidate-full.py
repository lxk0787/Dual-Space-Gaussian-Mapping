#!/usr/bin/env python3
"""Score a candidate with explicit native IDs and unmodified v4 metric functions."""
import argparse
from pathlib import Path

from gmmapro.evaluation.outdoor_candidate import evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--queries', type=Path, required=True)
    p.add_argument('--surface', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--native-instances', action='store_true')
    p.add_argument('--neighbor-cache',type=Path,help='Optional hash-checked geometry-only shared scoring cache')
    a = p.parse_args()
    evaluate(a.job, a.queries, a.surface, a.output, native_instances=a.native_instances,neighbor_cache=a.neighbor_cache)


if __name__ == '__main__':
    main()
