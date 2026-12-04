#!/usr/bin/env python3
"""Publish and verify an instance-only query package on a complete surface."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from gmmapro.outdoor.compact_instance_field import export_instance_query, InstanceQuerySnapshot
from gmmapro.outdoor.field_snapshot import QuerySnapshot
from gmmapro.outdoor.field_replay import atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--surface', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    runtime = json.loads((ROOT/'configs/benchmark/outdoor_field_v1.json').read_text())
    sys.path.insert(0, str(Path(runtime['native_build'])/'python'))
    tick = time.perf_counter()
    receipt = export_instance_query(a.source, a.output)
    try:
        full, small = QuerySnapshot.load(a.source), InstanceQuerySnapshot.load(a.output)
        with np.load(a.surface, allow_pickle=False) as z:
            points = z['xyz']
        for start in range(0, len(points), full.config.query_chunk_points):
            batch = points[start:start+full.config.query_chunk_points]
            first, second = full.decode(batch), small.decode(batch)
            if not all(np.array_equal(x, y) for x, y in zip(first, second)):
                raise AssertionError('instance IDs/confidences/override counts changed at chunk '+str(start))
        receipt.update(status='validated_instance_only', points=len(points),
                       surface_sha256=digest(a.surface), instance_decode_bitwise_equal=True,
                       elapsed_s=time.perf_counter()-tick,
                       source_code={str(p):digest(p) for p in (Path(__file__).resolve(),
                           ROOT/'src/gmmapro/outdoor/compact_instance_field.py')})
    except Exception as error:
        receipt.update(status='failed', error=repr(error))
        raise
    finally:
        atomic_json(a.output.with_suffix('.json'), receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
