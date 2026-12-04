#!/usr/bin/env python3
"""CPU-only ablation gate using frozen frontend observations, no GT access."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig
from gmmapro.outdoor.segmentation import CachedSemanticProvider
from gmmapro.outdoor.semantic_abstention import RecentFineSupport


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    config = json.loads((args.reference_run/'resolved_config.json').read_text())
    # Fixed development gate, no hidden test selection.
    dataset = SemanticKittiDataset(SemanticKittiDatasetConfig(
        Path('/data/datasets/semantic_kitti'), sequence=8, end=100, step=1, max_depth_m=80.))
    provider = CachedSemanticProvider(args.reference_run/'frozen_predictions')
    memory = RecentFineSupport({71: (70,), 44: (40, 48), 49: (40, 48, 72)})
    stride = int(config['segmentation']['lightweight']['keyframe_stride'])
    args.output.mkdir(parents=True)
    rows = []
    for index, frame in enumerate(dataset):
        before = provider.predict(frame)
        start = time.perf_counter()
        after = memory.apply(frame, before, fresh=index % stride == 0)
        elapsed = time.perf_counter() - start
        assert after.labels is before.labels and after.confidence is before.confidence
        labels, counts = np.unique(before.labels[after.semantic_abstain], return_counts=True)
        source = args.reference_run/'frozen_predictions'/f'{frame.frame_id:06d}.npz'
        rows.append(dict(frame_id=frame.frame_id, abstained=int(after.semantic_abstain.sum()),
                         coarse_classes=dict(zip(map(str, labels), map(int, counts))),
                         latency_s=elapsed, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
    result = dict(scope='seq08 dev100 frozen frontend, semantic abstention only; not map accuracy',
                  gt_used=False, geometry_rerun=False, labels_confidence_unchanged=True,
                  reference_run=str(args.reference_run), keyframe_stride=stride,
                  stats=memory.stats, frames=rows)
    (args.output/'audit.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'frames'}, indent=2))


if __name__ == '__main__':
    main()
