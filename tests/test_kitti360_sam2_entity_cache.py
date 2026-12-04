import importlib.util
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).parents[1] / "scripts/generate-kitti360-sam2-entity-cache.py"
SPEC = importlib.util.spec_from_file_location("kitti_sam2_cache", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def record(mask, *, score, stability=0.99):
    rows, columns = np.nonzero(mask)
    return {
        "segmentation": mask,
        "area": int(mask.sum()),
        "predicted_iou": score,
        "stability_score": stability,
        "bbox": [
            float(columns.min()),
            float(rows.min()),
            float(columns.max() - columns.min() + 1),
            float(rows.max() - rows.min() + 1),
        ],
    }


def test_compact_sam2_entity_deterministically_overwrites_large_region():
    large = np.zeros((10, 10), bool)
    large[1:9, 1:9] = True
    compact = np.zeros((10, 10), bool)
    compact[4:7, 4:7] = True
    entities, metadata = MODULE.disjoint_entity_map(
        [record(compact, score=0.9), record(large, score=0.8)],
        (10, 10),
        minimum_area=4,
        maximum_image_fraction=0.9,
    )
    assert len(metadata) == 2
    assert len(np.unique(entities[compact])) == 1
    assert entities[5, 5] != entities[2, 2]
    assert [entry["entity_id"] for entry in metadata] == [1, 2]


def test_sam2_entity_filter_removes_full_image_and_small_residual():
    full = np.ones((10, 10), bool)
    tiny = np.zeros((10, 10), bool)
    tiny[0, :3] = True
    entities, metadata = MODULE.disjoint_entity_map(
        [record(full, score=0.99), record(tiny, score=0.99)],
        (10, 10),
        minimum_area=4,
        maximum_image_fraction=0.85,
    )
    assert not np.any(entities)
    assert metadata == []
