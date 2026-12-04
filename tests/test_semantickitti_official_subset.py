import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("official_subset", Path(__file__).parents[1] / "scripts/evaluate-semantickitti-frozen-subset.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(tmp_path, frames=(0, 2)):
    dataset, pred = tmp_path / "dataset", tmp_path / "pred"
    for root, kind in ((dataset, "labels"), (pred, "predictions")):
        directory = root / "sequences/08" / kind; directory.mkdir(parents=True)
        for frame in frames:
            np.arange(10, dtype=np.uint32).tofile(directory / f"{frame:06d}.label")
    return dataset, pred


def test_subset_is_exact_read_only_links_no_point_truncation(tmp_path):
    dataset, pred = fixture(tmp_path)
    output = tmp_path / "subset"
    rows = module.prepare_subset(dataset, pred, 8, [0, 2], output)
    assert [r["frame_id"] for r in rows] == [0, 2]
    links = sorted((output / "dataset/sequences/08/labels").glob("*.label"))
    assert len(links) == 2 and all(p.is_symlink() for p in links)
    assert [r["ground_truth"]["bytes"] for r in rows] == [40, 40]
    with pytest.raises(FileExistsError):
        module.prepare_subset(dataset, pred, 8, [0, 2], output)


def test_subset_rejects_missing_or_extra_predictions(tmp_path):
    dataset, pred = fixture(tmp_path)
    with pytest.raises(ValueError, match="filenames"):
        module.prepare_subset(dataset, pred, 8, [0], tmp_path / "subset")


def test_subset_rejects_shortened_point_arrays(tmp_path):
    dataset, pred = fixture(tmp_path)
    np.arange(5, dtype=np.uint32).tofile(pred / "sequences/08/predictions/000000.label")
    with pytest.raises(ValueError, match="misaligned"):
        module.prepare_subset(dataset, pred, 8, [0, 2], tmp_path / "subset")


@pytest.mark.parametrize("frames", [[2, 0], [0, 0], [0., 2.], []])
def test_subset_rejects_unfrozen_frame_order(tmp_path, frames):
    dataset, pred = fixture(tmp_path)
    with pytest.raises(ValueError, match="frames"):
        module.prepare_subset(dataset, pred, 8, frames, tmp_path / "subset")
