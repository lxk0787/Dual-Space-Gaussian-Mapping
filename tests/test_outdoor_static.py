import numpy as np
import pytest
from gmmapro.evaluation.outdoor_static import (
    FiveNeighborProjector, region_metrics, static_mask, score_packet, aggregate_packets,
)


def test_radius_unknown_votes_and_native_ids():
    p = FiveNeighborProjector(np.array([[x, 0, 0] for x in (.1, .2, .3, .4, 1)]),
        np.array([0, 0, 2, 2, 2]), np.array([0, 0, 90000, 90000, 90000]))
    n = p.neighbors([[0, 0, 0]])
    assert p.decode(n, .5)[0].tolist() == [0]
    assert p.decode(n, 2)[1].tolist() == [90000]
    assert p.decode(n, .01)[0].tolist() == [0]


def test_tied_neighbors_permutation_determinism():
    xyz = np.zeros((10, 3))
    labels = np.arange(10)
    a = FiveNeighborProjector(xyz, labels, labels)
    b = FiveNeighborProjector(xyz[::-1], labels[::-1], labels[::-1])
    assert np.array_equal(a.decode(a.neighbors([[0, 0, 0]]), 1)[0],
                          b.decode(b.neighbors([[0, 0, 0]]), 1)[0])


def test_empty_short_surface_and_invalid():
    for size in (0, 1, 2):
        p = FiveNeighborProjector(np.zeros((size, 3)), np.ones(size, int), np.ones(size, int))
        sem, ids = p.decode(p.neighbors([[0, 0, 0]]), .5)
        assert sem[0] == (1 if size else 0)
        assert ids[0] == (1 if size else 0)
    with pytest.raises(ValueError):
        p.decode(p.neighbors([[0, 0, 0]]), -1)


def test_ever_moving_not_stuff_id_zero():
    assert static_mask(np.array([40, 252, 10, 10]), np.array([0, 0, 7, 8]),
        [252], [0, 7]).tolist() == [True, False, False, True]


def test_size_weighting_and_missing_instance():
    gt = np.array([1] * 100 + [2] * 50)
    p = np.array([9] * 100 + [0] * 50)
    r = region_metrics(gt, p)
    assert r['miou'] == .5
    assert r['f_miou'] == pytest.approx(2/3)
    merged = region_metrics(gt, np.ones(150))
    assert merged['miou'] == pytest.approx(1/3)
    assert region_metrics(np.zeros(5), np.ones(5))['miou'] is None


def test_ranges_static_and_unknown_count_as_false_negative():
    packet = dict(gt_semantic=np.array([1, 1, 1, 1, 1, 1]),
        gt_instance=np.ones(6, dtype=np.uint32), ranges_m=np.array([0, 10, 20, 40, 80, 81]),
        observed_mask=np.ones(6, bool), static_mask=np.array([True]*5+[False]))
    r = score_packet(packet, np.array([1, 1, 1, 1, 0, 1]), np.ones(6), {1:'car'}, [1])
    assert [r[k]['points'] for k in ('0-10m','10-20m','20-40m','40-80m')] == [1,1,1,2]
    assert r['all']['semantic']['frequency_weighted_iou'] == .8
    a = aggregate_packets([r, r], 1)
    assert a['all']['semantic']['frequency_weighted_iou'] == .8
    assert a['all']['instance']['miou'] is None


def test_semantic_only_instance_not_fabricated():
    packet = dict(gt_semantic=np.ones(100), gt_instance=np.ones(100), ranges_m=np.ones(100),
        observed_mask=np.ones(100, bool), static_mask=np.ones(100, bool))
    r = score_packet(packet, np.ones(100), np.zeros(100), {1:'car'}, [1], False)
    assert r['all']['instance'] is None


def test_full_packed_gt_preserves_category_and_zero_upper_id():
    # Same high16 ID on car/person must not be one GT region. Thing high16=0
    # still has a nonzero packed raw label, matching official panoptic input.
    raw = np.repeat(np.array([10, 30, 30], np.uint32), 60)
    upper = np.repeat(np.array([1, 1, 0], np.uint32), 60)
    gt = (upper << 16) | raw
    pred = np.repeat(np.array([81, 82, 83], np.uint32), 60)
    r = region_metrics(gt, pred)
    assert r['gt_objects'] == 3
    assert r['miou'] == r['f_miou'] == 1
    assert region_metrics(upper, pred)['gt_objects'] == 1  # old unsafe encoding
