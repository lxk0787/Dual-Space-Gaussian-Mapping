import numpy as np
import pytest

from gmmapro.real_capture.clear_targets import (track_mask, bounds, external_roi, tint_mask,
    view_quality, matched_cropformer_region, validate_navigation_cohort)


def test_track_links_preserve_cached_mask_order_and_do_not_assume_category():
    m = np.zeros((3, 10, 20), bool); m[0, 1, 1] = True; m[2, 3, 4] = True
    selected, entities = track_mask(m, [dict(entity_id=3, track_id=42), dict(entity_id=1, track_id=9)], 42)
    np.testing.assert_array_equal(selected, m[2]); assert entities == [3]
    assert track_mask(m, [dict(entity_id=1, track_id=9)], 43) == (None, [])
    with pytest.raises(ValueError): track_mask(m, [dict(entity_id=4, track_id=42)], 42)
    with pytest.raises(ValueError): track_mask(m, [dict(entity_id=1, track_id=42)]*2, 42)


@pytest.mark.parametrize('box', [[0, 0, 20, 40], [620, 370, 640, 400], [300, 100, 320, 110], [1, 0, 100, 300]])
def test_external_crop_contains_target_and_limits_zoom_even_at_border(box):
    x0, y0, x1, y1 = external_roi(box, (400, 640), panel_width_ratio=.4)
    assert 0 <= x0 <= box[0] < box[2] <= x1 <= 640
    assert 0 <= y0 <= box[1] < box[3] <= y1 <= 400
    assert .4*640/(x1-x0) <= 2


def test_bad_or_empty_rois_never_fabricate_mask():
    with pytest.raises(ValueError): bounds(np.zeros((5, 5), bool))
    with pytest.raises(ValueError): external_roi([5, 5, 2, 3], (10, 10))
    with pytest.raises(ValueError): external_roi([-1, 0, 2, 3], (10, 10))


def test_tall_target_retains_portrait_shape_instead_of_too_much_landscape_background():
    x0, y0, x1, y1 = external_roi([433, 4, 526, 214], (400, 640), panel_width_ratio=.4)
    assert y1-y0 > x1-x0 and x1-x0 == 128
    # A 2-inch-wide detail against an 8-inch-wide source still enlarges the
    # target, unlike a forced 4:3 crop of a 210px tall doorway.
    assert .25*640/(x1-x0) > 1


def test_original_rgb_unchanged_and_tint_never_spills_into_background():
    im = np.full((10, 12, 3), 90, np.uint8); m = np.zeros((10, 12), bool); m[2:4, 4:8] = True
    original = im.copy(); mask = m.copy(); out = tint_mask(im, m, [30, 180, 70])
    np.testing.assert_array_equal(im, original); np.testing.assert_array_equal(m, mask)
    np.testing.assert_array_equal(out[~m], im[~m]); assert np.any(out[m] != im[m])
    with pytest.raises(ValueError): tint_mask(im, m, [256, 0, 0])


def test_witness_selection_is_deterministic_and_penalizes_clipping():
    im = np.full((30, 30, 3), 100, np.uint8)
    inside = np.zeros((30, 30), bool); inside[8:18, 8:18] = True
    border = np.zeros_like(inside); border[:10, :10] = True
    a = view_quality(im, inside, .8); b = view_quality(im, border, .8)
    assert a == view_quality(im, inside, .8) and a['display_score'] > b['display_score']


def test_indoor_mask_is_only_spatial_match_not_a_fabricated_final_id():
    labels = np.zeros((20, 20), np.uint8); labels[4:12, 5:15] = 7
    mask, region, iou = matched_cropformer_region(labels, [5, 4, 15, 12])
    assert region == 7 and iou == 1.
    np.testing.assert_array_equal(mask, labels == 7)
    assert matched_cropformer_region(labels, [0, 0, 2, 2]) == (None, None, None)


def test_full_frozen_cohort_keeps_weak_queries_failures_and_all_seeds():
    rows = [dict(query_id=q, arrival_policy=p, seed=s, status='failed') for q in ['good', 'weak']
            for p in ['object_approach', 'observed_viewpoint'] for s in range(3)]
    validate_navigation_cohort(rows, ['good', 'weak'])
    with pytest.raises(ValueError): validate_navigation_cohort(rows[:-1], ['good', 'weak'])
    with pytest.raises(ValueError): validate_navigation_cohort(rows[:-1]+[rows[0]], ['good', 'weak'])
