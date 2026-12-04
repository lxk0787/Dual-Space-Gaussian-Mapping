import copy
import pytest
from gmmapro.real_capture.bench_report import fractions, checked_cohort


def test_empty_coverage_not_reported_as_perfect():
    assert all(v is None for v in fractions(dict(samples=0, covered2=0, covered3=0,
        occupancy_gt_half=0, coherent_samples=0)).values())
    r = fractions(dict(samples=10, covered2=2, covered3=4, occupancy_gt_half=3, coherent_samples=5))
    assert r == dict(covered2=.2, covered3=.4, occupancy_gt_half=.3, coherent_samples=.5)


def sample():
    task = dict(query_id='bench_00', start=[0, 0, 0], goal=[1, 2, 3],
                member_object_ids=[4, 7], arrival_policy='observed_viewpoint')
    row = dict(task, seed=0, status='failed', error='blocked exact endpoint')
    return [task], [row]


def test_failures_and_exact_endpoints_are_retained():
    tasks, rows = sample(); checked_cohort(tasks, rows, [0])
    changed = copy.deepcopy(rows); changed[0]['goal'][0] += .01
    with pytest.raises(ValueError, match='Changed fixed task'): checked_cohort(tasks, changed, [0])


def test_no_missing_seeds_or_duplicate_rows():
    tasks, rows = sample()
    with pytest.raises(ValueError, match='cohort'): checked_cohort(tasks, rows, [0, 1, 2])
    with pytest.raises(ValueError, match='cohort'): checked_cohort(tasks, rows+rows, [0])


def test_thin_vertical_objects_are_not_stretched_in_thumbnails():
    import numpy as np
    from gmmapro.real_capture.bench_gallery import thumbnail
    image = np.zeros((200, 40, 3), np.uint8)
    shown = thumbnail(image, width=420, height=260)
    y, x = np.where(np.any(shown != 255, axis=2))
    assert (x.max()-x.min()+1)/(y.max()-y.min()+1) == .2
