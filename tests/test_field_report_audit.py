import pytest
from gmmapro.evaluation.field_report_audit import paired_full_cohort


SCENES = [dict(dataset='kitti360', key='kitti360-0000'), dict(dataset='kitti360', key='kitti360-0002')]


def row(method, scene, seed, value):
    return dict(dataset='kitti360', identity='native', method=method, scene=scene, seed=seed,
                vocabulary='native', radius_m=.5, range='all', metrics=dict(semantic_miou=value, ap50=value))


def test_complete_cohort_and_actual_multiplicity():
    rows = [row(method, scene['key'], seed, value) for scene in SCENES for seed in (0, 1, 2)
            for method, value in [('selected', .5), ('OVI', .25)]]
    results = paired_full_cohort(rows, SCENES, resamples=100)
    assert len(results) == 24
    assert all(r['family_size'] == 24 for r in results)
    assert results[0]['mean_delta'] == .25
    assert results[0]['simultaneous_ci'] == [.25, .25]


def test_missing_whole_scene_not_hidden():
    rows = [row(method, SCENES[0]['key'], seed, .5) for seed in (0, 1, 2) for method in ('selected', 'OVI')]
    result = paired_full_cohort(rows, SCENES, resamples=100)[0]
    assert len(result['missing_cells']) == 6
    assert result['mean_delta'] is None
    assert result['paired_scenes'] == ['kitti360-0000']


def test_missing_seed_or_nan_is_not_zero():
    rows = [row('selected', SCENES[0]['key'], 0, float('nan'))]
    result = paired_full_cohort(rows, SCENES[:1], resamples=100)[0]
    assert result['status'] == 'incomplete_or_unavailable'
    assert len(result['missing_cells']) == 6
    assert result['ci95'] is None


def test_duplicate_cannot_weight_a_seed_twice():
    r = row('selected', SCENES[0]['key'], 0, .5)
    with pytest.raises(ValueError, match='duplicate'):
        paired_full_cohort([r, r], SCENES, resamples=100)
