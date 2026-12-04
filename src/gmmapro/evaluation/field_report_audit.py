"""Conservative full-cohort paired intervals for the field report.

Separate from frozen scoring: fixes reporting multiplicity (24 displayed tests,
not 20) and enumerates missing scenes/seeds even when neither method has a row.
"""
import numpy as np


COMPARATORS = ('OVI', 'RayFronts', 'NACLIP-3D', 'Trident-3D', 'ConceptFusion')


def paired_full_cohort(rows, scenes, *, seeds=(0, 1, 2), resamples=50000):
    hypotheses = [(dataset, identity, method, metric)
        for dataset in ('kitti360', 'semantickitti')
        for identity in ('native', 'cc26')
        for method in COMPARATORS if identity == 'cc26' or method == 'OVI'
        for metric in ('semantic_miou', 'ap50')]
    family = len(hypotheses)
    index = {}
    for row in rows:
        if row['vocabulary'] != 'native' or row['radius_m'] != .5 or row['range'] != 'all':
            continue
        key = (row['dataset'], row['identity'], row['method'], row['scene'], row['seed'])
        if key in index:
            raise ValueError('duplicate primary metric row: ' + repr(key))
        index[key] = row['metrics']
    result = []
    rng = np.random.RandomState(0)
    for dataset, identity, method, metric in hypotheses:
        expected = sorted(s['key'] for s in scenes if s['dataset'] == dataset)
        differences, paired, missing = [], [], []
        for scene in expected:
            values = {}
            for label in ('selected', method):
                complete = []
                for seed in seeds:
                    value = index.get((dataset, identity, label, scene, seed), {}).get(metric)
                    if value is None or not np.isfinite(value):
                        missing.append(dict(scene=scene, method=label, seed=seed, metric=metric))
                    else:
                        complete.append(value)
                if len(complete) == len(seeds):
                    values[label] = float(np.mean(complete))
            if len(values) == 2:
                paired.append(scene)
                differences.append(values['selected'] - values[method])
        record = dict(dataset=dataset, identity=identity, comparator=method, metric=metric,
            expected_scenes=expected, paired_scenes=paired, missing_cells=missing,
            family_size=family, seeds=list(seeds), resamples=resamples,
            status='complete' if expected and not missing else 'incomplete_or_unavailable',
            mean_delta=None, ci95=None, simultaneous_ci=None,
            scope='exposed public sequences, not blind test; scene bootstrap after seed averaging')
        # Do not silently condition a headline on the successfully finished subset.
        if record['status'] == 'complete':
            delta = np.asarray(differences)
            draws = delta[rng.randint(0, len(delta), (resamples, len(delta)))].mean(1)
            tail = .05 / family / 2
            record.update(mean_delta=float(delta.mean()), ci95=np.quantile(draws, [.025, .975]).tolist(),
                          simultaneous_ci=np.quantile(draws, [tail, 1-tail]).tolist())
        result.append(record)
    return result
