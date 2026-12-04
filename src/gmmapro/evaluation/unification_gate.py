"""Fail-closed, scene-wise acceptance; no dataset macro can hide a regression."""
import math


HIGHER = ('instance_miou', 'ap25', 'ap50', 'ap75', 'semantic_miou',
          'semantic_fmiou', 'semantic_macc', 'semantic_instance_ap50')
LOWER = ('unlabeled', 'fragment', 'merge')


def non_regression_gate(reference, candidate, *, expected_keys, atol=1e-12):
    """Rows use explicit (dataset, scene, seed) and a frozen protocol hash.

    Caller must adapt evaluator aliases explicitly (OVI mP != outdoor PR-AP).
    Nonfinite/missing required metrics block promotion rather than disappearing
    from averages. This development gate does not establish generalization.
    """
    if not math.isfinite(atol) or not 0 <= atol <= 1e-12:
        raise ValueError('only numerical roundoff tolerance allowed')
    def index(rows):
        result = {}
        for row in rows:
            key = (row['dataset'], row['scene'], row['seed'])
            if key in result:
                raise ValueError('duplicate scene/seed')
            result[key] = row
        return result
    ref, cand = index(reference), index(candidate)
    expected = set(map(tuple, expected_keys))
    errors, differences = [], []
    if not expected:
        errors.append('empty cohort')
    if set(ref) != expected or set(cand) != expected:
        errors.append('incomplete or unexpected scene/seed cohort')
    for key in sorted(expected & set(ref) & set(cand)):
        a, b = ref[key], cand[key]
        signature = a.get('protocol_input_sha256')
        if (not isinstance(signature, str) or len(signature) != 64
                or any(c not in '0123456789abcdef' for c in signature)
                or signature != b.get('protocol_input_sha256')):
            errors.append([key, 'protocol/input fingerprint mismatch'])
        if a.get('status') != 'complete' or b.get('status') != 'complete':
            errors.append([key, 'run incomplete'])
        delta = {}
        for metric in HIGHER + LOWER:
            x, y = a.get('metrics', {}).get(metric), b.get('metrics', {}).get(metric)
            if (not isinstance(x, (int, float)) or not isinstance(y, (int, float))
                    or not math.isfinite(x) or not math.isfinite(y)):
                errors.append([key, metric, 'missing/nonfinite metric']); continue
            delta[metric] = y - x
            if (metric in HIGHER and y < x - atol) or (metric in LOWER and y > x + atol):
                errors.append([key, metric, 'regression', y - x])
        differences.append(dict(dataset=key[0], scene=key[1], seed=key[2], delta=delta))
    return dict(accepted=not errors, errors=errors, scene_wise=differences,
                tolerance=atol, criterion='every scene/seed; no macro compensation')
