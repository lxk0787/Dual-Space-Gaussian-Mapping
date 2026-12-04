#!/usr/bin/env python3
"""Audit a byte-exact replay whose official JSON contains run-relative keys."""
import argparse
import json
from pathlib import Path


def normalize_per_image_paths(payload, root):
    output = dict(payload)
    prefix = str(root.resolve()) + '/'
    rows = payload.get('perImageScores', {})
    if any(not key.startswith(prefix) for key in rows):
        raise ValueError('unexpected perImageScores namespace')
    output['perImageScores'] = {key[len(prefix):]: value for key, value in rows.items()}
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--literal-audit', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    audit = json.loads(a.literal_audit.read_text())
    before, after = Path(audit['reference']), Path(audit['candidate'])
    failed = [row for row in audit['checks'] if not row['equal']]
    expected = {f'official_predictions/gmmap/semantic/{kind}/eval/resultPixelLevelSemanticLabeling.json'
        for kind in ('static', 'dynamic')}
    assert {row.get('path') for row in failed} == expected
    checks=[]
    for path in sorted(expected):
        x = normalize_per_image_paths(json.loads((before/path).read_text()), before)
        y = normalize_per_image_paths(json.loads((after/path).read_text()), after)
        # JSON preserves the official evaluator's NaN spellings exactly here;
        # no metric fields or ignored-class entries are dropped.
        same = json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True)
        assert same, 'metric change, not just output-root namespacing'
        checks.append(dict(path=path, all_values_exact_after_run_prefix_normalization=same))
    timing={name:json.loads((root/'scene_metrics.json').read_text())['gmmap']['timing_s']
        for name,root in [('reference',before),('candidate',after)]}
    result=dict(schema='kitti360-performance-exact-v1', passed=True,
        scope='KITTI3600000 87 selected frames, unchanged config and five official windows; seed0 development repeat',
        literal_audit=str(a.literal_audit),literal_passed=audit['passed'],
        literal_exact_checks=len(audit['checks'])-len(failed),
        expected_namespace_only_differences=checks,timing_s=timing,
        mean_change_percent=100*(timing['candidate']['mean']/timing['reference']['mean']-1),
        note='Preserves the original failed byte-level audit; does not claim these JSON files have identical bytes.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
