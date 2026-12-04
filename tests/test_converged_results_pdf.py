"""Report-only tests: missingness, protocols, hashes, and complete cohorts."""
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest


def report():
    path = Path(__file__).resolve().parents[1] / 'scripts/build-converged-results-pdf.py'
    spec = importlib.util.spec_from_file_location('converged_pdf', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_missing_full_cohort_never_falls_back_to_available_case():
    m = report()
    value = dict(full_cohort=None, available_case=dict(mean=.99))
    assert m.stat(value) is None
    assert m.mean(value) is None
    assert m.stat(dict(macro_mean=.5, missing_cells=['scene'])) is None


def test_primary_does_not_mix_distance_vocabulary_or_band():
    m = report()
    g = dict(dataset='kitti360', vocabulary='native', radius_m=.5, range='all')
    assert m.primary(g)
    for change in [dict(vocabulary='common13'), dict(radius_m=2), dict(range='0-10m')]:
        assert not m.primary(dict(g, **change))


def test_stat_preserves_legacy_ovo_mean_and_interval():
    m = report()
    assert m.stat(dict(mean=.4, std_across_scenes=.1, scene_bootstrap_95_ci=[.3,.5])) == dict(
        mean=.4, scene_std=.1, ci95=[.3,.5])


def test_manifest_rejects_changed_source(tmp_path):
    m = report()
    source = tmp_path / 'evidence.json'
    source.write_text('{}')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(outputs={'evidence.json': digest})))
    m.verify_manifest(tmp_path)
    source.write_text('{"changed":true}')
    with pytest.raises(ValueError, match='hash mismatch'):
        m.verify_manifest(tmp_path)


def test_current_evidence_complete_and_supplemented():
    m = report()
    if not m.CURRENT.exists():
        pytest.skip('Frozen report archive not installed')
    groups, rows, manifest = m.load_evidence(m.common.Evidence())
    own = [r for r in rows if r['method']=='converged' and m.primary(r)
           and r['identity'] in ('native','ovi_lineage_gmm')]
    assert Counter(r['dataset'] for r in own) == dict(replica=24, scannet_ovi18_nyu40=54,
                                                     kitti360=27, semantickitti=33)
    assert len({(r['dataset'],r['scene']) for r in own}) == 46
    assert manifest['online_mapping_rerun'] is False
    for ds in m.DATASETS[:2]:
        methods = {g['method'] for g in groups if g['dataset']==ds and m.primary(g)}
        assert {'NACLIP-3D','Trident-3D','ConceptFusion','converged'} <= methods
    for ds in m.DATASETS[2:]:
        assert any(g['method']=='OVO-SLAM' and g['dataset']==ds for g in groups)
    keys=[(r['dataset'],r['scene'],r['seed'],r['method'],r['identity'],r['vocabulary'],r['radius_m'],r['range']) for r in rows]
    assert len(keys)==len(set(keys))
