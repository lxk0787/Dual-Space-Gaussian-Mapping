#!/usr/bin/env python3
"""Validate frozen inputs, source, all queries, ground constraints and gallery."""
import json,re,subprocess,hashlib
from pathlib import Path
from gmmapro.navigation.ompl_common import save,sha

REPO=Path('/root/gmmappro');OUT=REPO/'reports/latest/navigation_ground_complex_20261028'
RUN=Path('/runs/navigation-ground-full-v1');INPUTS=Path('/runs/navigation-ground-field-v1/inputs');ASSETS=Path('/runs/navigation-ground-assets-v3/inputs')
UP=Path('/data/external/navigation_references/splatnav-official-e996e229')

def main():
    read=lambda p:json.loads(p.read_text())
    cfg=read(RUN/'manifest.json');validation=read(OUT/'validation.json');release=read(OUT/'release.json')
    assert validation['expected']==validation['rows']==3600 and not validation['missing'] and not validation['failed_workers']
    assert len(cfg['scenes'])==30 and cfg['seeds']==[0,1,2] and cfg['radius_m']==.23
    assert len(read(OUT/'scene_wise.json'))==120
    for name,h in cfg['source']['sources'].items():assert sha(REPO/name)==h,name
    for name,h in cfg['source']['official_sources'].items():assert sha(UP/name)==h,name
    assert not subprocess.check_output(['git','-C',str(UP),'diff','HEAD','--'],text=True)
    for s in cfg['scenes']:
        data=read(INPUTS/s/'tasks.json');meta=read(INPUTS/s/'manifest.json');source=read(ASSETS/s/'manifest.json')
        assert source['distinct_pairs']==10 and source['straight_tasks']==0
        assert meta['contract']['source_tasks_sha256']==sha(ASSETS/s/'tasks.json') and meta['contract']['source_mesh_sha256']==sha(ASSETS/s/'mesh.npz')
        assert meta['invalid_components']==0 and meta['contract']['views']==360
        assert meta['contract']['width']==640 and meta['contract']['height']==480
        assert meta['native_config']['minimum_pixels']==200 and meta['native_config']['minimum_lines']==8
        assert 'window' not in data['family'] and data['body_axes']==[.23]*3
        assert all(r['reference_physical_valid'] and r['detour']>=1.15 for r in read(ASSETS/s/'reference_audit.json')['rows'])
    devices={r['device'] for r in read(OUT/'builds.json') if r['device']};assert len(devices)<=2
    stats=read(OUT/'scene_wise.json')
    assert max(r['max_accepted_ground_height_error_m'] for r in stats if 'two_storey' not in r['scene'])<=2e-6
    assert sum(r['corridor_hits'] for r in stats if r['method']=='splat_ground_free')>0
    assert len(list((OUT/'visual_gallery').glob('*/*.jpg')))==release['images']==90
    assert sha(OUT/'navigation_ground_complex.pdf')==release['pdf_sha256'] and sha(OUT/'scene_wise.json')==release['metrics_sha256']
    assert sha(REPO/'scripts/report-ground-splat.py')==release['report_sha256']
    info=subprocess.check_output(['pdfinfo',str(OUT/'navigation_ground_complex.pdf')],text=True)
    pages=int(re.search(r'Pages:\s+(\d+)',info).group(1));assert pages==100
    tests=Path('/runs/navigation-ground-tests-final.log').read_text();assert '1674 passed, 18 skipped' in tests
    if (OUT/'mechanism_audit_manifest.json').exists():
        audit=read(OUT/'mechanism_audit_manifest.json');timing=read(OUT/'timing_crossover.json');witness=read(OUT/'collision_witnesses.json')
        assert sha(REPO/'scripts/render-ground-splat-audit.py')==audit['script_sha256']
        assert sha(OUT/'timing_crossover.json')==audit['timing_sha256'] and sha(OUT/'collision_witnesses.json')==audit['collision_sha256']
        assert sha(OUT/'mechanism_audit.pdf')==audit['pdf_sha256']
        archived=hashlib.sha256(subprocess.check_output(['git','-C',str(REPO),'show','96ce4db:scripts/audit-ground-splat.py'])).hexdigest()
        assert timing['script_sha256']==witness['script_sha256']==archived
        assert timing['requests']==72 and all(r['physical_valid'] for r in timing['rows'])
        assert all(r['positive_collision_witness'] and r['gaussian_model_curve_certified'] for r in witness['rows'])
    save(OUT/'release_validation.json',dict(valid=True,queries=3600,scene_method_rows=120,scenes=30,seeds=[0,1,2],radius_m=.23,
        source_unchanged=True,upstream_unchanged=True,no_straight_tasks=True,distinct_task_pairs=300,max_gpus=len(devices),pdf_pages=pages,
        tests='1674 passed, 18 skipped',validator_sha256=sha(__file__),
        files={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='release_validation.json'}))
    print('PASS: 3600 queries, 300 distinct non-straight ground tasks, 90 gallery figures, 100-page PDF')

if __name__=='__main__':main()
