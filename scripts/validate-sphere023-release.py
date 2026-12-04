#!/usr/bin/env python3
"""Validate the published sphere matrix without rerunning any planner."""
import json,re,subprocess
from pathlib import Path
from gmmapro.navigation.ompl_common import sha,save

ROOT=Path('/root/gmmappro');OUT=ROOT/'reports/latest/navigation_sphere023_20261028'
RUN=Path('/runs/navigation-sphere023-full-v1');UP=Path('/data/external/navigation_references/splatnav-official-e996e229')

def main():
    read=lambda p:json.loads(p.read_text())
    validation=read(OUT/'validation.json');release=read(OUT/'release.json');manifest=read(RUN/'manifest.json')
    assert validation['expected']==validation['rows']==5400 and not validation['missing'] and not validation['failed_workers']
    assert len(read(OUT/'scene_wise.json'))==180
    assert len(list((OUT/'visual_gallery').glob('*/*.jpg')))==release['gallery_images']==90
    assert sha(OUT/'navigation_sphere023.pdf')==release['pdf_sha256']
    assert sha(OUT/'scene_wise.json')==release['metrics_sha256']
    for name,value in manifest['source']['sources'].items():assert sha(ROOT/name)==value,name
    for name,value in manifest['source']['official_sources'].items():assert sha(UP/name)==value,name
    assert not subprocess.check_output(['git','-C',str(UP),'diff','HEAD','--'],text=True)
    info=subprocess.check_output(['pdfinfo',str(OUT/'navigation_sphere023.pdf')],text=True)
    pages=int(re.search(r'Pages:\s+(\d+)',info).group(1));assert pages==101
    assert (OUT/'navigation_sphere023.pdf').stat().st_size<100*1024**2
    tests=Path('/runs/navigation-sphere023-release-pytest.log').read_text()
    assert '1667 passed, 18 skipped' in tests
    native=Path('/runs/navigation-sphere023-release-ctest.log').read_text();assert '100% tests passed, 0 tests failed out of 4' in native
    # Keep report source outside the experiment source hash set: report changes
    # cannot alter frozen algorithm inputs or outputs.
    assert sha(ROOT/'scripts/report-sphere023-navigation.py')==release['report_script_sha256']
    save(OUT/'release_validation.json',dict(valid=True,queries=5400,scenes=30,methods=6,seeds=[0,1,2],
        pdf_pages=pages,gallery_images=90,upstream_source_unchanged=True,algorithm_source_unchanged=True,
        pytest_summary='1667 passed, 18 skipped',ctest='4/4',validator_sha256=sha(__file__),
        files={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='release_validation.json'}))
    print('PASS: 5400 queries, 180 scene-method rows, 90 images, 101-page PDF, frozen sources and tests')

if __name__=='__main__':main()
