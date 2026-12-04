#!/usr/bin/env python3
"""Fail-closed release check of all six methods, native-free control and PDF."""
import json,subprocess
from pathlib import Path
from datetime import datetime,timezone
from gmmapro.navigation.ompl_common import sha,save

root=Path('/root/gmmappro/reports/latest/navigation_narrow_complete_20261027')
read=lambda p:json.loads(Path(p).read_text())
manifest=read(root/'manifest.json');complete=read(root/'complete.json');metrics=read(root/'scene_wise.json');queries=read(root/'per_query.json')
assert complete['workers']==774 and complete['queries']==11736 and len(metrics)==258 and len(queries)==11736
assert len({(r['scene'],r['method'],r['seed'],r['task']) for r in queries})==11736
assert sum(m['requests'] for m in metrics)==11736 and sum(m['successes'] for m in metrics)==sum(r['success'] for r in queries)
assert len({m['scene'] for m in metrics})==43 and len({m['method'] for m in metrics})==6
failures=read(root/'failures.json');assert len(failures)==sum(not r['success'] for r in queries)
assert all('pipe' not in m['scene'].lower() and m['scene']!='spirelli' for m in metrics)
controls=0;input_hashes={}
for source in manifest['sources']:
    assert sha(source['path'])==source['sha256'];data=read(source['path']);mf=data['manifest']
    assert data['complete'] and not mf.get('reused_from')
    assert mf['config']['wall_seconds']==60 and mf['config']['seed_seconds']==15
    key=mf['scene'];hashes=mf['input_hashes']
    if key in input_hashes:assert input_hashes[key]==hashes
    input_hashes[key]=hashes
    if mf['config'].get('native_free_enabled') is False:
        controls+=1;assert data['atlas'] is None
        assert all(r.get('free_hits',0)==0 and r.get('free_corridors',0)==0 for r in data['rows'])
assert controls==129
info=subprocess.check_output(['pdfinfo',str(root/'navigation_full_report.pdf')],text=True)
pages=int(next(line.split(':')[1] for line in info.splitlines() if line.startswith('Pages:')))
assert pages==88 and (root/'navigation_full_report.pdf').stat().st_size<100*2**20
pictures=sorted((root/'visual_gallery').glob('*.jpg'));assert len(pictures)==70
tests={}
for name,path,expected in [
    ('root_pytest','/runs/navigation-narrow-final-pytest.log','1645 passed, 17 skipped'),
    ('solver_environment','/runs/navigation-narrow-splat-environment-tests.log','22 passed, 9 skipped'),
    ('gmmap_cpu_ctest','/runs/navigation-narrow-final-ctest.log','100% tests passed, 0 tests failed out of 4')]:
    assert expected in Path(path).read_text();tests[name]=dict(summary=expected,log=path,sha256=sha(path))
save(root/'release_validation.json',dict(validated_utc=datetime.now(timezone.utc).isoformat(),workers=774,queries=11736,scenes=43,methods=6,pdf_pages=pages,
    pdf_sha256=sha(root/'navigation_full_report.pdf'),pictures={p.name:sha(p) for p in pictures},no_free_control_workers=controls,failures=len(failures),tests=tests))
print('VALIDATED: 774 workers / 11736 requests / 43 configs / 6 methods / 88 PDF pages / 70 images; no-free control verified.')
