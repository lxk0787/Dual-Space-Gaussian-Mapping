#!/usr/bin/env python3
"""Read-only numeric/hash audit, then seal the completed graded report."""
import argparse,json,subprocess
from pathlib import Path
from datetime import datetime,timezone
from gmmapro.navigation.ompl_common import save,sha

p=argparse.ArgumentParser();p.add_argument('--report',type=Path,default=Path('/root/gmmappro/reports/latest/navigation_graded_20261028'));a=p.parse_args();root=a.report
read=lambda p:json.loads(Path(p).read_text())
manifest=read(root/'manifest.json');done=read(root/'complete.json');rows=read(root/'per_query.json');scenes=read(root/'scene_wise.json')
assert done['queries']==len(rows)==5400 and done['workers']==len(manifest['sources'])==540
assert len(scenes)==180 and len({r['scene'] for r in rows})==30
assert len({(r['scene'],r['method'],r['seed'],r['task']) for r in rows})==5400
assert sum(r['requests'] for r in scenes)==5400 and sum(r['successes'] for r in scenes)==sum(r['success'] for r in rows)
assert all(len([s for s in {r['scene'] for r in rows} if s.startswith(k+'_')])==10 for k in ['easy','medium','hard'])
controls=0;inputs={}
for entry in manifest['sources']:
    assert sha(entry['path'])==entry['sha256'];d=read(entry['path']);mf=d['manifest'];scene=mf['scene']
    assert d['complete'] and len(d['rows'])==10 and mf['config']['wall_seconds']==60 and mf['config']['seed_seconds']==15
    if scene in inputs:assert inputs[scene]==mf['input_hashes']
    inputs[scene]=mf['input_hashes']
    if mf['config']['native_free_enabled'] is False:
        controls+=1;assert d['atlas'] is None and all(r.get('free_corridors',0)==0 for r in d['rows'])
assert controls==90
assert len(read(root/'failures.json'))==sum(not r['success'] for r in rows)
for group in ['easy','medium','hard']:
    assert sum(r['requests'] for r in read(root/'aggregate.json') if r['group']==group)==1800
maps=read(root/'maps.json');assert all(m['physical_feasible_tasks']==10 for m in maps)
assert len([m for m in maps if m['stair_kind']])==3
info=subprocess.check_output(['pdfinfo',str(root/'navigation_graded_report.pdf')],text=True)
pages=int(next(line.split(':')[1] for line in info.splitlines() if line.startswith('Pages:')))
pictures=list((root/'visual_gallery').glob('*.jpg'));assert pages>=50 and len(pictures)>=30
assert sha(root/'navigation_graded_report.pdf')==done['pdf_sha256']
logs={}
raw_root=Path(manifest['sources'][0]['path']).parents[4]
for name in ['pytest-final.log' if (raw_root/'pytest-final.log').exists() else 'pytest.log','solver-tests.log','ctest.log']:
    path=raw_root/name;content=path.read_text()
    assert 'failed' not in content or '0 tests failed' in content
    assert 'passed' in content
    logs[name]=dict(path=str(path),sha256=sha(path),tail=content.splitlines()[-1])
save(root/'release_validation.json',dict(validated_utc=datetime.now(timezone.utc).isoformat(),workers=540,queries=5400,
    scenes=30,methods=6,pdf_pages=pages,pictures=len(pictures),no_free_workers=controls,tests=logs,
    pdf_sha256=done['pdf_sha256'],pictures_sha256={p.name:sha(p) for p in pictures},
    optional_exports_sha256={name:sha(root/name) for name in ['sigma_comparison.pdf','sigma_comparison.json','SIGMA_COMPARISON.md',
        'FEASIBLE_SUBSET.md','certified_feasible_subset.json','reference_contact_witnesses.json'] if (root/name).exists()}))
print('VALIDATED 540 workers / 5400 requests / 30 distinct scenes / 3 stair cases /',pages,'PDF pages')
