#!/usr/bin/env python3
"""Low-polling durable publication after every registered run is terminal."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]


def read(path):return json.loads(Path(path).read_text())


def write(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n');temporary.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/runs/missing-baselines-unified-20260930'))
    p.add_argument('--report',type=Path,default=ROOT/'reports/latest/missing_baselines_unified_20260930')
    p.add_argument('--document',type=Path,default=ROOT/'reports/latest/indoor_outdoor_complete_supplement_20260930')
    p.add_argument('--wait',action='store_true');a=p.parse_args()
    state=a.root/'publication-status.json'
    plan=read(a.root/'plan.json');expected=len(plan['tasks'])
    while True:
        receipts=[read(a.root/'tasks'/(t['id']+'.json')) for t in plan['tasks']]
        counts=Counter(r['status'] for r in receipts)
        write(state,dict(status='waiting',counts=dict(counts),expected_tasks=expected,updated_utc=time.time()))
        if not counts.get('pending') and not counts.get('running'):break
        if not a.wait:raise RuntimeError('evaluation queue not terminal')
        time.sleep(60)
    try:
        env=os.environ.copy();env['PYTHONPATH']=':'.join(['/data/python-deps/report-pdf',str(ROOT/'src'),str(ROOT/'scripts')]);env['CUDA_VISIBLE_DEVICES']=''
        def run(command,name):
            with (a.root/name).open('ab') as log:subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        write(state,dict(status='reporting',counts=dict(counts),updated_utc=time.time()))
        if not (a.report/'manifest.json').exists():
            run([sys.executable,str(ROOT/'scripts/report-missing-baselines.py'),'--root',str(a.root),'--output',str(a.report)],'final-report.log')
        report=read(a.report/'manifest.json')
        if report['counts']!=dict(counts):raise ValueError('published report differs from current queue receipts')
        if not (a.document/'manifest.json').exists():
            run([sys.executable,str(ROOT/'scripts/build-indoor-outdoor-results-pdf.py'),'--output-dir',str(a.document),'--supplement',str(a.report),'--odt',
                 '--font','/runs/indoor-outdoor-complete-pdf-v2-20260930/NotoSansSC-Regular.ttf'],'final-document.log')
        manifest=read(a.document/'manifest.json');pdf=a.document/manifest['pdf'];odt=a.document/manifest['odt']['path']
        assert hashlib.sha256(pdf.read_bytes()).hexdigest()==manifest['pdf_sha256']
        assert hashlib.sha256(odt.read_bytes()).hexdigest()==manifest['odt']['sha256']
        text=subprocess.check_output(['pdftotext',str(pdf),'-'],text=True)
        for method in ('NACLIP','Trident','ConceptFusion','OVO-SLAM'):assert method in text
        with zipfile.ZipFile(odt) as z:
            assert z.read('mimetype')==b'application/vnd.oasis.opendocument.text'
            ET.fromstring(z.read('content.xml'));ET.fromstring(z.read('META-INF/manifest.xml'))
        validation=dict(status='complete' if report['status']=='complete' else 'published_with_failures',counts=dict(counts),
            pdf=str(pdf),odt=str(odt),pages=manifest['pages'],all_requested_method_names_present=True,editable_odf_xml_valid=True,
            remaining_failed_or_blocked=int(counts.get('failed',0)+counts.get('blocked',0)),updated_utc=time.time())
        write(a.document/'validation.json',validation);write(state,validation)
    except BaseException as exc:
        write(state,dict(status='publication_failed',error=repr(exc),counts=dict(counts),updated_utc=time.time()));raise


if __name__=='__main__':main()
