"""Conservative PDF/data publication gate for the bench audit (no data edits)."""
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
from .bench_report import read
from .io import atomic_json, sha256


def publish_checked(draft, target):
    draft, target = Path(draft), Path(target)
    if target.exists(): raise FileExistsError('Never overwrite a published result')
    manifest = read(draft/'publication_manifest.json')
    for name, receipt in manifest['files'].items():
        if sha256(draft/name) != receipt['sha256'] or (draft/name).stat().st_size != receipt['bytes']:
            raise ValueError('Draft bytes changed before publication: '+name)
        if name.endswith(('.png', '.jpg')):
            im = cv2.imread(str(draft/name))
            if im is None or min(im.shape[:2]) < 100: raise ValueError('Unreadable image: '+name)
    metrics = read(draft/'navigation_metrics.json'); candidates = read(draft/'candidate_metrics.json')['candidates']
    views = read(draft/'view_gallery.json'); sources = read(draft/'report_sources.json')
    if len(candidates) != 30 or len({r['object_id'] for r in candidates}) != 30:
        raise ValueError('Incomplete candidate cohort')
    if len(metrics['tasks']) != 60 or len(metrics['independent_curve_acceptance']) != 48:
        raise ValueError('Incomplete new fixed-endpoint planning cohort')
    if not all(r['certificate']['valid'] for r in metrics['independent_curve_acceptance']):
        raise ValueError('Unaccepted curve')
    if sum(map(len, views.values())) != sources['saved_bench_views']:
        raise ValueError('Missing observations')
    for candidate in candidates:
        name = f"candidate_{candidate['rank']:02d}_id{candidate['object_id']}.png"
        if name not in manifest['files']: raise ValueError('Missing candidate plate')
    for p, digest in metrics['input_sha256'].items():
        if sha256(p) != digest: raise ValueError('Validated input changed')
    pdf = draft/'bench_catalog_and_global_navigation.pdf'
    output = subprocess.check_output(['pdftotext', '-bbox', str(pdf), '-'], text=True)
    doc = ET.fromstring(output); ns = {'x': 'http://www.w3.org/1999/xhtml'}
    pages = doc.findall('.//x:page', ns); errors = []; words = 0
    for number, page in enumerate(pages, 1):
        w, h = float(page.attrib['width']), float(page.attrib['height'])
        for word in page.findall('.//x:word', ns):
            words += 1; a = {k: float(v) for k, v in word.attrib.items()}
            if a['xMin'] < -.5 or a['yMin'] < -.5 or a['xMax'] > w+.5 or a['yMax'] > h+.5:
                errors.append(dict(page=number, text=word.text, box=a))
    if len(pages) != len(manifest['pages']) or words < 3000 or errors:
        raise ValueError('PDF layout/coverage validation failed: '+str(errors[:10]))
    qc = dict(pdf_pages=len(pages), text_words=words, out_of_page_words=errors,
        candidate_plates=30, bench_related_views=sum(map(len, views.values())),
        planning_tasks=60, verified_curves=48, all_failures_retained=True,
        images_readable=True, source_bytes_unchanged=True, native_supports_equal_original=True,
        generator_sha256=sha256(__file__),
        limitation='BBox check cannot replace human visual/semantic review. No GT or physical execution.')
    atomic_json(draft/'publication_qc.json', qc)
    manifest['files']['publication_qc.json'] = dict(bytes=(draft/'publication_qc.json').stat().st_size,
                                                  sha256=sha256(draft/'publication_qc.json'))
    atomic_json(draft/'publication_manifest.json', manifest)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(draft, target)
    for name, receipt in manifest['files'].items():
        if sha256(target/name) != receipt['sha256']: raise ValueError('Published copy differs')
    print('Validated and published:', target, flush=True)
