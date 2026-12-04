"""Validate the frozen meeting deliverable without inference or optional PPT deps."""
import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / 'reports/briefings/20260920_indoor_outdoor'


def test_metric_table_retains_protocols_and_finite_values():
    rows=json.loads((PACK/'tables/all_metrics_long.json').read_text())
    assert len(rows)>5000
    protocols={r['protocol'] for r in rows}
    assert {'replica_ovi8','scannet_ovi18_nyu40','kitti360_public9/static',
            'semantickitti_public11_legacy_camera10m','current_outdoor/semantickitti_08'} <= protocols
    assert all(isinstance(r['value'],(int,float)) and r['value']==r['value'] for r in rows)
    # No native persistent RayFronts instance metrics invented in the current comparison.
    assert not any(r['protocol'].startswith('current_outdoor/') and r['method']=='RayFronts'
                   and (r['metric'].startswith('instance') or r['metric'].startswith('panoptic.')) for r in rows)


def test_source_and_figure_hashes():
    manifest=json.loads((PACK/'source_manifest.json').read_text())
    for rel,record in manifest['sources'].items():
        snapshot=PACK/'sources'/rel
        if not snapshot.exists(): snapshot=PACK/'qualitative'/'__'.join(Path(rel).parts)
        assert snapshot.is_file(), rel
        assert hashlib.sha256(snapshot.read_bytes()).hexdigest()==record['sha256']
    assert manifest['validation']['indoor_macro_recomputed']
    for fig in manifest['figures']: assert (PACK/fig['path']).is_file()


def test_presentation_and_excel_packages_and_shape_bounds():
    with zipfile.ZipFile(PACK/'汇报草稿.pptx') as z:
        assert z.testzip() is None
        ns={'p':'http://schemas.openxmlformats.org/presentationml/2006/main',
            'a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
        xml=ET.fromstring(z.read('ppt/presentation.xml'));size=xml.find('p:sldSz',ns)
        width,height=int(size.attrib['cx']),int(size.attrib['cy'])
        slides=[n for n in z.namelist() if re.fullmatch(r'ppt/slides/slide\d+\.xml',n)]
        assert len(slides)>=25
        for name in slides:
            root=ET.fromstring(z.read(name))
            for transform in root.findall('.//a:xfrm',ns):
                off,ext=transform.find('a:off',ns),transform.find('a:ext',ns)
                if off is None or ext is None:continue
                x,y=int(off.attrib['x']),int(off.attrib['y'])
                assert 0<=x and 0<=y
                assert x+int(ext.attrib['cx'])<=width+3
                assert y+int(ext.attrib['cy'])<=height+3
    with zipfile.ZipFile(PACK/'完整指标.xlsx') as z:
        assert z.testzip() is None
        assert 'xl/workbook.xml' in z.namelist()


def test_offline_gallery_internal_links_and_coverage():
    markup=(PACK/'index.html').read_text()
    for link in re.findall(r'(?:href|src)="([^"]+)"',markup):
        assert (PACK/link).is_file(), link
    coverage=list(csv.DictReader((PACK/'tables/coverage.csv').open(encoding='utf-8-sig')))
    assert coverage
    assert all(r['completed']==r['expected'] for r in coverage)
    readme=(PACK/'README.md').read_text()
    assert 'NYU40' in readme and 'TSDF' in readme and 'N/A' in readme
