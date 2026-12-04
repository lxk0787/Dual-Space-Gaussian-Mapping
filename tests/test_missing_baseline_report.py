import importlib.util
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]


def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/(name+'.py'))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_missing_seed_invalidates_headline_without_dropping_evidence():
    m=module('report-missing-baselines')
    rows=[dict(scene='office0',seed=s,status='success',metrics={'semantic_miou':.4}) for s in (0,1)]
    result=m.indoor_summary(rows,['office0'])
    stat=result['aggregate']['semantic_miou']
    assert stat['macro_mean'] is None
    assert stat['missing_cells']==[{'scene':'office0','seed':2}]
    assert stat['available_case']['macro_mean']==.4
    assert result['per_scene']['office0']['metrics']['semantic_miou']['mean'] is None


def test_odf_is_editable_xml_with_tables_and_chinese(tmp_path):
    m=module('document_odf');out=tmp_path/'report.odt'
    m.write_odt(out,[dict(kind='heading',text='室内外指标',level=1),dict(kind='p',text='严格统一协议'),dict(kind='table',headers=['方法','分数'],rows=[['OVO-SLAM','0.4']])])
    with zipfile.ZipFile(out) as z:
        assert z.infolist()[0].filename=='mimetype'
        assert z.infolist()[0].compress_type==zipfile.ZIP_STORED
        assert z.read('mimetype')==b'application/vnd.oasis.opendocument.text'
        text=z.read('content.xml').decode();ET.fromstring(text)
        assert '室内外指标' in text and 'OVO-SLAM' in text and 'table:table' in text
        ET.fromstring(z.read('META-INF/manifest.xml'))
