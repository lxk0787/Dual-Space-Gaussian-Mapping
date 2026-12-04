import importlib.util
from pathlib import Path


def module():
    path=Path(__file__).resolve().parents[1]/'scripts/audit-go2w-map-and-planning.py'
    spec=importlib.util.spec_from_file_location('capture_storage_audit',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def test_scannet_protocols_cannot_be_mixed_for_storage_means():
    m=module()
    assert m.primary_storage_protocol(dict(dataset='replica',protocol='ovi8'))
    assert m.primary_storage_protocol(dict(dataset='scannet',protocol='ovi18_nyu40'))
    assert not m.primary_storage_protocol(dict(dataset='scannet',protocol='rayfronts12'))
    assert not m.primary_storage_protocol(dict(dataset='replica',protocol='ovi18_nyu40'))


def test_storage_aggregate_retains_missing_and_scene_level_bootstrap():
    m=module()
    rows=[dict(dataset='test',method='m',status='verified_files',bytes=100),
          dict(dataset='test',method='m',status='verified_files',bytes=200),
          dict(dataset='test',method='m',status='missing',bytes=None)]
    result=m.summarize_scenes(rows)[0]
    assert result['n']==2 and result['missing']==1 and result['mean_bytes']==150
    assert result['scene_bootstrap_95_bytes']==[100.,200.]
