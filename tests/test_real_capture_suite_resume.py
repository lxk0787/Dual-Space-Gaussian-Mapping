import json,runpy,sys
from pathlib import Path
import pytest
from gmmapro.real_capture.io import sha256


def preparation(tmp_path):
    (tmp_path/'task-map').mkdir();(tmp_path/'ground-support').mkdir()
    geometry=tmp_path/'task-map/native_geometry.npz';geometry.write_bytes(b'geometry')
    support=tmp_path/'ground-support/ground_support.npz';support.write_bytes(b'support')
    profiles=tmp_path/'profiles.json';profiles.write_text('{}')
    (tmp_path/'task-map/manifest.json').write_text(json.dumps(dict(profiles=str(profiles))))
    receipt=dict(complete=True,all_selected_geometry_frames=2806,geometry_sha256=sha256(geometry),
        support_sha256=sha256(support),profiles_sha256=sha256(profiles))
    (tmp_path/'prepare_complete.json').write_text(json.dumps(receipt));return receipt


def test_finished_resume_preserves_original_gpu_job_receipt(tmp_path,monkeypatch):
    scope=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/run-go2w-registered-suite.py'))
    receipt=preparation(tmp_path)
    for policy in ['nearest','view_standoff']:
        path=tmp_path/('navigation-'+policy);path.mkdir()
        (path/'results.json').write_text(json.dumps(dict(map_sha256=receipt['geometry_sha256'],
            support_sha256=receipt['support_sha256'],tasks=[dict(status='failed')]*6,radius_m=.19,occupied_sigma=2)))
    finished=tmp_path/'suite_complete.json';finished.write_text('{"jobs": [{"original_gpu": 6}]}')
    before=finished.read_bytes()
    monkeypatch.setattr(sys,'argv',['runner','--root',str(tmp_path),'--gpus','6,7'])
    def unexpected(*a,**kw):raise AssertionError('Completed resume must not launch or query GPU jobs')
    monkeypatch.setattr(scope['subprocess'],'check_output',unexpected)
    scope['main']();assert finished.read_bytes()==before


def test_resume_refuses_changed_preparation_or_mixed_navigation(tmp_path):
    scope=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/run-go2w-registered-suite.py'))
    receipt=preparation(tmp_path);scope['validate_preparation'](tmp_path)
    (tmp_path/'profiles.json').write_text('{"changed": true}')
    with pytest.raises(ValueError,match='changed after preparation'):scope['validate_preparation'](tmp_path)
    wrong=tmp_path/'wrong.json';wrong.write_text(json.dumps(dict(map_sha256='old',support_sha256=receipt['support_sha256'])))
    with pytest.raises(ValueError,match='different geometry'):scope['validate_existing_navigation'](wrong,receipt)
