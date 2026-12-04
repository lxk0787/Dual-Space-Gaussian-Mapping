import importlib.util
import json
from pathlib import Path
import sys
import pytest


def coordinator(monkeypatch,tmp_path):
    path=Path(__file__).resolve().parents[1]/'scripts/run-go2w-finish-tasks.py'
    spec=importlib.util.spec_from_file_location('go2w_finish_under_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    # Empty unit fixture: no actual scene, GPU, subprocess, or result is faked.
    (tmp_path/'campaign_inputs.json').write_text(json.dumps(dict(cases=[])))
    monkeypatch.setattr(sys,'argv',[str(path),'--root',str(tmp_path),'--gpu','6'])
    return module


def test_report_failure_never_leaves_a_successful_campaign_marker(monkeypatch,tmp_path):
    module=coordinator(monkeypatch,tmp_path)
    import gmmapro.real_capture.report as report
    def fail(root):raise RuntimeError('unit renderer failure')
    monkeypatch.setattr(report,'campaign',fail)
    with pytest.raises(RuntimeError,match='unit renderer failure'):module.main()
    receipt=json.loads((tmp_path/'task_campaign_complete.json').read_text())
    assert receipt['all_complete'] is False and 'unit renderer failure' in receipt['report_error']


def test_campaign_success_is_committed_only_after_report_returns(monkeypatch,tmp_path):
    module=coordinator(monkeypatch,tmp_path)
    import gmmapro.real_capture.report as report
    called=[]
    def render(root):
        assert json.loads((root/'task_campaign_complete.json').read_text())['all_complete'] is False
        called.append(True)
    monkeypatch.setattr(report,'campaign',render);module.main()
    assert called==[True]
    assert json.loads((tmp_path/'task_campaign_complete.json').read_text())['all_complete'] is True
