import importlib.util
from pathlib import Path


def load():
    path = Path(__file__).resolve().parents[1] / 'scripts/run-outdoor-local-control-evaluation.py'
    spec = importlib.util.spec_from_file_location('local_control_scheduler', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scheduler_does_not_start_in_gap_between_development_workers():
    module = load()
    states = {'select': dict(status='pending', resource='cpu'),
              'replay': dict(status='complete', resource='cpu')}
    assert not module.cpu_phase_drained(states)[0]
    states['select']['status'] = 'complete'
    assert module.cpu_phase_drained(states)[0]
    states['score'] = dict(status='running', resource='cpu')
    assert not module.cpu_phase_drained(states)[0]
    states['score']['status'] = 'complete'
    states['online'] = dict(status='running', resource='gpu')
    assert module.cpu_phase_drained(states)[0]


def test_missing_score_is_not_treated_as_complete(tmp_path):
    assert not load().completed_score(tmp_path)
