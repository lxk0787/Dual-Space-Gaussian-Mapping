import importlib.util
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
spec = importlib.util.spec_from_file_location('repair_fastsam', Path(__file__).resolve().parents[1] / 'scripts/repair-field-fastsam-environment.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_only_pre_output_import_failure_retries(tmp_path):
    task = dict(operation='proposal', status='failed', attempts=[{}], output=str(tmp_path / 'output'))
    error = "ModuleNotFoundError: No module named 'ultralytics'"
    assert module.retryable(task, error)
    assert not module.retryable(dict(task, operation='transfer'), error)
    assert not module.retryable(dict(task, attempts=[{}, {}]), error)
    assert not module.retryable(task, 'CUDA out of memory')
    (tmp_path / 'output').mkdir()
    assert not module.retryable(task, error)
