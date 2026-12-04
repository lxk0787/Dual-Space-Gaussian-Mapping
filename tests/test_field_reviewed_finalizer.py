import importlib.util
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
spec = importlib.util.spec_from_file_location('reviewed_finalizer', Path(__file__).resolve().parents[1] / 'scripts/finalize-field-reviewed-results.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_only_exact_completed_cohort_is_ready():
    tasks = [dict(status='complete', operation='transfer' if i < 60 else 'score') for i in range(181)]
    driver = dict(status='complete_review_required')
    assert module.ready(driver, tasks)
    assert not module.ready(dict(status='running'), tasks)
    assert not module.ready(driver, tasks[:-1])
    tasks[0]['status'] = 'failed'
    assert not module.ready(driver, tasks)
    with pytest.raises(RuntimeError):
        module.ready(dict(status='failed_review_required'), tasks)
