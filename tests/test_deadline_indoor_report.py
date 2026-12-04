"""Missing scenes must never be hidden by numerical aggregation."""
import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('indoor_deadline_report',
    Path(__file__).resolve().parents[1] / 'scripts/generate-indoor-deadline-ovo18-report.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize('values', [[], [1., float('nan')], [float('inf')]])
def test_incomplete_metrics_fail_closed(values):
    with pytest.raises(ValueError):
        module.stats(values)


def test_scene_bootstrap_deterministic():
    assert module.stats([.1, .2, .3]) == module.stats([.1, .2, .3])
    assert module.stats([.1, .2, .3])['n'] == 3
