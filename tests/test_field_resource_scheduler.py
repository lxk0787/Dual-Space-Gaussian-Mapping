import importlib.util
import os
from pathlib import Path
import subprocess
import sys

spec = importlib.util.spec_from_file_location('field_resource_scheduler',
    Path(__file__).resolve().parents[1] / 'scripts/resume-field-resource-scheduler.py')
scheduler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scheduler)


def test_birth_receipt_and_reuse_protection():
    receipt = scheduler.process_receipt(os.getpid())
    assert scheduler.same_process(receipt)
    assert not scheduler.same_process(dict(receipt, birth_tick=receipt['birth_tick'] + 1))


def test_only_exact_worker_can_be_adopted():
    root = Path('/runs/example')
    receipt = dict(argv=[sys.executable, '/root/gmmappro/scripts/run-outdoor-field-suite.py',
                        'worker', '--root', str(root), '--task', 'replay-F-kitti360-0000'])
    assert scheduler.is_worker(receipt, root, 'replay-F-kitti360-0000')
    assert not scheduler.is_worker(receipt, root, 'replay-R-kitti360-0000')
    assert not scheduler.is_worker(receipt, Path('/runs/elsewhere'), 'replay-F-kitti360-0000')
    assert not scheduler.is_worker(None, root, 'x')


def test_dead_process_not_adopted():
    process = subprocess.Popen([sys.executable, '-c', 'pass'])
    process.wait()
    assert scheduler.process_receipt(process.pid) is None


def test_resource_limit():
    assert scheduler.cpu_admissible(2, 6, 100 * (1 << 30), 0)
    assert not scheduler.cpu_admissible(6, 6, 100 * (1 << 30), 0)
    assert not scheduler.cpu_admissible(2, 6, 47 * (1 << 30), 0)
    assert not scheduler.cpu_admissible(2, 6, 100 * (1 << 30), 1e6)
