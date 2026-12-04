from threading import Event

import numpy as np
import pytest

from gmmapro.outdoor.prediction_writer import BoundedPredictionWriter


def test_writer_copies_inputs_and_flushes_all_compressed_arrays(tmp_path):
    array = np.arange(100, dtype=np.uint16)
    with BoundedPredictionWriter(2) as writer:
        for i in range(5):
            writer.submit(tmp_path/f'{i}.npz', dict(labels=array))
            array += 1
    for i in range(5):
        with np.load(tmp_path/f'{i}.npz') as z:
            np.testing.assert_array_equal(z['labels'], np.arange(100)+i)
    stats = writer.statistics()
    assert stats['pending_jobs'] == 0 and stats['completed_jobs'] == 5
    assert stats['peak_pending_jobs'] <= 2 and stats['peak_snapshot_bytes'] <= 400
    writer.close()
    with pytest.raises(RuntimeError):
        writer.submit(tmp_path/'late.npz', dict(labels=array))


def test_writer_propagates_failure_and_rejects_overwrite(tmp_path):
    writer = BoundedPredictionWriter(1)
    writer.submit(tmp_path/'missing'/'bad.npz', dict(labels=np.ones(2)))
    with pytest.raises(FileNotFoundError):
        writer.close()
    with BoundedPredictionWriter() as other:
        other.submit(tmp_path/'a.npz', dict(labels=np.ones(2)))
        with pytest.raises(FileExistsError):
            other.submit(tmp_path/'a.npz', dict(labels=np.ones(2)))


def test_writer_backpressure_bound_and_no_provider_array_alias(tmp_path, monkeypatch):
    entered, release = Event(), Event()
    original = BoundedPredictionWriter._write
    def blocked(path, arrays):
        entered.set()
        assert release.wait(3)
        return original(path, arrays)
    monkeypatch.setattr(BoundedPredictionWriter, '_write', staticmethod(blocked))
    with BoundedPredictionWriter(1) as writer:
        values = np.ones(5)
        writer.submit(tmp_path/'one.npz', dict(values=values))
        assert entered.wait(3)
        values[:] = 8
        assert writer.statistics()['peak_pending_jobs'] == 1
        release.set()
    with np.load(tmp_path/'one.npz') as z:
        np.testing.assert_array_equal(z['values'], np.ones(5))
