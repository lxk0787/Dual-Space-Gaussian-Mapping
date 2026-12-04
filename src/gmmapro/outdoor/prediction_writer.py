"""Bounded lossless experimental-cache writer; not part of the query map."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np


class BoundedPredictionWriter:
    """One compression worker, backpressure, copied inputs and explicit flush.

    Worker errors are re-raised by submit/close, never discarded. Maximum
    pending includes the in-flight job. Normal completion MUST call close
    before any evaluator reads the prediction cache.
    """
    def __init__(self, maximum_pending=2):
        if maximum_pending < 1:
            raise ValueError('maximum_pending must be positive')
        self.maximum_pending = maximum_pending
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._pending = deque()
        self._seen = set()
        self._closed = False
        self.pending_bytes = 0
        self.peak_pending_bytes = 0
        self.peak_pending_jobs = 0
        self.records = []
        self.flush_s = 0.0

    @staticmethod
    def _write(path, arrays):
        started = time.perf_counter()
        np.savez_compressed(path, **arrays)
        return dict(path=str(path), worker_s=time.perf_counter()-started,
                    file_bytes=Path(path).stat().st_size)

    def _consume(self):
        future, size = self._pending.popleft()
        try:
            self.records.append(future.result())
        finally:
            self.pending_bytes -= size

    def submit(self, path, arrays):
        if self._closed:
            raise RuntimeError('writer is closed')
        path = Path(path)
        if path in self._seen or path.exists():
            raise FileExistsError(path)
        while self._pending and (len(self._pending) >= self.maximum_pending or self._pending[0][0].done()):
            self._consume()
        # Never retain provider-owned arrays that can mutate next frame.
        snapshot = {k: np.array(v, copy=True) for k, v in arrays.items()}
        if any(v.dtype.hasobject for v in snapshot.values()):
            raise ValueError('object arrays are not valid prediction caches')
        size = sum(v.nbytes for v in snapshot.values())
        future = self._executor.submit(self._write, path, snapshot)
        self._seen.add(path)
        self._pending.append((future, size))
        self.pending_bytes += size
        self.peak_pending_bytes = max(self.peak_pending_bytes, self.pending_bytes)
        self.peak_pending_jobs = max(self.peak_pending_jobs, len(self._pending))

    def close(self):
        if self._closed:
            return
        started = time.perf_counter()
        try:
            while self._pending:
                self._consume()
        finally:
            self._executor.shutdown(wait=True)
            self._closed = True
            self.flush_s += time.perf_counter()-started

    def statistics(self):
        return dict(maximum_pending=self.maximum_pending, peak_pending_jobs=self.peak_pending_jobs,
                    peak_snapshot_bytes=self.peak_pending_bytes, pending_jobs=len(self._pending),
                    completed_jobs=len(self.records), flush_s=self.flush_s,
                    worker_s_sum=sum(r['worker_s'] for r in self.records),
                    total_cache_bytes=sum(r['file_bytes'] for r in self.records), records=self.records)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
