"""Lossless blocked storage for observed-surface sufficient statistics.

Only storage changes: all nine second moments are preserved (including tiny
floating-point asymmetry). Keys remain stable entity/cell tuples, never row IDs.
No eviction, quantization, or feature storage; published query models are separate.
"""
from collections.abc import MutableMapping
import operator
import os
from pathlib import Path
import struct
import tempfile
import numpy as np


class PackedReceipts(MutableMapping):
    def __init__(self, block_size=4096):
        if not isinstance(block_size, int) or block_size <= 0:
            raise ValueError('positive integer block size required')
        self.block_size = block_size
        self.rows = {}
        self.blocks = []
        self.views = []
        self.reusable = []
        self.allocated = 0

    def __len__(self):
        return len(self.rows)

    def __contains__(self, key):
        return self._encode_key(key) in self.rows

    def __iter__(self):
        return (self._decode_key(key) for key in self.rows)

    def _encode_key(self, key):
        return key

    def _decode_key(self, key):
        return key

    def __getitem__(self, key):
        b, r = divmod(self.rows[self._encode_key(key)], self.block_size)
        value = self.blocks[b][r]
        # Return copies, as with a fresh dictionary packet. No externally
        # mutable view can silently alter the live sufficient statistics.
        return float(value[0]), value[1:4].copy(), value[4:].reshape(3, 3).copy(), int(self.views[b][r])

    def __setitem__(self, key, packet):
        key = self._encode_key(key)
        w, s, q, v = packet
        s, q = np.asarray(s, float), np.asarray(q, float)
        # Validate BEFORE allocating a slot or overwriting any existing moment.
        # An overflowing view counter used to fail only after W/S/Q were written.
        try:
            count = int(v)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError('nonnegative int64 view count required') from error
        if count != v or not 0 <= count <= np.iinfo(np.int64).max:
            raise ValueError('nonnegative int64 view count required')
        if s.shape != (3,) or q.shape != (3, 3) or not np.isfinite(w) or not np.isfinite(s).all() or not np.isfinite(q).all():
            raise ValueError('finite aligned receipt required')
        if key not in self.rows:
            if self.reusable:
                row = self.reusable.pop()
            else:
                row = self.allocated
                if row % self.block_size == 0:
                    self.blocks.append(np.empty((self.block_size, 13), np.float64))
                    self.views.append(np.empty(self.block_size, np.int64))
                self.allocated += 1
            self.rows[key] = row
        b, r = divmod(self.rows[key], self.block_size)
        self.blocks[b][r, 0] = w
        self.blocks[b][r, 1:4] = s
        self.blocks[b][r, 4:] = q.reshape(9)
        self.views[b][r] = count

    def __delitem__(self, key):
        self.reusable.append(self.rows.pop(self._encode_key(key)))

    @property
    def numeric_capacity_bytes(self):
        return sum(a.nbytes for a in self.blocks + self.views)

    def _sorted_layout(self):
        # Numeric logical-key ordering, NOT little-endian byte ordering. Do not
        # materialize N Python tuples or N detached sufficient-statistic packets.
        keys = np.fromiter((x for k in self.rows for x in self._decode_key(k)),
                           dtype=np.int64, count=4*len(self)).reshape(-1, 4)
        rows = np.fromiter(self.rows.values(), dtype=np.int64, count=len(self))
        order = np.lexsort(tuple(keys[:, i] for i in range(3, -1, -1)))
        return keys, rows, order

    def _gather(self, rows):
        values = np.empty((len(rows), 13)); views = np.empty(len(rows), np.int64)
        block_ids = rows // self.block_size
        order = np.argsort(block_ids, kind='stable')
        starts = np.r_[0, np.flatnonzero(np.diff(block_ids[order]))+1, len(rows)]
        for begin, end in zip(starts[:-1], starts[1:]):
            selected = order[begin:end]
            if not len(selected):
                continue
            b = block_ids[selected[0]]
            offsets = rows[selected] % self.block_size
            values[selected] = self.blocks[b][offsets]
            views[selected] = self.views[b][offsets]
        return values, views

    def iter_sorted_items(self, *, batch_size=8192, minimum_views=0):
        """Detached packets in logical order, with bounded packet temporaries.

        Sorting uses O(N) numeric key/index memory; this is not an external-memory
        sort. Callers must not mutate the store while iterating.
        """
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError('positive integer batch size required')
        if not isinstance(minimum_views, int) or minimum_views < 0:
            raise ValueError('nonnegative integer minimum views required')
        keys, rows, order = self._sorted_layout()
        for begin in range(0, len(order), batch_size):
            selected = order[begin:begin+batch_size]
            values, views = self._gather(rows[selected])
            # The identical publication eligibility check precedes Python
            # packet construction, but NO low-view receipt is discarded.
            keep = views >= minimum_views
            for key, value, count in zip(keys[selected[keep]], values[keep], views[keep]):
                yield tuple(map(int, key)), (float(value[0]), value[1:4].copy(),
                                            value[4:].reshape(3, 3).copy(), int(count))

    def save(self, path):
        keys, rows, order = self._sorted_layout()
        values = np.empty((len(rows), 13)); views = np.empty(len(rows), np.int64)
        for begin in range(0, len(rows), 65536):
            selected = order[begin:begin+65536]
            values[begin:begin+len(selected)], views[begin:begin+len(selected)] = self._gather(rows[selected])
        path = Path(path)
        if not str(path).endswith('.npz'):
            path = Path(str(path)+'.npz')
        # A failed checkpoint must not truncate a previously recoverable file.
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+'.', suffix='.tmp', delete=False) as stream:
                temporary = Path(stream.name)
                np.savez_compressed(stream, schema=np.array(1), keys=keys[order], values=values, views=views)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()

    @classmethod
    def load(cls, path):
        result = cls()
        with np.load(path, allow_pickle=False) as z:
            keys, values, views = z['keys'], z['values'], z['views']
            schema = z['schema']
            if (schema.shape != () or schema.dtype.kind not in 'iu' or schema.item() != 1
                    or views.ndim != 1 or keys.shape != (len(views), 4) or values.shape != (len(views), 13)
                    or keys.dtype.kind not in 'iu' or keys.dtype.itemsize > 8
                    or views.dtype.kind not in 'iu' or views.dtype.itemsize > 8
                    or values.dtype.kind != 'f' or values.dtype.itemsize != 8
                    or np.any(views < 0) or np.any(views > np.iinfo(np.int64).max)
                    or (keys.dtype.kind == 'u' and np.any(keys > np.iinfo(np.int64).max))
                    or not np.isfinite(values).all()):
                raise ValueError('invalid receipt archive')
            # Restore exact raw numbers in blocks. No per-record covariance
            # calculation, int truncation, duplicate collapse or quantization.
            for row, key in enumerate(keys):
                encoded = result._encode_key(tuple(map(int, key)))
                if encoded in result.rows:
                    raise ValueError('duplicate receipt keys')
                result.rows[encoded] = row
            for begin in range(0, len(keys), result.block_size):
                size = min(result.block_size, len(keys)-begin)
                block = np.empty((result.block_size, 13), np.float64)
                counts = np.empty(result.block_size, np.int64)
                block[:size] = values[begin:begin+size]
                counts[:size] = views[begin:begin+size]
                result.blocks.append(block); result.views.append(counts)
            result.allocated = len(keys)
        return result


class ByteKeyPackedReceipts(PackedReceipts):
    """Exact four signed-int64 keys, no lossy hashing or coordinate quantization.

    Wire format stays logical int64 tuples; encoded byte order is never used
    for traversal/sorting decisions. Python dict still resolves hash collisions.
    """
    _codec = struct.Struct('<qqqq')

    def _encode_key(self, key):
        if not isinstance(key, tuple) or len(key) != 4:
            raise ValueError('four integer logical coordinates required')
        try:
            return self._codec.pack(*(operator.index(x) for x in key))
        except (TypeError, struct.error, OverflowError) as error:
            raise ValueError('signed-int64 logical key required') from error

    def _decode_key(self, key):
        return self._codec.unpack(key)
