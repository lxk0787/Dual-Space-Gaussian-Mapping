"""Lossless receipt publication/recovery, no accuracy thresholds changed."""
from dataclasses import replace
import numpy as np
import pytest
from gmmapro.core.packed_receipts import PackedReceipts, ByteKeyPackedReceipts
from gmmapro.core.observed_surface import ObservedSupportConfig, ObservedSurfaceBank


@pytest.mark.parametrize('cls', [PackedReceipts, ByteKeyPackedReceipts])
def test_sorted_batches_detach_and_preserve_logical_int64_order(cls, tmp_path):
    store = cls(block_size=3)
    keys = [(2**40, -3, 2, 1), (1, -2**63, 0, 0), (1, 2**63-1, 0, 0),
            (1, -1, 3, 0), (1, -1, -3, 0), (2, 0, 0, 0), (1, 0, 0, 0)]
    for i, key in enumerate(keys):
        store[key] = (i+.25, np.arange(3.)+i, np.arange(9.).reshape(3, 3)+i, i)
    saved = store[keys[2]]; del store[keys[2]]; store[keys[2]] = saved
    assert [k for k, _ in store.iter_sorted_items(minimum_views=3)] == sorted(keys[3:])
    assert len(store) == len(keys)  # the low-view evidence remains recoverable
    for batch_size in [1, 2, 99]:
        items = list(store.iter_sorted_items(batch_size=batch_size))
        assert [k for k, _ in items] == sorted(keys)
        for key, packet in items:
            for a, b in zip(packet, store[key]):
                np.testing.assert_array_equal(a, b)
        items[0][1][1][:] = -999
        assert np.all(store[items[0][0]][1] >= 0)
    store.save(tmp_path/'state')
    restored = cls.load(tmp_path/'state.npz')
    # Continuation within a partially occupied final numeric block.
    restored[(99, 0, 0, 0)] = saved
    for key in keys:
        for a, b in zip(store[key], restored[key]):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('bad', [2**63, -1, .5, float('inf'), float('nan')])
def test_bad_view_counter_cannot_partially_mutate_store(bad):
    store = ByteKeyPackedReceipts(block_size=2)
    key = (7, 0, 0, 0); packet = (1., np.ones(3), np.eye(3), 2)
    store[key] = packet
    for target in (key, (8, 0, 0, 0)):
        with pytest.raises(ValueError):
            store[target] = (99., np.zeros(3), np.zeros((3, 3)), bad)
        assert len(store) == 1 and store.allocated == 1
        for a, b in zip(store[key], packet):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('damage', ['float_keys', 'float_views', 'negative_views', 'nan_values',
                                    'duplicate_keys', 'scalar_views', 'vector_schema', 'float_schema'])
def test_archive_validation_rejects_silent_truncation_and_damage(tmp_path, damage):
    arrays = dict(schema=np.array(1), keys=np.array([[1, 0, 0, 0], [2, 0, 0, 0]], np.int64),
                  values=np.ones((2, 13), np.float64), views=np.ones(2, np.int64))
    if damage == 'float_keys': arrays['keys'] = arrays['keys'].astype(float)+.1
    if damage == 'float_views': arrays['views'] = arrays['views'].astype(float)
    if damage == 'negative_views': arrays['views'][0] = -1
    if damage == 'nan_values': arrays['values'][0, 0] = np.nan
    if damage == 'duplicate_keys': arrays['keys'][1] = arrays['keys'][0]
    if damage == 'scalar_views': arrays['views'] = np.array(1)
    if damage == 'vector_schema': arrays['schema'] = np.array([1])
    if damage == 'float_schema': arrays['schema'] = np.array(1.)
    np.savez(tmp_path/'bad.npz', **arrays)
    with pytest.raises(ValueError): ByteKeyPackedReceipts.load(tmp_path/'bad.npz')


def test_checkpoint_failure_preserves_previous_archive(tmp_path, monkeypatch):
    path = tmp_path/'recoverable.npz'; store = ByteKeyPackedReceipts()
    store[(1, 0, 0, 0)] = (1., np.zeros(3), np.eye(3), 1)
    store.save(path); original = path.read_bytes()
    def fail(stream, **arrays):
        stream.write(b'incomplete checkpoint')
        raise OSError('simulated write failure')
    monkeypatch.setattr(np, 'savez_compressed', fail)
    with pytest.raises(OSError): store.save(path)
    assert path.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ['recoverable.npz']


def test_empty_and_unsorted_archive_exact_bits(tmp_path):
    for cls in (PackedReceipts, ByteKeyPackedReceipts):
        empty = cls(); empty.save(tmp_path/'empty.npz')
        assert not list(cls.load(tmp_path/'empty.npz').iter_sorted_items())
    keys = np.array([[5, -2, 3, 0], [1, -1, 0, 0]], np.int64)
    values = np.arange(26.).reshape(2, 13); values[0, 2] = -0.
    views = np.array([np.iinfo(np.int64).max, 0], np.int64)
    np.savez(tmp_path/'input.npz', schema=np.array(1), keys=keys, values=values, views=views)
    store = ByteKeyPackedReceipts.load(tmp_path/'input.npz'); store.save(tmp_path/'output.npz')
    with np.load(tmp_path/'output.npz') as z:
        assert z['values'].tobytes() == values[::-1].tobytes()
        assert z['views'].tobytes() == views[::-1].tobytes()
        assert z['keys'].tobytes() == keys[::-1].tobytes()


def test_legacy_unsigned_view_counts_restore_without_truncation(tmp_path):
    arrays = dict(schema=np.array(1), keys=np.array([[1, 0, 0, 0]], np.int64),
                  values=np.ones((1, 13)), views=np.array([65535], np.uint16))
    np.savez(tmp_path/'legacy.npz', **arrays)
    store = ByteKeyPackedReceipts.load(tmp_path/'legacy.npz')
    assert store[(1, 0, 0, 0)][3] == 65535
    store.save(tmp_path/'canonical.npz')
    with np.load(tmp_path/'canonical.npz') as z:
        assert z['views'].dtype == np.int64 and z['views'][0] == 65535
    arrays['views'] = np.array([2**63], np.uint64)
    np.savez(tmp_path/'overflow.npz', **arrays)
    with pytest.raises(ValueError): ByteKeyPackedReceipts.load(tmp_path/'overflow.npz')


def test_packed_publication_never_expands_all_packets(monkeypatch):
    cfg = ObservedSupportConfig(receipt_storage='dictionary')
    reference = ObservedSurfaceBank(cfg)
    packed = ObservedSurfaceBank(replace(cfg, receipt_storage='packed_keys'))
    rng = np.random.default_rng(0)
    points = rng.normal(size=(300, 3))
    ids = rng.choice([7, 9, 2**40+1], 300)
    for frame in range(3):
        for bank in (reference, packed): bank.update(frame, points, ids)
    def eager_forbidden(*args, **kwargs):
        raise AssertionError('must stream keys rather than mapping.items()')
    monkeypatch.setattr(packed.cells, 'items', eager_forbidden)
    for mapping in ({7:11, 9:11}, {}, {7:7, 9:9, 2**40+1:2**40+1}):
        a, b = reference.resolve(mapping), packed.resolve(mapping)
        for name in ('entities', 'means', 'covariances', 'views'):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        for x, y in zip(a.decode(points), b.decode(points)): np.testing.assert_array_equal(x, y)
