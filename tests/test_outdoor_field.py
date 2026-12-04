import copy
import json

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from gmmapro.outdoor.field_support import (GeometrySnapshot, EllipsoidSupportIndex,
    NativeSnapshotCache, owned_cell_weights)
from gmmapro.outdoor.field_evidence import FieldConfig, EvidenceLedger
from gmmapro.outdoor.responsibility_field import local_decode, softmax, loss_and_logit_gradient, fit_local_logits
from gmmapro.outdoor.field_decoder import FieldDecoder
from gmmapro.outdoor.field_diffusion import anchored_diffusion
from gmmapro.outdoor.field_replay import FieldObservation, ReplayWriter, ReplayReader


def geometry(revision=0, ids=(5,)):
    return GeometrySnapshot(revision, ids, np.zeros((len(ids), 3)), np.tile(np.diag([4., .04, .04]), (len(ids), 1, 1)))


def test_exact_long_support_and_free_filter_vs_exhaustive():
    rows = [dict(component_id=5, mean=[0, 0, 0], covariance=np.diag([100, .04, .04]), is_free=False),
            dict(component_id=1, mean=[20, 0, 0], covariance=np.eye(3), is_free=True)]
    snap = GeometrySnapshot.from_records(rows, 0)
    points = np.array([[20., 0, 0], [20, 1, 0], [-29, 0, 0]])
    index = EllipsoidSupportIndex(snap)
    fast, slow = index.query(points), index.query(points, exhaustive=True)
    np.testing.assert_array_equal(fast.indptr, slow.indptr)
    np.testing.assert_array_equal(fast.columns, slow.columns)
    np.testing.assert_array_equal(fast.likelihood, slow.likelihood)
    np.testing.assert_array_equal(fast.hard(snap)[0], [5, 0, 5])
    assert not snap.ids.flags.writeable


def test_support_ties_mass_pruning_and_occlusion():
    snap = geometry(ids=(2, 5, 9)); support = EllipsoidSupportIndex(snap).query(np.zeros((2, 3)))
    assert support.hard(snap)[0].tolist() == [2, 2]
    weights, unknown = support.normalized(accepted=[True, False], top_k=1)
    np.testing.assert_allclose(np.bincount(support.rows, weights=weights) + unknown, 1)
    np.testing.assert_allclose(unknown, [2/3, 1.])


def test_support_kernel_derivative_and_duplicate_pixel_weights():
    index = EllipsoidSupportIndex(geometry())
    p = np.array([[.2, .01, .01]])
    result = index.query(p)
    for j in range(3):
        d = np.zeros_like(p); d[0, j] = 1e-6
        numeric = (index.query(p+d).likelihood - index.query(p-d).likelihood) / 2e-6
        np.testing.assert_allclose(result.gradient[:, j], numeric, atol=1e-7)
    assert owned_cell_weights(np.zeros((20, 3)), np.arange(20)).sum() == pytest.approx(1)


def test_lineage_snapshot_cache_never_revives_deleted_or_free_ids():
    class Native:
        def component_snapshots(self, ids):
            return [dict(component_id=i, mean=[0, 0, 0], covariance=np.eye(3), is_free=i == 9) for i in ids if i in (2, 9)]
    cache = NativeSnapshotCache()
    snapshot = cache.update(Native(), [(0, 1, []), (0, 9, []), (1, 2, [1]), (2, 0, [1])])
    assert snapshot.ids.tolist() == [2]


def observe_pair(ledger, frame, parent=5):
    pose = np.eye(4); pose[0, 3] = float(frame)
    ledger.observe(frame, pose, np.full(8, parent),
        np.array([[-.8, y, 0] for y in [-.02, -.01, .01, .02]] + [[.8, y, 0] for y in [-.02, -.01, .01, .02]]),
        np.array([3]*4+[7]*4), np.full(8, .25), np.zeros((8, 3)), occupied_ids=[parent])


def test_ledger_free_rejection_and_multiview_activation_not_three_identical_poses():
    ledger = EvidenceLedger()
    with pytest.raises(ValueError, match='free'):
        ledger.observe(0, np.eye(4), [9], [[0, 0, 0]], [3], [1], [[0, 0, 0]], occupied_ids=[5])
    for i in range(3):
        observe_pair(ledger, i)
    decoder = FieldDecoder(ledger); decoder.prepare()
    ids, conf, overrides = decoder.decode([[-.8, 0, 0], [.8, 0, 0]], [5, 5], [3, 3], [.5, .5])
    assert ids.tolist() == [3, 7] and overrides == 1
    assert np.all(conf > .6)
    other = EvidenceLedger()
    assert other.view_key(np.eye(4)) == other.view_key(np.eye(4)) == 0
    assert len(other.poses) == 1


def test_rollback_lineage_world_moments_and_checkpoint_roundtrip():
    ledger = EvidenceLedger()
    for frame in range(3):
        observe_pair(ledger, frame)
    before = sum(v.weight for m in ledger.modes.values() for v in m.moments().values())
    ledger.migrate([(1, 8, [5])], geometry(3, (8,)))
    assert set(ledger.parents) == {8}
    assert sum(v.weight for m in ledger.modes.values() for v in m.moments().values()) == pytest.approx(before)
    state = json.loads(json.dumps(ledger.state(), allow_nan=False))
    restored = EvidenceLedger.restore(state)
    assert restored.state() == state
    for obj in (ledger, restored):
        obj.rollback(2)
    assert ledger.state() == restored.state()
    assert sum(v.weight for m in ledger.modes.values() for v in m.moments().values()) < before
    restored.migrate([(2, 0, [8])], geometry(4, ()))
    assert not restored.modes


def test_nonlocal_lineage_support_is_withdrawn_not_nearest_attached():
    ledger = EvidenceLedger(); observe_pair(ledger, 0)
    moved = GeometrySnapshot(1, [8], [[100, 0, 0]], [np.eye(3)])
    ledger.migrate([(1, 8, [5])], moved)
    assert not ledger.modes and ledger.counters['discarded_mass'] > 0


def test_local_x_and_theta_gradients_and_bounded_descent():
    means = np.array([[-1., 0, 0], [1., 0, 0]])
    cov = np.tile(np.eye(3), (2, 1, 1))
    q = np.array([[.1, .8, .1], [.1, .1, .8]])
    points = np.array([[-.5, .2, 0], [.7, .1, .1]])
    value, grad = local_decode(points, means, cov, q)
    np.testing.assert_allclose(value.sum(1), 1)
    for j in range(3):
        step = np.zeros_like(points); step[:, j] = 1e-6
        a, _ = local_decode(points+step, means, cov, q)
        b, _ = local_decode(points-step, means, cov, q)
        np.testing.assert_allclose(grad[:, :, j], (a-b)/2e-6, atol=1e-7)
    logits = np.log(q); operator = np.array([[.9, .1], [.1, .9]])
    target = np.eye(3)[[1, 2]]; weights = np.array([.5, .5])
    loss, gradient = loss_and_logit_gradient(logits, operator, target, weights, logits)
    for i in range(2):
        for j in range(3):
            d = np.zeros_like(logits); d[i, j] = 1e-6
            a = loss_and_logit_gradient(logits+d, operator, target, weights, logits)[0]
            b = loss_and_logit_gradient(logits-d, operator, target, weights, logits)[0]
            assert gradient[i,j] == pytest.approx((a-b)/2e-6, abs=1e-7)
    result, history = fit_local_logits(operator, target, weights, logits)
    assert len(history) <= 4 and np.all(np.diff(history) <= 1e-12)
    np.testing.assert_allclose(result.sum(1), 1)


def test_diffusion_unknown_alignment_barrier_and_no_raw_mutation():
    raw = csr_matrix([[.1, .9, 0], [.1, 0, .9], [0, 0, 1.]])
    original = raw.toarray().copy()
    graph = csr_matrix([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
    result = anchored_diffusion(raw, graph, np.ones(3), top_k=1)
    assert np.all(result.data >= 0)
    np.testing.assert_allclose(result.toarray().sum(1), 1)
    np.testing.assert_array_equal(raw.toarray(), original)
    np.testing.assert_array_equal(result.toarray()[2], original[2])
    assert result.toarray()[0, 0] > .1  # discarded neighbor identity is unknown
    constant = csr_matrix([[.1, .9], [.1, .9]])
    np.testing.assert_allclose(anchored_diffusion(constant, graph[:2,:2], np.ones(2)).toarray(), constant.toarray())


def observation(index, native=5):
    return FieldObservation(index, index*11, np.array([[0.,0,2.]]), np.array([3]), np.zeros((1,3)),
        np.array([[0,0]]), np.zeros(1, bool), np.array([[2.]]), np.eye(4), np.eye(3), np.array([[3]]),
        np.array([native], np.uint64), np.ones(1), np.array([3]), np.empty(0, int),
        np.empty((0,2)), np.empty(0), False, '[]')


def test_replay_delta_hash_current_revision_not_final_geometry(tmp_path):
    writer = ReplayWriter(tmp_path, {'test': True})
    writer.append(observation(0), geometry(), [(0,5,[])])
    writer.append(observation(1, 8), geometry(1, (8,)), [(1,8,[5])])
    writer.close()
    rows = list(ReplayReader(tmp_path))
    assert rows[0][1].ids.tolist() == [5] and rows[1][1].ids.tolist() == [8]
    (tmp_path/'000000.npz').write_bytes(b'mutated')
    with pytest.raises(ValueError, match='hash'):
        list(ReplayReader(tmp_path))


def test_replay_rejects_missing_gt_and_stale_features(tmp_path):
    writer = ReplayWriter(tmp_path, {})
    with pytest.raises(ValueError, match='incomplete'):
        ReplayReader(tmp_path)
    from dataclasses import replace
    with pytest.raises(ValueError, match='stale'):
        replace(observation(0), feature_ids=np.array([3]), features=np.ones((1,2)), feature_weights=np.ones(1))


@pytest.mark.parametrize('config', [{'unknown_key': True}, {'stage':'not_real'}, {'max_modes': 10}, {'independent_views': 1}])
def test_field_config_rejects_unregistered_changes(config):
    with pytest.raises(ValueError):
        FieldConfig.from_mapping(config)


def backend_observations(count=4):
    from gmmapro.outdoor.field_backend import component_observations
    from gmmapro.outdoor.ellipsoid_instances import OnlineEllipsoidInstanceGraph
    reference=OnlineEllipsoidInstanceGraph()
    for i in range(count):
        p=np.array([[-.8,y,0] for y in [-.02,-.01,.01,.02]]+[[.8,y,0] for y in [-.02,-.01,.01,.02]])
        entities=np.array([3]*4+[7]*4);parents=np.full(8,5,np.uint64);weights=np.ones(8)
        events=[(0,5,[])] if i==0 else []
        reference.migrate_lineage_events(events)
        reference.update(i,component_observations(entities,parents,weights),occupied_component_ids=[5])
        pose=np.eye(4);pose[0,3]=i
        yield FieldObservation(i,i,p,entities,np.zeros((8,3)),np.column_stack((np.zeros(8,int),np.arange(8))),
            np.zeros(8,bool),np.full((1,8),2.),pose,np.eye(3),entities[None],parents,weights,reference.decode(parents),
            np.array([3,7]),np.eye(2),np.ones(2),True,'[]'),geometry(i),events


def test_backend_online_replay_checkpoint_and_vocabulary_invariance(tmp_path):
    from gmmapro.outdoor.field_backend import FieldBackend
    writer=ReplayWriter(tmp_path/'replay',{})
    live=FieldBackend();online=[]
    for obs,snap,events in backend_observations():
        writer.append(obs,snap,events)
        result,_=live.update(obs,snap,events);online.append(result)
    writer.close()
    replay=FieldBackend()
    for i,(obs,snap,events) in enumerate(ReplayReader(tmp_path/'replay')):
        decoded,_=replay.update(obs,snap,events)
        np.testing.assert_array_equal(decoded,online[i])
    p=np.array([[-.8,0,0],[.8,0,0]])
    before=replay.decode(p)[0].copy();map_hash=replay.snapshot.digest()
    a=replay.query_text(p,np.eye(2),[11,22],gradient=True)
    b=replay.query_text(p,np.eye(2)[::-1],[22,11],gradient=True)
    np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(before,replay.decode(p)[0])
    assert map_hash==replay.snapshot.digest()
    for j in range(3):
        d=np.zeros_like(p);d[:,j]=1e-6
        rp,ids=replay.probabilities(p+d);rm,_=replay.probabilities(p-d)
        r,ids,grad=replay.probabilities(p,return_gradient=True)
        np.testing.assert_allclose(grad[j].toarray(),(rp.toarray()-rm.toarray())/2e-6,atol=1e-6)
    replay.save(tmp_path/'checkpoint')
    restored=FieldBackend.load(tmp_path/'checkpoint')
    np.testing.assert_array_equal(restored.decode(p)[0],replay.decode(p)[0])
    np.testing.assert_allclose(restored.probabilities(p)[0].toarray(),replay.probabilities(p)[0].toarray())
    from gmmapro.outdoor.field_snapshot import QuerySnapshot
    query=QuerySnapshot.load(tmp_path/'checkpoint/field_query.npz')
    np.testing.assert_array_equal(query.decode(p)[0],replay.decode(p)[0])
    np.testing.assert_allclose(query.probabilities(p)[0].toarray(),replay.probabilities(p)[0].toarray(),atol=1e-6)
    np.testing.assert_array_equal(query.query_text(p,np.eye(2),[11,22])[0],a[0])
    with pytest.raises(RuntimeError,match='not a resumable'):query.update(None)


def test_diffusion_query_order_and_resume_independent(tmp_path):
    from gmmapro.outdoor.field_backend import FieldBackend
    b=FieldBackend(FieldConfig(stage='D'))
    for obs,snap,events in backend_observations(12):b.update(obs,snap,events)
    p=np.array([[-.8,0,0],[.8,0,0],[20,0,0]])
    whole=b.probabilities(p)[0].toarray()
    for i in range(3):np.testing.assert_allclose(b.probabilities(p[i:i+1])[0].toarray(),whole[i:i+1])
    b.save(tmp_path)
    np.testing.assert_allclose(FieldBackend.load(tmp_path).probabilities(p)[0].toarray(),whole)
    assert b.ledger.statistics()['active']>0


def test_view_receipts_bounded_and_saturated():
    from gmmapro.outdoor.field_backend import FieldBackend
    b=FieldBackend()
    for obs,snap,events in backend_observations(40):b.update(obs,snap,events)
    assert all(len(views)<=16 for m in b.ledger.modes.values() for views in m.committed_views.values())
    assert len(b.ledger.frame_modes)<=8
    assert not b.boundaries  # different IDs with identical color/depth are not a cannot-link proof


def test_backend_rejects_incorrect_native_reference_not_silently_relabel():
    from gmmapro.outdoor.field_backend import FieldBackend
    from dataclasses import replace
    obs,snap,events=next(backend_observations())
    with pytest.raises(ValueError,match='native label mismatch'):
        FieldBackend().update(replace(obs,native_labels=np.full(8,99)),snap,events)


def test_support_unknown_hole_and_ring_modes_share_identity():
    angles=np.arange(4)*np.pi/2
    means=np.column_stack((np.cos(angles),np.sin(angles),np.zeros(4)))
    cov=np.tile(np.eye(3)*.02,(4,1,1))
    q=np.tile([.001,.999],(4,1))
    value,_=local_decode(np.vstack((means,[[0,0,0]])),means,cov,q)
    assert np.all(value[:4,1]>.99) and value[-1,0]==pytest.approx(1.)


def test_surface_track_partition_names_preserve_distinct_tracks_and_unknown():
    from gmmapro.outdoor.field_observer import partition_surface_by_tracks
    core=np.array([1,1,1,1,2,2,0]);track=np.array([3,3,7,7,3,3,0])
    result=partition_surface_by_tracks(core,track)
    assert result[0]==result[1]==result[4]==result[5]
    assert result[2]==result[3]!=result[0]
    assert result[-1]==0
