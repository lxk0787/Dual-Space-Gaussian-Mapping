from dataclasses import replace
import numpy as np
import pytest
from gmmapro.core.observed_surface import ObservedSupportConfig,ObservedSurfaceBank,FiniteSurfaceQuery
from gmmapro.core.packed_receipts import PackedReceipts
from gmmapro.core.ownership_semantics import residual_semantic_competition


def test_cell_first_finds_valid_patch_hidden_by_foreign_neighbors():
    config=ObservedSupportConfig(cell_m=1.,radius_m=1.,neighbors=2,require_observed_cell=True)
    means=np.array([[.9,.5,.5],[-.01,.5,.5],[-.02,.5,.5]])
    covariance=np.tile(np.diag([.1,.1,0]),(3,1,1));point=[[.01,.5,.5]]
    old=FiniteSurfaceQuery([7,8,8],means,covariance,config)
    new=FiniteSurfaceQuery([7,8,8],means,covariance,replace(config,candidate_policy='observed_cell_knn'))
    assert old.decode(point)[0].tolist()==[0]
    assert new.decode(point)[0].tolist()==[7]
    assert new.decode([[1.01,.5,.5]])[0].tolist()==[0]


def test_cell_candidates_match_exhaustive_cell_first_reference():
    rng=np.random.default_rng(9)
    cfg=ObservedSupportConfig(cell_m=.5,radius_m=.7,neighbors=3,require_observed_cell=True,candidate_policy='observed_cell_knn')
    means=rng.uniform(-1,1,(100,3));entities=rng.integers(1,9,100)
    q=FiniteSurfaceQuery(entities,means,np.tile(np.eye(3)*.05,(100,1,1)),cfg)
    points=rng.uniform(-1,1,(200,3));rows,ids,distance=q._cell_candidates(points)
    for row,point in enumerate(points):
        good=np.flatnonzero(np.all(np.floor(point/.5)==q.observed_cells,axis=1))
        d=np.linalg.norm(point-means[good],axis=1)
        order=np.lexsort((good,entities[good],d))[:3]
        np.testing.assert_array_equal(ids[rows==row],good[order][d[order]<.7])
    assert not len(q.decode(np.empty((0,3)))[0])


def test_packed_receipts_exact_with_asymmetric_moments_and_resume(tmp_path):
    packet=(1.2,np.arange(3.)+.3,np.arange(9.).reshape(3,3)*.7,7)
    store=PackedReceipts(block_size=2)
    for n in range(5):store[(n,0,0,0)]=packet
    store[(1,0,0,0)]=(3.,packet[1]*2,packet[2]*2,9)
    detached=store[(0,0,0,0)];detached[1][:]=0
    np.testing.assert_array_equal(store[(0,0,0,0)][1],packet[1])
    del store[(2,0,0,0)];store[(8,0,0,0)]=packet
    store.save(tmp_path/'receipts.npz');new=PackedReceipts.load(tmp_path/'receipts.npz')
    assert set(store)==set(new)
    for key in store:
        for a,b in zip(store[key],new[key]):np.testing.assert_array_equal(a,b)


def test_packed_bank_has_exact_every_frame_moments_and_lineage():
    cfg=ObservedSupportConfig(require_observed_cell=True)
    old=ObservedSurfaceBank(cfg);new=ObservedSurfaceBank(replace(cfg,receipt_storage='packed'))
    rng=np.random.default_rng(1)
    for frame in range(10):
        xyz=rng.uniform(-2,2,(100,3))+[12000.,-17000,50.]
        ids=rng.choice([0,7,8,2**40+1],100);weights=rng.uniform(0,1,100)
        for bank in (old,new):bank.update(frame,xyz,ids,weights=weights)
        assert set(old.cells)==set(new.cells)
        for key in old.cells:
            for a,b in zip(old.cells[key],new.cells[key]):np.testing.assert_array_equal(a,b)
    for mapping in ({7:9,8:9},{},{7:5}):
        a,b=old.resolve(mapping),new.resolve(mapping)
        for attr in ('entities','means','covariances','views'):np.testing.assert_array_equal(getattr(a,attr),getattr(b,attr))
    with pytest.raises(ValueError,match='free'):new.update(10,xyz,ids,is_free=np.ones(len(ids)))


def test_semantic_guard_keeps_objects_and_full_open_vocabulary():
    result,confidence,audit=residual_semantic_competition(
        [2**40,2**40,9,0],[1,1,1,1],[.2,.2,.9,.2],[7,0,0,0],
        [2**40,9],[[0,1],[0,1]],[[1,0],[0,1]],[1,999])
    assert result.tolist()==[1,999,1,1]
    assert audit['protected_instance_points']==1 and audit['changed_points']==1
    assert confidence.tolist()==[.2,.2,.9,.2]


def test_receipt_restore_continues_causally_without_double_count(tmp_path):
    cfg=ObservedSupportConfig(receipt_storage='packed')
    live=ObservedSurfaceBank(cfg)
    points=np.array([[.1,.1,.1],[.2,.1,.1],[.1,.2,.1]])
    for frame in (0,1):live.update(frame,points,np.array([7,7,7]))
    live.cells.save(tmp_path/'state.npz')
    resumed=ObservedSurfaceBank(cfg);resumed.cells=PackedReceipts.load(tmp_path/'state.npz');resumed.latest=live.latest
    with pytest.raises(ValueError,match='causal'):resumed.update(1,points,np.array([7,7,7]))
    for bank in (live,resumed):bank.update(2,points+.01,np.array([7,7,7]))
    for key in live.cells:
        for a,b in zip(live.cells[key],resumed.cells[key]):np.testing.assert_array_equal(a,b)


def test_semantic_empty_zero_features_ties_and_permutation():
    args=([2,3,4],[9,9,9],[0.,0.,0.],[0,0,0])
    a=residual_semantic_competition(*args,[2,3],[[0,0],[1,0]],[[1,0],[1,0]],[7,5])[0]
    b=residual_semantic_competition(*args,[3,2],[[1,0],[0,0]],[[1,0],[1,0]],[5,7])[0]
    assert a.tolist()==[9,5,9];np.testing.assert_array_equal(a,b)
    out=residual_semantic_competition([],[],[],[],[],np.empty((0,2)),[[1,0]],[7])
    assert out[2]['changed_points']==0
