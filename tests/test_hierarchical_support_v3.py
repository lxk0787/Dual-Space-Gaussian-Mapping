from dataclasses import replace
import numpy as np
import pytest
from gmmapro.core.packed_receipts import PackedReceipts,ByteKeyPackedReceipts
from gmmapro.core.observed_surface import ObservedSurfaceBank,ObservedSupportConfig
from gmmapro.outdoor.object_language_bank import TrackLanguageObservation as Observation
from gmmapro.outdoor.view_split_language import ViewSplitLanguageBank,consensus_veto


def test_byte_keys_exact_boundaries_and_wire_interoperability(tmp_path):
    a=ByteKeyPackedReceipts(block_size=2)
    keys=[(2**40+4,-2**63,2**63-1,0),(7,-2,0,9),(1,0,-9,2)]
    packet=(.1,np.arange(3.),np.arange(9.).reshape(3,3),2)
    for key in keys:a[key]=packet
    assert sorted(a)==sorted(keys);assert all(type(k) is bytes and len(k)==32 for k in a.rows)
    for bad in [(1,2,3,2**63),(1,2,3,.5),(1,2,3)]:
        with pytest.raises(ValueError):a[bad]=packet
    assert len(a)==3
    del a[keys[1]];assert keys[1] not in a;a[keys[1]]=packet
    a.save(tmp_path/'byte.npz')
    b=PackedReceipts.load(tmp_path/'byte.npz');b.save(tmp_path/'tuple.npz')
    c=ByteKeyPackedReceipts.load(tmp_path/'tuple.npz')
    assert sorted(a)==sorted(b)==sorted(c)
    for k in a:
        for x,y in zip(a[k],c[k]):np.testing.assert_array_equal(x,y)


def test_byte_storage_exact_updates_resolution_and_free_rejection():
    cfg=ObservedSupportConfig(receipt_storage='packed')
    a=ObservedSurfaceBank(cfg);b=ObservedSurfaceBank(replace(cfg,receipt_storage='packed_keys'))
    rng=np.random.default_rng(42)
    for f in range(5):
        xyz=rng.normal(size=(120,3))+[1000.,-1500.,20.];ids=np.full(120,2**40+1);weights=rng.random(120)
        for bank in (a,b):bank.update(f,xyz,ids,weights=weights)
    for k in a.cells:
        for x,y in zip(a.cells[k],b.cells[k]):np.testing.assert_array_equal(x,y)
    for resolver in ({2**40+1:7},{}, {2**40+1:2**40+2}):
        q0,q1=a.resolve(resolver),b.resolve(resolver)
        for field in ('entities','means','covariances','views'):np.testing.assert_array_equal(getattr(q0,field),getattr(q1,field))
    with pytest.raises(ValueError,match='free'):b.update(6,xyz,ids,is_free=np.ones(120))


def test_pose_duplicate_veto_retraction_and_new_vocabulary():
    bank=ViewSplitLanguageBank();pose=np.eye(4)
    bank.update(0,pose,[Observation(7,np.array([1.,0.]))])
    assert bank.update(1,pose,[Observation(7,np.array([1.,0.]))])['rejected_same_pose']==1
    assert len(bank.query_arrays()[0])==0
    moved=pose.copy();moved[0,3]=.2
    bank.update(2,moved,[Observation(7,np.array([0.,1.]))])
    ids,features,_=bank.query_arrays()
    # Disagreeing views veto even a strong aggregate candidate.
    labels,audit=consensus_veto([7],[42],[99],ids,features,[[1,0],[0,1]],[42,99])
    assert labels.tolist()==[42] and audit['accepted_changes']==0
    bank.retract_latest();assert len(bank.query_arrays()[0])==0
    bank.update(3,moved,[Observation(7,np.array([1.,0.]))])
    ids,features,_=bank.query_arrays()
    labels,_=consensus_veto([7],[99],[42],ids,features,[[1,0],[0,1]],[42,99])
    assert labels.tolist()==[42]
    # Arbitrary new text queries use the same object-level prototypes.
    labels,_=consensus_veto([7],[999],[123],ids,features,[[0,1],[1,0]],[999,123])
    assert labels.tolist()==[123]
    with pytest.raises(ValueError,match='causal'):bank.update(3,moved,[])
    with pytest.raises(ValueError,match='free'):bank.update(4,moved,[],is_free=True)


def test_consensus_empty_missing_ties_and_unchanged_points():
    features=np.array([[[1.,0.]],[[1.,0.]]])
    out,audit=consensus_veto([7,8,7],[1,1,99],[99,99,99],[7],features,[[1,0],[1,0],[0,1]],[99,3,1])
    assert out.tolist()==[1,1,99]  # tie selects lower label3, not proposed99
    empty,_=consensus_veto([],[],[],[],np.empty((2,0,2)),[[1,0]],[1])
    assert not len(empty)
    missing,_=consensus_veto([7],[1],[2],[],np.empty((2,0,2)),[[1,0],[0,1]],[1,2])
    assert missing.tolist()==[1]


def test_invalid_feature_batch_is_atomic():
    bank=ViewSplitLanguageBank()
    with pytest.raises(ValueError,match='dimensions'):
        bank.update(0,np.eye(4),[Observation(1,np.ones(3)),Observation(2,np.ones(4))])
    assert bank.latest==-1 and not bank.routing
    assert all(not b.records() for b in bank.banks)
