import numpy as np
import pytest
from gmmapro.outdoor.snapshot_delta import apply_snapshot_delta
from gmmapro.outdoor.field_support import GeometrySnapshot


def test_vectorized_delta_matches_dictionary_random_updates_and_removals():
    rng=np.random.default_rng(9);rows={};previous=None
    for frame in range(30):
        ids=rng.choice(150,30,replace=True).astype(np.uint64)+np.uint64(2**63+1)
        removed=rng.choice(150,20,replace=False).astype(np.uint64)+np.uint64(2**63+1)
        means=rng.normal(size=(len(ids),3));a=rng.normal(size=(len(ids),3,3));cov=a@a.transpose(0,2,1)
        for cid in removed:rows.pop(int(cid),None)
        for cid,mean,c in zip(ids,means,cov):rows[int(cid)]=dict(component_id=int(cid),mean=mean,covariance=c,is_free=False)
        reference=GeometrySnapshot.from_records(rows.values(),frame)
        before=previous.digest() if previous is not None else None
        result=apply_snapshot_delta(previous,frame,removed,ids,means,cov)
        assert result.digest()==reference.digest()
        if before:assert previous.digest()==before
        previous=result


def test_empty_append_and_remove_then_replace_same_id():
    s=apply_snapshot_delta(None,0,[],[],[],[])
    assert not len(s.ids)
    s=apply_snapshot_delta(s,1,[],[4,9],[[1,2,3],[4,5,6]],[np.eye(3)]*2)
    s=apply_snapshot_delta(s,2,[4,9],[9],[[7,8,9]],[np.eye(3)*2])
    assert s.ids.tolist()==[9] and s.means.tolist()==[[7.,8.,9.]]
    assert not s.means.flags.writeable
    with pytest.raises(ValueError,match='positive'):
        apply_snapshot_delta(s,3,[],[-1],[[0,0,0]],[np.eye(3)])


def test_replay_engines_have_identical_geometry_and_observations(tmp_path):
    from test_outdoor_field import backend_observations
    from gmmapro.outdoor.field_replay import ReplayWriter,ReplayReader
    writer=ReplayWriter(tmp_path,{})
    for obs,snapshot,events in backend_observations():writer.append(obs,snapshot,events)
    writer.close()
    a=list(ReplayReader(tmp_path));b=list(ReplayReader(tmp_path,snapshot_engine='dictionary'))
    for (oa,sa,ea),(ob,sb,eb) in zip(a,b):
        assert sa.digest()==sb.digest() and ea==eb
        np.testing.assert_array_equal(oa.points,ob.points)
        np.testing.assert_array_equal(oa.native_labels,ob.native_labels)
