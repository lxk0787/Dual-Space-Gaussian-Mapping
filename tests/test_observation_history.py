import copy
import numpy as np
import pytest
from gmmapro.outdoor.field_evidence import FieldConfig
from gmmapro.outdoor.field_support import GeometrySnapshot
from gmmapro.outdoor.observation_history import migrate_observed_patches


def scalar_reference(history,lineage,snapshot,regularizer,sigma):
    redirect={}
    for op,target,sources in lineage:
        if op in (1,'fuse','Fuse'):redirect.update({int(s):int(target) for s in sources if int(s)!=int(target)})
    result=[]
    for frame in history:
        kept=[]
        for old in frame['patches']:
            parent=old['parent'];seen=set()
            while parent in redirect:
                if parent in seen:raise ValueError('cyclic native lineage')
                seen.add(parent);parent=redirect[parent]
            col=np.searchsorted(snapshot.ids,parent)
            if col==len(snapshot.ids) or int(snapshot.ids[col])!=parent:continue
            delta=old['mean']-snapshot.means[col]
            cov=snapshot.covariances[col]+np.eye(3)*regularizer
            if float(delta@np.linalg.solve(cov,delta))>sigma**2:continue
            kept.append(dict(old,parent=parent))
        result.append(dict(frame,patches=kept))
    return result


def test_batch_migration_matches_scalar_support_fusion_and_removal():
    rng=np.random.default_rng(41);c=FieldConfig(stage='R',observation_consistency=True)
    ids=np.arange(1,40,dtype=np.uint64)+np.uint64(2**63)
    means=rng.normal(size=(len(ids),3));a=rng.normal(size=(len(ids),3,3))
    cov=a@a.transpose(0,2,1)+np.eye(3)*.01
    snapshot=GeometrySnapshot(4,ids,means,cov)
    history=[dict(index=f,pose=np.eye(4),patches=[dict(parent=int(rng.choice(ids)),entity=i,
        mean=rng.normal(size=3)*3,covariance=np.eye(3)) for i in range(200)]) for f in range(4)]
    # Make one local mean exactly touch the scalar 3-sigma threshold.
    snapshot=GeometrySnapshot(4,ids,means,np.tile(np.eye(3),(len(ids),1,1)))
    history[0]['patches'][0]['parent']=int(ids[5])
    history[0]['patches'][0]['mean']=means[5]+[3*np.sqrt(1+c.covariance_regularizer),0,0]
    lineage=[(1,int(ids[3]),[int(ids[2])]),(1,int(ids[8]),[int(ids[3])]),(2,0,[int(ids[10])])]
    keep=snapshot.ids!=ids[10]
    snapshot=GeometrySnapshot(4,snapshot.ids[keep],snapshot.means[keep],snapshot.covariances[keep])
    reference=scalar_reference(copy.deepcopy(history),lineage,snapshot,c.covariance_regularizer,c.support_sigma)
    actual=migrate_observed_patches(history,lineage,snapshot,c.covariance_regularizer,c.support_sigma)
    for a,b in zip(reference,actual):
        assert [p['entity'] for p in a['patches']]==[p['entity'] for p in b['patches']]
        assert [p['parent'] for p in a['patches']]==[p['parent'] for p in b['patches']]
    assert history[0]['patches'][0]['parent']==int(ids[5])
    assert migrate_observed_patches(history,[],snapshot,c.covariance_regularizer,c.support_sigma) is history


def test_cycle_and_empty_snapshot():
    history=[dict(index=0,patches=[dict(parent=1,mean=np.zeros(3))])]
    snapshot=GeometrySnapshot(1,[],[],[])
    assert migrate_observed_patches(history,[(2,0,[1])],snapshot,1e-5,3.)[0]['patches']==[]
    with pytest.raises(ValueError,match='cyclic'):
        migrate_observed_patches(history,[(1,2,[1]),(1,1,[2])],snapshot,1e-5,3.)
