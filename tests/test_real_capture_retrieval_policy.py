import numpy as np
from gmmapro.real_capture.tasks import retrieval_eligibility


def test_active_geometry_filter_preserves_archived_policy():
    def support(obj):
        n={1:0,2:2,3:0}[obj]
        return np.zeros((n,3)),np.zeros((n,3,3)),np.ones(n)
    support.spatial={1:{'center':[0,0,0]}}
    ids=np.array([1,2,3])
    archive,counts=retrieval_eligibility(ids,support)
    main,_=retrieval_eligibility(ids,support,require_support=True)
    assert archive.tolist()==[True,True,False]
    assert main.tolist()==[False,True,False]
    assert counts.tolist()==[0,2,0]
