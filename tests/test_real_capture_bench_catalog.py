import numpy as np
import pytest
from gmmapro.real_capture.bench_catalog import depth_neighbor_consistency,depth_band_stats,group_vantage_tasks


def test_depth_diagnostic_does_not_smooth_across_slats_or_fill_holes():
    d=np.ones((7,8))*3.;d[:,4:]=8.;d[3,2]=0
    original=d.copy();m=depth_neighbor_consistency(d)
    assert m[2,2] and m[2,6] and not m[3,2]
    np.testing.assert_array_equal(d,original)


def test_histogram_preserves_bad_far_depth_in_denominator():
    r=depth_band_stats([3.,3.1,8.,11.9],[1,1,0,0],[1,1,0,0],[.8,.7,.01,.02])
    assert sum(r['points'])==4 and sum(r['support2'])==2 and sum(r['occupied'])==2
    with pytest.raises(ValueError):depth_band_stats([3.],[True,False],[True],[.9])


def test_vantage_grouping_never_averages_goals_or_merges_object_ids():
    c=[dict(rank=1,object_id=7,views=[dict(body_position=[1.,2.,0.],frame=dict(source_frame_id=10))]),
       dict(rank=2,object_id=8,views=[dict(body_position=[1.1,2.,0.],frame=dict(source_frame_id=11))]),
       dict(rank=3,object_id=9,views=[dict(body_position=[1.,2.,1.],frame=dict(source_frame_id=12))]),
       dict(rank=4,object_id=10,views=[])]
    g=group_vantage_tasks(c,[0,0,0]);assert len(g)==2
    assert g[0]['goal']==[1.,2.,0.] and g[0]['member_object_ids']==[7,8]
    assert g[1]['member_object_ids']==[9] and c[1]['object_id']==8
