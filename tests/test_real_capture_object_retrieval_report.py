import numpy as np
from gmmapro.real_capture.object_retrieval_report import frame_rows


def test_projection_only_renders_support_really_observed_in_this_frame():
    geometry=dict(view_indptr=np.array([0,2,4,6]),view_frame_ids=np.array([1,2,2,3,4,5]))
    np.testing.assert_array_equal(frame_rows(geometry,2),[0,1])
    np.testing.assert_array_equal(frame_rows(geometry,5),[2])
    assert len(frame_rows(geometry,99))==0


def test_empty_observed_support_cannot_be_replaced_by_nearby_geometry():
    assert len(frame_rows(dict(view_indptr=np.array([0]),view_frame_ids=np.array([],int)),1))==0
