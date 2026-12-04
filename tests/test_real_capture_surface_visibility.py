import numpy as np
from gmmapro.real_capture.surface_visibility import classify_surface_points


def test_out_of_view_unknown_and_occluded_are_never_called_free():
    K=np.array([[50,0,32],[0,50,32],[0,0,1.]])
    point=np.array([[0.,0.,2.],[10,0,2.],[0,0,-2.]])
    assert classify_surface_points(point,np.full((64,64),2.),K,np.eye(4)).tolist()==[3,0,0]
    assert classify_surface_points(point[:1],np.zeros((64,64)),K,np.eye(4)).tolist()==[1]
    assert classify_surface_points(point[:1],np.ones((64,64)),K,np.eye(4)).tolist()==[2]
    assert classify_surface_points(point[:1],np.full((64,64),4.),K,np.eye(4)).tolist()==[4]
