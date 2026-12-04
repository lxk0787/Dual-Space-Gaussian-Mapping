import numpy as np
from gmmapro.real_capture.motion import match_vehicle


def test_motion_requires_observed_overlap_not_vehicle_class():
    left=np.zeros((10,20),bool);left[:,0:5]=True
    right=np.zeros_like(left);right[:,15:]=True
    points=np.array([[1.,3.],[2.,4.]])
    assert match_vehicle(points,[right],[2],2) is None
    assert match_vehicle(points,[right,left],[2,2],2)==1
    assert match_vehicle(points,[left],[7],2) is None
    assert match_vehicle([],[],[],2) is None
