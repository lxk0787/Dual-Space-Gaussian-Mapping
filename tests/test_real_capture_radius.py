import numpy as np
import pytest
from gmmapro.real_capture.refined_navigation import sphere_body
from gmmapro.real_capture.ground_surface import SphereIndexedCollision


def test_radius_is_explicit_validated_and_changes_complete_swept_body():
    small,large=sphere_body(.13),sphere_body(.19)
    np.testing.assert_array_equal(small.axes,[.13]*3);assert small.reach==.13 and large.reach==.19
    for value in [-.1,0,np.nan,np.inf]:
        with pytest.raises(ValueError):sphere_body(value)
    means=np.array([[-.26,0,0],[.26,0,0]])
    shapes=np.tile(np.eye(3)*.1**2,(2,1,1));q=np.r_[np.zeros(3),[0,0,0,1]]
    assert SphereIndexedCollision(small,means,shapes)(q)
    assert not SphereIndexedCollision(large,means,shapes)(q)
    # The map supports did NOT change with the robot size.
    np.testing.assert_array_equal(shapes,np.tile(np.eye(3)*.1**2,(2,1,1)))
