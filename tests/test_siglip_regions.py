import numpy as np
import pytest
from gmmapro.outdoor.siglip_regions import region_crops


def test_region_crop_preserves_last_pixel_and_does_not_modify_input():
    rgb=np.arange(4*5*3,dtype=np.uint8).reshape(4,5,3)
    before=rgb.copy();masks=np.zeros((3,4,5),bool)
    masks[0,3,4]=True;masks[2,1,1]=True;masks[2,3,3]=True
    crops,ids=region_crops(rgb,masks)
    assert ids.tolist()==[0,2]
    assert np.asarray(crops[0]).shape==(1,1,3)
    np.testing.assert_array_equal(np.asarray(crops[0])[0,0],rgb[3,4])
    assert (np.asarray(crops[1])[1,1]==int(255*.45)).all()
    np.testing.assert_array_equal(rgb,before)
    with pytest.raises(ValueError,match='boolean'):region_crops(rgb,masks.astype(int))
