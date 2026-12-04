import cv2
import numpy as np
import pytest
from gmmapro.outdoor.esam_input_contract import EsamInputAdapter, TRACE_INPUT_SIZES


@pytest.mark.parametrize("digest,size",list(TRACE_INPUT_SIZES.items()))
def test_trace_coordinates_are_restored_without_changing_original_rgb(digest,size):
    adapter=EsamInputAdapter(digest,"traced-canonical")
    rgb=np.arange(370*1226*3,dtype=np.uint8).reshape(370,1226,3)
    before=rgb.copy();prepared=adapter.prepare(rgb)
    assert prepared.shape==(*size,3) and np.array_equal(rgb,before)
    masks=np.zeros((1,*size),bool);masks[0,size[0]//2:,size[1]//2:]=True
    boxes=np.asarray([[size[1]/2,size[0]/2,size[1],size[0]]],np.float32)
    restored,scaled=adapter.restore(masks,boxes,rgb.shape[:2])
    assert np.array_equal(restored[0],cv2.resize(masks[0].astype(np.uint8),(1226,370),interpolation=cv2.INTER_NEAREST)>0)
    np.testing.assert_allclose(scaled,[[613,185,1226,370]])
    assert not adapter.manifest()["geometry_depth_intrinsics_pose_changed"]


def test_native_policy_is_identity_and_unknown_trace_cannot_guess_a_size():
    a=EsamInputAdapter("unknown","native");rgb=np.zeros((3,4,3),np.uint8)
    assert a.prepare(rgb) is rgb
    masks=np.zeros((0,3,4),bool);boxes=np.empty((0,4),np.float32)
    assert a.restore(masks,boxes,(3,4))[0] is masks
    with pytest.raises(ValueError):EsamInputAdapter("unknown","traced-canonical")
