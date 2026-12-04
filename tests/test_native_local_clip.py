import numpy as np
import torch
import pytest
from gmmapro.outdoor.native_local_clip import scalar_local_prediction
from gmmapro.outdoor.native_local_clip import sliding_boxes


def test_scalar_projection_deterministic_and_aligned():
    feature=torch.tensor([[[[1.,0.]],[[0.,1.]]]])
    text=torch.eye(2)
    ids,confidence,gap=scalar_local_prediction(feature,text,(3,6))
    assert ids.shape==confidence.shape==gap.shape==(3,6)
    assert np.all(ids[:,:2]==0) and np.all(ids[:,-2:]==1)
    assert np.all((confidence>=0)&(confidence<=1)) and np.all(gap>=0)
    for a,b in zip((ids,confidence,gap),scalar_local_prediction(feature,text,(3,6))): np.testing.assert_array_equal(a,b)
    # Cosine invariance prevents feature norms becoming evidence confidence.
    for a,b in zip((ids,confidence,gap),scalar_local_prediction(feature*3,text*4,(3,6))):np.testing.assert_allclose(a,b)


def test_scalar_projection_rejects_dimension_mismatch():
    with pytest.raises(ValueError,match='align'):
        scalar_local_prediction(torch.ones(1,3,2,2),torch.eye(2),(3,6))


@pytest.mark.parametrize('shape',[(370,1226),(17,45),(224,224),(448,449)])
def test_sliding_covers_every_pixel_without_crop_escape(shape):
    boxes=sliding_boxes(*shape);counts=np.zeros(shape,int)
    for y1,y2,x1,x2 in boxes:
        assert 0<=y1<y2<=shape[0] and 0<=x1<x2<=shape[1]
        counts[y1:y2,x1:x2]+=1
    assert counts.min()>0 and boxes==sliding_boxes(*shape)


def test_sliding_refuses_gaps():
    with pytest.raises(ValueError):sliding_boxes(300,500,stride=300)


def test_batched_sliding_preserves_uniform_colour_and_original_dimensions():
    from types import SimpleNamespace
    from gmmapro.outdoor.native_local_clip import NativeNACLIPLocalEncoder
    p=object.__new__(NativeNACLIPLocalEncoder)
    p.device='cpu';p.sliding=True;p.text=torch.eye(3)
    p.encoder=SimpleNamespace(encode_image_to_feat_map=lambda x:torch.nn.functional.adaptive_avg_pool2d(x,(14,14)))
    rgb=np.zeros((137,513,3),np.uint8);rgb[:,:,2]=255
    classes,confidence,gap=p.predict_local_classes(rgb)
    assert classes.shape==(137,513) and np.all(classes==2)
    assert np.all(confidence>.99) and np.all(gap>99)


def test_joint_forward_preserves_scalar_logits_and_uses_one_encoder_pass():
    from types import SimpleNamespace
    from gmmapro.outdoor.native_local_clip import NativeNACLIPLocalEncoder
    p=object.__new__(NativeNACLIPLocalEncoder)
    p.device='cpu';p.sliding=True;p.text=torch.eye(3)
    calls=[]
    def encode(x):
        calls.append(len(x))
        return torch.nn.functional.adaptive_avg_pool2d(x,(14,14))
    p.encoder=SimpleNamespace(encode_image_to_feat_map=encode)
    rgb=np.zeros((250,470,3),np.uint8);rgb[:,:,0]=255
    masks=np.zeros((3,250,470),bool);masks[0,:,0]=True;masks[2,:,400:]=True
    expected=p.predict_local_classes(rgb);baseline_calls=list(calls);calls.clear()
    scalar,vectors,retained=p.encode_joint(rgb,masks)
    assert calls==baseline_calls
    for a,b in zip(expected,scalar):np.testing.assert_array_equal(a,b)
    assert retained.tolist()==[0,2]
    torch.testing.assert_close(vectors,torch.tensor([[1.,0,0],[1.,0,0]]))
    scalar2,vectors2,retained2=p.encode_joint(rgb,masks[[2,1,0]])
    torch.testing.assert_close(vectors2,vectors.flip(0))
    assert retained2.tolist()==[0,2]
    with pytest.raises(ValueError,match='boolean'):
        p.encode_joint(rgb,masks.astype(float))
    with pytest.raises(ValueError,match='aligned'):
        p.encode_joint(rgb,masks[:,:2])
    _,empty,ids=p.encode_joint(rgb,np.zeros((0,250,470),bool))
    assert empty.shape==(0,3) and ids.size==0
