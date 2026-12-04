import numpy as np
import pytest
import torch

from gmmapro.outdoor.san_frontend import semantic_scores_to_prediction, pool_query_features


def test_san_scores_keep_official_argmax_and_valid_bounded_confidence():
    scores=torch.tensor([[[2.,0.,1.]],[[3.,0.,1.]]])
    prediction=semantic_scores_to_prediction(scores,[71,70])
    np.testing.assert_array_equal(prediction.labels,[[70,0,71]])
    np.testing.assert_allclose(prediction.confidence,[[.6,0,.5]])
    for invalid in (scores-1,scores*float('nan')):
        with pytest.raises(ValueError):semantic_scores_to_prediction(invalid,[71,70])
    with pytest.raises(ValueError):semantic_scores_to_prediction(scores,[70,70])


def test_san_readout_is_object_only_and_support_weighted():
    masks=torch.tensor([[[20.,-20.]], [[-20.,20.]]])
    emb=torch.eye(2);fg=torch.ones(2)
    proposals=torch.tensor([[[1.,0.]],[[0.,1.]],[[0.,0.]]])
    vec,keep=pool_query_features(masks,emb,fg,proposals,(1,2),(1,2))
    np.testing.assert_array_equal(keep,[0,1]);torch.testing.assert_close(vec,emb,atol=1e-7,rtol=0)
    duplicate,_=pool_query_features(masks.repeat_interleave(2,dim=0),emb.repeat_interleave(2,dim=0),fg.repeat_interleave(2),proposals,(1,2),(1,2))
    torch.testing.assert_close(vec,duplicate)
    permuted,_=pool_query_features(masks.flip(0),emb.flip(0),fg,proposals,(1,2),(1,2))
    torch.testing.assert_close(vec,permuted)


def test_san_padding_does_not_inject_language_into_outside_image():
    masks=torch.tensor([[[20.,-20.]], [[-20.,20.]]]);emb=torch.eye(2)
    result,_=pool_query_features(masks,emb,torch.ones(2),torch.ones((1,1,1)),(1,1),(1,2))
    torch.testing.assert_close(result,emb[:1],atol=1e-7,rtol=0)
    empty,idx=pool_query_features(masks,emb,torch.ones(2),torch.empty((0,1,1)),(1,1),(1,2))
    assert empty.shape==(0,2) and len(idx)==0


def test_unified_san_is_one_policy_not_a_per_scene_model_selection():
    from gmmapro.outdoor import load_extended_benchmark_json
    from gmmapro.outdoor.unified_candidate import ROOT,BASES,resolve_policy
    base=load_extended_benchmark_json(ROOT/'configs/benchmark'/BASES['U9'])
    scope=dict(max_depth_m=80.,evaluation='test',start=0,end=2,step=1)
    for dataset,names,ids in [('kitti360',['road','car'],[7,26]),('semantickitti',['trunk','vegetation'],[71,70]),('tartanground',['foliage','tree'],[1,2])]:
        resolved=resolve_policy(base,names,ids,scope,dataset,'U9')
        assert resolved['input']['semantic_source']=='san'
        assert resolved['segmentation']['san']==base['segmentation']['san']
        assert resolved['gmmap'].get('local_surface_publication','legacy_persistence')=='legacy_persistence'
