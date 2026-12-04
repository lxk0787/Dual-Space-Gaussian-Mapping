import copy
import numpy as np
import pytest

from gmmapro.outdoor.sam3_frontend import fixed_point_grid, best_prompt_masks, mask_boxes, validate_sam3_manifest


def test_grid_is_deterministic_interior_xy_and_batch_shape():
    grid=fixed_point_grid(40,80,2,4)
    assert grid.shape==(8,1,2)
    np.testing.assert_equal(grid[:,0],[[10,10],[30,10],[50,10],[70,10],[10,30],[30,30],[50,30],[70,30]])
    with pytest.raises(ValueError): fixed_point_grid(0,80,2,4)


def test_per_prompt_multimask_ties_and_single_prompt():
    m=np.zeros((2,3,4,5)); m[0,1,1:3,2:4]=1; m[1,0,0,0]=1
    selected,scores=best_prompt_masks(m,[[.3,.9,.9],[1.1,.1,.2]],4,5)
    assert scores.tolist()==pytest.approx([.9,1.])
    np.testing.assert_equal(mask_boxes(selected),[[2,1,4,3],[0,0,1,1]])
    one,score=best_prompt_masks(m[0],[.3,.9,.9],4,5)
    np.testing.assert_equal(one,selected[:1])
    with pytest.raises(ValueError): best_prompt_masks(m,[[float('nan')]*3]*2,4,5)


def test_strict_manifest_no_gt_no_vocabulary_no_partial_full_result():
    cfg=dict(schema='outdoor_sam3_proposals_v1',seed=0,upstream_commit='pin',
             prompt_strategy='fixed_uniform_point_grid_no_text_no_gt',checkpoint_sha256='sha')
    m=dict(schema=cfg['schema'],seed=0,upstream_commit='pin',prompt_strategy=cfg['prompt_strategy'],
           gt_used=False,semantic_labels_used=False,config=cfg,checkpoint=dict(sha256='sha'),
           status='complete',failures=[],selected_frames=[0,11],frames=[dict(frame_id=0),dict(frame_id=11)])
    validate_sam3_manifest(m,cfg,[0,11])
    for key,value in [('gt_used',True),('semantic_labels_used',True),('upstream_commit','other'),
                      ('status','failed'),('status','smoke_complete')]:
        changed=copy.deepcopy(m);changed[key]=value
        with pytest.raises(ValueError): validate_sam3_manifest(changed,cfg,[0,11])
    with pytest.raises(ValueError): validate_sam3_manifest(m,cfg,[0])
    m['status']='smoke_complete'
    validate_sam3_manifest(m,cfg,[0,11],smoke=True)
