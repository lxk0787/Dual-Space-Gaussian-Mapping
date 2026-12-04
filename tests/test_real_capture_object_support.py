import numpy as np
import pytest
from gmmapro.real_capture.object_support import (WholePartConfig, WholePartEvidence,
    whole_object_choice, ObservedNativeSupport, lift_mask)


def test_nested_masks_create_relation_not_identity_merge_or_semantic_label():
    masks=np.zeros((2,16,16),bool);masks[0,6:9,6:9]=True;masks[1,3:13,3:13]=True
    hierarchy=WholePartEvidence()
    for i in range(4):
        hierarchy.observe(i,np.packbits(masks.reshape(2,-1),axis=1),masks.shape,
            [dict(entity_id=1,track_id=139),dict(entity_id=2,track_id=128)],[i*.5,0,0])
    relations=hierarchy.relations();assert len(relations)==1
    r=relations[0];assert r['child']==139 and r['parent']==128 and r['agreement']==1
    ranked=[dict(object_id=139,cosine=.396),dict(object_id=128,cosine=.394)]
    choice=whole_object_choice(ranked,relations)
    assert choice['selected_id']==128 and choice['selected_cosine']==.394 and not choice['identities_merged']
    assert ranked[0]['object_id']==139
    assert whole_object_choice(ranked,relations,scope='part')['selected_id']==139
    assert whole_object_choice([ranked[0],dict(object_id=128,cosine=.2)],relations)['selected_id']==139


def test_one_view_bin_or_one_frame_does_not_create_semantic_whole_object():
    masks=np.zeros((2,16,16),bool);masks[0,6:9,6:9]=1;masks[1,3:13,3:13]=1
    h=WholePartEvidence()
    for i in range(4):h.observe(i,np.packbits(masks.reshape(2,-1),axis=1),masks.shape,
            [dict(entity_id=1,track_id=2),dict(entity_id=2,track_id=3)],[0,0,0])
    assert h.relations()==[] and not h.relations(include_rejected=True)[0]['accepted']
    with pytest.raises(ValueError):h.observe(3,np.packbits(masks.reshape(2,-1),axis=1),masks.shape,[],[0,0,0])


def test_partial_parent_view_is_unknown_not_false_negative_but_cannot_hide_all_bad_views():
    h=WholePartEvidence(WholePartConfig(visibility_conditioned=True))
    for i in range(5):
        masks=np.zeros((2,16,16),bool);masks[0,6:9,6:9]=1
        if i<3:masks[1,3:13,3:13]=1
        else:masks[1,0,0]=1  # Parent is not sufficiently visible to test containment.
        h.observe(i,np.packbits(masks.reshape(2,-1),axis=1),masks.shape,
            [dict(entity_id=1,track_id=2),dict(entity_id=2,track_id=3)],[i*.5,0,0])
    r=h.relations()[0];assert r['agreement']==1 and r['comparable_fraction']==.6
    masks=np.zeros((2,16,16),bool);masks[0,6:9,6:9]=1;masks[1,0,0]=1
    for i in range(5,8):h.observe(i,np.packbits(masks.reshape(2,-1),axis=1),masks.shape,
        [dict(entity_id=1,track_id=2),dict(entity_id=2,track_id=3)],[i*.5,0,0])
    assert not h.relations()  # Cannot use three convenient frames out of eight.


def test_disjoint_objects_never_merge_due_to_nearby_3d_gaussian():
    masks=np.zeros((2,16,16),bool);masks[0,:2,:2]=1;masks[1,4:15,4:15]=1
    h=WholePartEvidence()
    for i in range(4):h.observe(i,np.packbits(masks.reshape(2,-1),axis=1),masks.shape,
        [dict(entity_id=1,track_id=2),dict(entity_id=2,track_id=3)],[i,0,0])
    assert not h.relations()


def test_lift_never_fills_box_holes_invalid_depth_or_free_space():
    mask=np.zeros((3,3),bool);mask[0,0]=1;mask[1,1]=1;mask[2,2]=1
    depth=np.ones((3,3));depth[1,1]=0
    points,rc=lift_mask(mask,depth,np.eye(4),np.eye(3))
    np.testing.assert_array_equal(rc,[[0,0],[2,2]])
    np.testing.assert_array_equal(points,[[0,0,1],[2,2,1]])


def test_native_support_uses_many_existing_ellipsoids_and_never_free():
    geom=dict(component_ids=np.array([10,20,30],np.uint64),
        means=np.array([[0,0,1],[1,0,1],[0,0,1.1]],float),
        covariances=np.tile(np.eye(3)*.01,(3,1,1)),is_free=np.array([0,0,1],bool))
    original=geom['means'].copy();support=ObservedNativeSupport(geom,engine='scipy')
    points=np.array([[0,0,1],[1,0,1]],float)
    support.observe(0,points);assert len(support.result()['component_ids'])==0
    support.observe(1,points);r=support.result()
    np.testing.assert_array_equal(r['component_ids'],[10,20]);assert 30 not in support.ids
    np.testing.assert_array_equal(r['view_indptr'],[0,2,4]);np.testing.assert_array_equal(r['view_frame_ids'],[0,1,0,1])
    np.testing.assert_array_equal(geom['means'],original)
    assert support.coverage[0]['covered_2sigma']==2
    with pytest.raises(ValueError):support.observe(1,points)
    support.reset();assert len(support.result()['component_ids'])==0
