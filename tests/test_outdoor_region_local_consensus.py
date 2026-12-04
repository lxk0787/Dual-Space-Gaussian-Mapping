import numpy as np
import pytest

from gmmapro.outdoor.region_local_consensus import region_local_consensus
from gmmapro.outdoor.semantic_map import SemanticPrediction
from gmmapro.outdoor.segmentation import LocalClassEvidence, RegionClassEvidence


def evidence(index=1, gap=2.):
    return LocalClassEvidence(np.full((2,3),index),np.full((2,3),.7),
                              np.full((2,3),gap),np.ones((2,3)))


def region(mask=None, logits=(0.,2.), entity=1):
    return RegionClassEvidence(entity,np.array([[1,1,0],[0,0,0]],bool) if mask is None else mask,
                              np.array(logits),.9,.8,True)


def test_agreement_repairs_high_uncalibrated_base_only_inside_visual_region():
    labels=np.full((2,3),40,np.uint16);confidence=np.full((2,3),.99,np.float32)
    base=SemanticPrediction(labels,confidence)
    result,stats=region_local_consensus(base,evidence(),[region()],[40,10],[10])
    np.testing.assert_array_equal(result.labels,[[10,10,40],[40,40,40]])
    np.testing.assert_array_equal(base.labels,labels)
    assert stats['changed_pixels']==2
    assert result.confidence[0,0]<base.confidence[0,0]


@pytest.mark.parametrize('local,regions',[(None,[region()]),(evidence(0),[region()]),
    (evidence(gap=.1),[region()]),(evidence(),[region(logits=(0.,.1))])])
def test_disagreement_and_ambiguity_do_not_route(local,regions):
    base=SemanticPrediction(np.full((2,3),40,np.uint16),np.ones((2,3),np.float32))
    result,stats=region_local_consensus(base,local,regions,[40,10],[10])
    np.testing.assert_array_equal(result.labels,base.labels)
    assert stats['changed_pixels']==0


def test_changed_pixel_has_one_evidence_source_and_retracts_old_abstention():
    labels=np.full((2,3),40,np.uint16);confidence=np.ones((2,3),np.float32)
    top=np.stack([labels,np.full_like(labels,10)],-1)
    probs=np.full((2,3,2),.4,np.float32);abstain=np.ones((2,3),bool)
    base=SemanticPrediction(labels,confidence,top,probs,abstain)
    first=region_local_consensus(base,evidence(),[region(entity=2),region(entity=1)],[40,10],[10])[0]
    second=region_local_consensus(base,evidence(),[region(entity=1),region(entity=2)],[40,10],[10])[0]
    np.testing.assert_array_equal(first.topk_labels,second.topk_labels)
    np.testing.assert_array_equal(first.topk_labels[0,0],[10,0])
    assert first.topk_confidence[0,0,1]==0 and not first.semantic_abstain[0,0]
    assert base.semantic_abstain.all() and (base.topk_labels[...,0]==40).all()


@pytest.mark.parametrize('gap,quality',[(float('nan'),.1),(float('inf'),.1),(-1.,.1),(1.,float('nan'))])
def test_nonfinite_or_invalid_thresholds_rejected(gap,quality):
    base=SemanticPrediction(np.full((2,3),40,np.uint16),np.ones((2,3),np.float32))
    with pytest.raises(ValueError):
        region_local_consensus(base,evidence(),[region()],[40,10],[10],gap,quality)
