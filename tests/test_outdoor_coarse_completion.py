from types import SimpleNamespace
import numpy as np
import pytest
from gmmapro.outdoor.coarse_completion import complete_unknown,CoarseUnknownCompletion
from gmmapro.outdoor.semantic_map import SemanticPrediction
from gmmapro.outdoor.segmentation import CityscapesSegFormerProvider as P
from gmmapro.outdoor.unified_candidate import CITY_NAMES,SK_NAMES


def test_preserves_known_predictions_topk_and_abstention():
    l=np.array([[2,0,0]],np.uint16);c=np.array([[.2,.1,.1]],np.float32)
    base=SemanticPrediction(l,c,l[...,None],c[...,None],np.array([[False,False,True]]))
    fallback=SemanticPrediction(np.ones_like(l)*7,np.ones_like(c)*.9)
    out,count=complete_unknown(base,fallback)
    assert count==1
    np.testing.assert_array_equal(out.labels,[[2,7,0]])
    np.testing.assert_array_equal(out.topk_labels[...,0],out.labels)
    np.testing.assert_array_equal(out.confidence,[[c[0,0],fallback.confidence[0,1],c[0,2]]])
    np.testing.assert_array_equal(base.labels,[[2,0,0]])


def test_primary_vocabulary_and_city_fallback_remain_exact():
    for names in (CITY_NAMES,SK_NAMES,('foliage','ground','sky','vehicle')):
        assert P._source_target_names(names,'coarse_unknown_only_v2')==P._source_target_names(names)
        assert P._reachable_target_class_names(names,'coarse_unknown_only_v2')==P._reachable_target_class_names(names)
    for names in (CITY_NAMES,SK_NAMES):
        assert P._source_target_names(names,'coarse_ontology_v1')==P._source_target_names(names)


def test_wrapper_delegates_language_bank_and_rejects_stale_frame():
    base=SemanticPrediction(np.array([[0]]),np.array([[0.]]))
    provider=SimpleNamespace(predict=lambda f:base,last_region_features=['original'],feature_provenance={'space':'fixed'})
    structure=SimpleNamespace(last_fallback_frame_id=2,last_fallback_prediction=base)
    wrapped=CoarseUnknownCompletion(provider,structure)
    assert wrapped.last_region_features==['original']
    assert wrapped.feature_provenance=={'space':'fixed'}
    with pytest.raises(ValueError,match='stale'):wrapped.predict(SimpleNamespace(frame_id=1))
    wrapped.predict(SimpleNamespace(frame_id=2))
