import numpy as np
import pytest
from gmmapro.outdoor.segmentation import CityscapesSegFormerProvider as P
from gmmapro.outdoor.unified_candidate import CITY_NAMES,SK_NAMES


def test_cityscapes_and_semantickitti_mapping_exactly_unchanged():
    for names in (CITY_NAMES,SK_NAMES):
        assert P._source_target_names(names)==P._source_target_names(names,'coarse_ontology_v1')
        assert P._reachable_target_class_names(names)==P._reachable_target_class_names(names,'coarse_ontology_v1')


def test_dense_natural_coarse_labels_reachable_without_fine_class_hallucination():
    names=('foliage','ground','log','rock','root','sky','tree trunk')
    assert P._reachable_target_class_names(names)==('sky',)
    assert P._reachable_target_class_names(names,'coarse_ontology_v1')==('foliage','ground','sky')
    mapped=dict(zip(P.CITYSCAPES_NAMES,P._source_target_names(names,'coarse_ontology_v1')))
    assert mapped['vegetation']=='foliage' and mapped['terrain']=='ground'
    assert mapped['road'] is None and mapped['person'] is None
    assert 'tree trunk' not in mapped.values() and 'rock' not in mapped.values()


def test_exact_priority_and_vehicle_superclass():
    m=dict(zip(P.CITYSCAPES_NAMES,P._source_target_names(('car','vehicle','vegetation','foliage'),'coarse_ontology_v1')))
    assert m['car']=='car' and m['truck']=='vehicle' and m['vegetation']=='vegetation'
    with pytest.raises(ValueError):P._source_target_names(('car',),'scene_specific')


def test_source_map_lookup_preserves_confidence_and_handles_unmapped():
    names=('foliage','ground','sky');ids=(1,2,3)
    mapping=dict(zip(names,ids))
    lookup=np.array([mapping.get(n,0) for n in P._source_target_names(names,'coarse_ontology_v1')])
    index=np.array([P.CITYSCAPES_NAMES.index(n) for n in ('vegetation','terrain','sky','car')])
    np.testing.assert_array_equal(lookup[index],[1,2,3,0])
