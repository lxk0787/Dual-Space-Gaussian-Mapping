import pytest
from gmmapro.real_capture.dense_geometry import indoor_native_options
from gmmapro.real_capture.tasks import validate_geometry_source
from gmmapro.real_capture.io import atomic_json,sha256


def test_geometry_configuration_is_copied_not_retuned():
    floats=['hellinger_occupied_scale','hellinger_free','hellinger_oversized','min_gaussian_length','frame_max_scale',
        'fusion_max_scale','adaptive_threshold_scale','noise_threshold','boundary_max_scale','boundary_hellinger_scale',
        'instance_conflict_min_confidence','instance_conflict_min_weight']
    command=[]
    for k in floats:command+=['--gmmap_'+k,'.08' if k=='min_gaussian_length' else '.5']
    command+=['--gmmap_minimum_pixels','200','--gmmap_minimum_lines','8','--gmmap_boundary_adaptive']
    result=indoor_native_options(dict(gmmap_config_preset='three_branch_indoor_v1',mapping=command))
    assert result['min_gaussian_length']==.08 and result['minimum_pixels']==200 and result['minimum_lines']==8
    assert result['boundary_adaptive'] and result['max_depth_m']==50
    with pytest.raises(ValueError):indoor_native_options(dict(gmmap_config_preset='not-frozen',mapping=command))


def test_partial_or_semantic_geometry_cannot_replace_complete_depth_branch(tmp_path):
    profiles=tmp_path/'profiles.json';atomic_json(profiles,dict(profiles={'indoor':{'frames':[{'source_frame_id':0},{'source_frame_id':5}]}}))
    geometry=tmp_path/'geometry';geometry.mkdir();(geometry/'map.gmmap').write_bytes(b'fake-only-test')
    receipt=dict(status='complete',profile_sha256=sha256(profiles),frames=2,frame_records=[{'source_frame_id':0},{'source_frame_id':5}],
        language_used=False,instance_labels_used=False,statistics={'occupied_evidence_entries':0},map_sha256=sha256(geometry/'map.gmmap'))
    atomic_json(geometry/'manifest.json',receipt);assert validate_geometry_source(geometry,profiles)['frames']==2
    receipt['frames']=1;atomic_json(geometry/'manifest.json',receipt)
    with pytest.raises(ValueError,match='Partial'):validate_geometry_source(geometry,profiles)
    receipt['frames']=2;receipt['language_used']=True;atomic_json(geometry/'manifest.json',receipt)
    with pytest.raises(ValueError,match='geometry-only'):validate_geometry_source(geometry,profiles)
