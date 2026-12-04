import pytest
from gmmapro.outdoor.language_query import encoder_kind


def test_query_route_does_not_silently_mix_different_clip_spaces():
    assert encoder_kind({'provider':'official_san_b16_single_frontend'})=='san'
    assert encoder_kind({'provider':'native_shared_naclip_region_and_pixel'})=='native_naclip'
    assert encoder_kind({'model_name':'ViT-B-32','pretrained':'laion2b_s34b_b79k'})=='open_clip'
    with pytest.raises(ValueError):encoder_kind({'feature_dimension':512})
    with pytest.raises(ValueError):encoder_kind({'model_name':'ViT-B-16'})
