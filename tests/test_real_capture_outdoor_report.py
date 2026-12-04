import numpy as np
import pytest,json
from gmmapro.real_capture.outdoor_navigation_report import sampled_clearance,metric_geometry
from gmmapro.real_capture.refined_navigation import sphere_body
from gmmapro.real_capture.ground_surface import SphereIndexedCollision


def test_sampled_clearance_is_metric_and_clipped_not_a_certificate():
    c=SphereIndexedCollision(sphere_body(.13),np.array([[0.,0,0]]),np.array([np.eye(3)*.2**2]))
    d=sampled_clearance(c,np.array([[1.,0,0],[.5,0,0],[.3,0,0]]))
    np.testing.assert_allclose(d,[.5,.17,-.03],atol=1e-8)


def test_path_metrics_separate_model_slope_and_end_to_end_distance():
    d=metric_geometry(np.array([[0.,0,0],[1,0,0],[1,1,1]]))
    np.testing.assert_allclose(d['path_length_m'],1+np.sqrt(2))
    np.testing.assert_allclose(d['ascent_m'],1)
    assert d['sampled_slope_max_deg']==45.


def test_validation_cache_rejects_changed_inputs_or_sources(tmp_path):
    from gmmapro.real_capture.outdoor_navigation_report import validation_cache
    from gmmapro.real_capture.io import sha256
    code=tmp_path/'verifier.py';code.write_text('frozen source')
    cfg=dict(geometry_sha256='abc',support_sha256='def',radius_m=.13);navs=[dict(source_hashes_at_start={str(code):sha256(code)})]
    receipt=tmp_path/'metrics.json';receipt.write_text(json.dumps(dict(config=cfg,independent_curve_acceptance=[dict(path_sha256='curve',certificate=dict(valid=True))],source_sha256='generator')))
    found,source=validation_cache(receipt,cfg,navs);assert found['curve']['valid']
    with pytest.raises(ValueError):validation_cache(receipt,dict(cfg,radius_m=.19),navs)
    code.write_text('changed source')
    with pytest.raises(ValueError):validation_cache(receipt,cfg,navs)


def test_profile_and_trajectory_must_match_before_reusing_validation(tmp_path):
    from gmmapro.real_capture.outdoor_navigation_report import checked_profile
    from gmmapro.real_capture.io import sha256
    trajectory=tmp_path/'trajectory.npz';trajectory.write_bytes(b'fixed trajectory')
    profile=tmp_path/'profile.json';profile.write_text(json.dumps(dict(trajectory=str(tmp_path))))
    cfg=dict(profile_sha256=sha256(profile),trajectory_sha256=sha256(trajectory))
    assert checked_profile(profile,cfg)['trajectory']==str(tmp_path)
    trajectory.write_bytes(b'changed poses')
    with pytest.raises(ValueError):checked_profile(profile,cfg)
    profile.write_text('{}')
    with pytest.raises(ValueError):checked_profile(profile,cfg)
