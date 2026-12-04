import json
import numpy as np
from gmmapro.real_capture.report import mapping_metrics
from gmmapro.real_capture.tasks import projected_context_views


def test_mapping_resources_keep_different_timing_scopes_and_tsdf_caveat(tmp_path):
    indoor=tmp_path/'indoor';outdoor=tmp_path/'outdoor'
    (indoor/'serialized_map').mkdir(parents=True);outdoor.mkdir()
    values=dict(completed_frames=3,elapsed_s=12.,end_to_end_fps=.25,
        latency_p50_s=3.,latency_p95_s=5.,peak_rss_bytes=2**30,
        peak_vram_bytes=2**29,vlm_queries=8,serialization={'total_serialized':100})
    (indoor/'performance.json').write_text(json.dumps(values))
    (outdoor/'manifest.json').write_text(json.dumps(dict(peak_rss_bytes=1024,
        peak_vram_bytes=2048,wall_timing={'elapsed_s':7.})))
    (outdoor/'frame_timing.json').write_text(json.dumps([
        {'frame_processing_wall_s':1.},{'frame_processing_wall_s':3.}]))
    result=mapping_metrics(dict(indoor=str(indoor/'serialized_map'),outdoor=str(outdoor)))
    assert result['indoor']['runtime_tsdf_identity'] is True
    assert result['indoor']['full_mapper_resumable'] is False
    assert result['outdoor']['completed_frames']==2
    assert result['outdoor']['frame_processing_sum_s']==4.
    assert result['outdoor']['latency_p50_s']==2.
    assert result['timing_comparison_valid'] is False
    assert 'excludes native' in result['peak_vram_scope']


def test_projection_only_photos_never_claim_observed_object_or_depth_support():
    frame=dict(frame_id=0,source_frame_id=12,elapsed_s=1.,rgb='unread-context.jpg',world_from_camera=np.eye(4).tolist())
    profile=dict(intrinsics=[[10,0,5],[0,10,5],[0,0,1]],image_size=[10,10],frames=[frame])
    view=projected_context_views([0,0,2],profile)[0]
    assert view['depth_consistency_verified'] is False and 'NOT verified' in view['source']
    assert projected_context_views([0,0,-2],profile)==[]
