"""Coverage accounting across retained RGB-D, not just accepted odom inputs."""
import json
from pathlib import Path
import numpy as np
from .io import atomic_json,sha256
from .odometry import camera_extrinsic


def audit(processed,trajectory,output):
    processed,trajectory,output=map(Path,[processed,trajectory,output])
    export=json.loads((processed/'export_manifest.json').read_text());pose=json.loads((trajectory/'pose_manifest.json').read_text())
    quality=json.loads((processed/'quality_manifest.json').read_text());cut=pose.get('last_time_s')
    eligible=[r for r in export['frames'] if cut is None or r['elapsed_s']<=cut]
    z=np.load(trajectory/'trajectory.npz');ids=set(map(int,z['frame_ids']));missing=[dict(frame_id=r['frame_id'],elapsed_s=r['elapsed_s']) for r in eligible if r['frame_id'] not in ids]
    body=(z['world_from_camera']@np.linalg.inv(camera_extrinsic(export['source'])))[:,:3,3]
    dt=np.diff(z['timestamps_s']);displacement=np.linalg.norm(np.diff(body,axis=0),axis=1);speed=displacement/dt
    links=[dict(a=int(z['frame_ids'][i]),b=int(z['frame_ids'][i+1]),elapsed_a_s=float(z['timestamps_s'][i]),elapsed_b_s=float(z['timestamps_s'][i+1]),
        distance_m=float(displacement[i]),speed_m_s=float(speed[i])) for i in np.flatnonzero((dt>1.)|(speed>3.))]
    result=dict(schema='go2w_retained_frame_coverage_v1',source_rgbd=len(export['frames']),retained_before_tail_cut=len(eligible),
        truncated_tail_frames=len(export['frames'])-len(eligible),localized_rgbd=len(ids),missing_pose_frames=missing,
        retained_frame_pose_coverage=len(ids)/len(eligible),start_source_frame_id=int(z['frame_ids'][0]),
        start_offset_s=float(z['timestamps_s'][0]),exact_capture_start_pose_available=0 in ids,
        estimated_body_route_length_m=float(displacement.sum()),estimated_length_excluding_unreliable_links_m=float(displacement[(dt<=1.)&(speed<=3.)].sum()),
        maximum_body_speed_m_s=float(speed.max()),unreliable_links=links,uses_other_capture_for_pose=pose.get('uses_other_capture_for_pose',False),
        gt_accuracy_available=False,trajectory_sha256=sha256(trajectory/'trajectory.npz'))
    atomic_json(output,result);return result
