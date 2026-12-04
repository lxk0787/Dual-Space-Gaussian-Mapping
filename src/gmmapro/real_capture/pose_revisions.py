"""Reuse measured relative RGB-D transforms when a reference graph improves."""
import json
from pathlib import Path
import numpy as np
from .io import atomic_json,sha256
from .odometry import camera_extrinsic


def rebase_localization(localization,old_reference,new_reference,output):
    localization,old_reference,new_reference,output=map(Path,[localization,old_reference,new_reference,output])
    output.mkdir(parents=True,exist_ok=False);manifest=json.loads((localization/'pose_manifest.json').read_text())
    if manifest['reference_trajectory_sha256']!=sha256(old_reference/'trajectory.npz'):raise ValueError('Wrong original reference graph')
    z=np.load(localization/'trajectory.npz');a=np.load(old_reference/'trajectory.npz');b=np.load(new_reference/'trajectory.npz')
    old={int(f):p for f,p in zip(a['frame_ids'],a['world_from_camera'])};new={int(f):p for f,p in zip(b['frame_ids'],b['world_from_camera'])}
    matches={r['frame_id']:r['reference_frame_id'] for r in manifest['pose_quality']};poses=[]
    for fid,p in zip(z['frame_ids'],z['world_from_camera']):
        ref=matches[int(fid)]
        if ref not in old or ref not in new:raise ValueError('Cannot silently rebase through a missing reference pose')
        # Preserve the actually verified T_reference-camera_from_query-camera.
        poses.append(new[ref]@np.linalg.inv(old[ref])@p)
    poses=np.array(poses);np.savez_compressed(output/'trajectory.npz',frame_ids=z['frame_ids'],timestamps_s=z['timestamps_s'],
        world_from_camera=poses,raw_world_from_camera=poses,keyframe_indices=np.arange(len(poses)),keyframe_optimized=poses,
        initial_world_from_camera=poses[0],intrinsics=z['intrinsics'])
    result=dict(manifest,reference_trajectory_sha256=sha256(new_reference/'trajectory.npz'),
        reference_rebase=dict(old=str(old_reference),new=str(new_reference),original_localization=str(localization),
            original_localization_sha256=sha256(localization/'trajectory.npz'),verified_relative_matches_unchanged=True),
        trajectory_sha256=sha256(output/'trajectory.npz'))
    atomic_json(output/'pose_manifest.json',result);return result


def reuse_verified_prefix(processed,previous,new_base,output):
    processed,previous,new_base,output=map(Path,[processed,previous,new_base,output]);output.mkdir(parents=True,exist_ok=False)
    a=np.load(previous/'trajectory.npz');b=np.load(new_base/'trajectory.npz');first=int(b['frame_ids'][0])
    slot=np.flatnonzero(a['frame_ids']==first)
    if len(slot)!=1:raise ValueError('Old startup evidence has no identical anchor frame')
    take=a['frame_ids']<first;prefix=b['world_from_camera'][0]@np.linalg.inv(a['world_from_camera'][slot[0]])@a['world_from_camera'][take]
    final=np.concatenate([prefix,b['world_from_camera']]);ids=np.r_[a['frame_ids'][take],b['frame_ids']];times=np.r_[a['timestamps_s'][take],b['timestamps_s']]
    source=json.loads((processed/'export_manifest.json').read_text())['source'];E=camera_extrinsic(source)
    change=np.linalg.inv(final[0]@np.linalg.inv(E));final=change@final
    np.savez_compressed(output/'trajectory.npz',frame_ids=ids,timestamps_s=times,world_from_camera=final,raw_world_from_camera=final,
        keyframe_indices=b['keyframe_indices']+int(take.sum()),keyframe_optimized=change@b['keyframe_optimized'],
        initial_world_from_camera=final[0],intrinsics=b['intrinsics'])
    old=json.loads((previous/'pose_manifest.json').read_text());parent=json.loads((new_base/'pose_manifest.json').read_text());valid=set(map(int,ids))
    result=dict(parent,verified_startup_evidence_reused_from=str(previous),verified_startup_trajectory_sha256=sha256(previous/'trajectory.npz'),
        prefix_recovered=old['prefix_recovered'],startup_odom_identity_filled=False,source_trajectory=str(new_base),
        capture_start_frame_id=int(ids[0]),exact_capture_start_available=bool(ids[0]==0),observed_start_offset_s=float(times[0]),
        valid_frames=len(ids),failed_frames=[r for r in parent['failed_frames'] if r['frame_id'] not in valid],
        trajectory_sha256=sha256(output/'trajectory.npz'))
    atomic_json(output/'pose_manifest.json',result);return result
