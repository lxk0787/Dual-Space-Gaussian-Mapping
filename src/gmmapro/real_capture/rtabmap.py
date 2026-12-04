"""Pinned official RTAB-Map F2M + SLAM; Python only prepares and audits files."""
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from .io import atomic_json,sha256
from .odometry import camera_extrinsic

ROOT=Path(__file__).resolve().parents[3]
BINARY=Path('/runs/go2w_full_pipeline_20261106/tools/go2w_rtabmap-v5')


def recorded_body_pose(records,stamps,timestamp):
    """Exact valid samples do not need a valid predecessor; never extrapolate."""
    j=int(np.searchsorted(stamps,timestamp))
    if j<len(stamps) and int(stamps[j])==timestamp:
        a=records[j]
        if not a['valid']:return None
        p=np.eye(4);p[:3,:3]=Rotation.from_quat(a['xyzw']).as_matrix();p[:3,3]=a['xyz']
        return p,max(float(a['cov_max']),1e-6)
    if j==0 or j==len(stamps):return None
    a,b=records[j-1],records[j]
    if not a['valid'] or not b['valid'] or b['stamp_ns']-a['stamp_ns']>250_000_000:return None
    alpha=(timestamp-a['stamp_ns'])/(b['stamp_ns']-a['stamp_ns'])
    p=np.eye(4);p[:3,3]=np.array(a['xyz'])*(1-alpha)+np.array(b['xyz'])*alpha
    p[:3,:3]=Slerp([0,1],Rotation.from_quat([a['xyzw'],b['xyzw']]))(alpha).as_matrix()
    return p,max(float(a['cov_max']),float(b['cov_max']),1e-6)


def run(processed,output,*,last_time_s=None,first_time_s=0.,limit=None,wide_search=False,depth_icp=False,recorded_poses=False,
        pose_dynamic_only=False,restart_after=0,seed_database=None):
    processed=Path(processed);output=Path(output)
    if output.exists():raise FileExistsError('New immutable RTAB-Map run directory required')
    output.mkdir(parents=True)
    manifest=json.loads((processed/'export_manifest.json').read_text())
    rows=[r for r in manifest['frames'] if r['elapsed_s']>=first_time_s and (last_time_s is None or r['elapsed_s']<=last_time_s)]
    if limit:rows=rows[:limit]
    extrinsic=camera_extrinsic(manifest['source'])
    k=np.array(manifest['calibration']['camera_info']['/camera/depth/camera_info']['k']).reshape(3,3)
    np.savetxt(output/'calibration.txt',np.r_[[k[0,0],k[1,1],k[0,2],k[1,2]],extrinsic[:3].ravel()])
    lines=[];recorded=None
    quality=json.loads((processed/'quality_manifest.json').read_text())
    if pose_dynamic_only:
        import cv2
        from .quality import contamination_mask
        pose_masks=processed/'pose_dynamic_masks';pose_masks.mkdir(exist_ok=True)
    if recorded_poses:
        recorded=json.loads((Path(manifest['source'])/'analysis/analysis.json').read_text())['odom']
        stamps=np.array([r['stamp_ns'] for r in recorded],np.int64)
    for row in rows:
        mask=processed/'quality_masks'/f"{row['frame_id']:06d}.png"
        if not mask.exists():raise FileNotFoundError('Complete quality masks before SLAM: '+str(mask))
        if pose_dynamic_only:
            original=cv2.imread(str(mask),0)
            # The RGB-lens blotch is not evidence of a physical depth obstacle.
            # Allow robust geometric VO to use the original registered depth;
            # semantic/mapping exclusion is still the conservative full mask.
            fixed=contamination_mask(original.shape,bool(quality['contamination_roi_normalized']))
            dynamic=cv2.bitwise_and(original,cv2.bitwise_not(fixed))
            mask=pose_masks/mask.name;cv2.imwrite(str(mask),dynamic)
        values=[row['frame_id'],row['elapsed_s'],row['rgb']['path'],row['depth']['path'],mask]
        if recorded is not None:
            result=recorded_body_pose(recorded,stamps,row['stamp_ns'])
            if result is None:continue
            pose,covariance=result;values+=pose[:3].ravel().tolist()+[covariance]
        lines.append('\t'.join(map(str,values)))
    (output/'frames.tsv').write_text('\n'.join(lines)+'\n')
    env=os.environ.copy();env['LD_LIBRARY_PATH']='/opt/ros/noetic/lib/x86_64-linux-gnu:/opt/ros/noetic/lib:/usr/lib/x86_64-linux-gnu'
    command=[str(BINARY),str(output/'frames.tsv'),str(output/'calibration.txt'),str(output)]
    if wide_search or depth_icp or recorded_poses or restart_after:
        settings={}
        if wide_search:settings.update({'Vis/MaxFeatures':'4000','OdomF2M/MaxSize':'12000','Vis/CorGuessWinSize':'0',
                  'Kp/MaxFeatures':'2000','Kp/GridRows':'4','Kp/GridCols':'4'})
        if depth_icp:settings.update({'Reg/Strategy':'2','Icp/MaxCorrespondenceDistance':'.2','Icp/VoxelSize':'.04',
            'Icp/PointToPlane':'true','Icp/PointToPlaneK':'20','OdomF2M/ScanMaxSize':'15000','Icp/CorrespondenceRatio':'.2'})
        if recorded_poses:settings['Capture/RecordedPoseInput']='true'
        if restart_after:settings['Capture/RestartAfterLostFrames']=str(restart_after)
        (output/'overrides.tsv').write_text(''.join(k+'\t'+v+'\n' for k,v in settings.items()))
        command.append(str(output/'overrides.tsv'))
    receipt=dict(schema='go2w_official_rtabmap_v1',status='running',command=command,
        library_version=subprocess.check_output(['dpkg-query','-W','-f=${Version}','ros-noetic-rtabmap'],text=True),
        binary_sha256=sha256(BINARY),adapter_source_sha256=sha256(ROOT/'scripts/native/go2w_rtabmap.cpp'),
        official_library_sha256=sha256('/opt/ros/noetic/lib/x86_64-linux-gnu/librtabmap_core.so.0.21.13'),
        input_manifest_sha256=sha256(processed/'export_manifest.json'),input_frames=len(lines),last_time_s=last_time_s,
        source=manifest['source'],gt_accuracy_measured=False,automatic_resets=bool(restart_after),first_time_s=first_time_s,
        wide_search=wide_search,depth_icp=depth_icp,uses_recorded_odom=recorded_poses,
        pose_dynamic_only=pose_dynamic_only,color_stain_depth_geometry_not_assumed_corrupt=pose_dynamic_only)
    if recorded_poses:receipt['recorded_covariance']='isotropic conservative cov_max upper bound; not ground-truth uncertainty'
    if seed_database is not None:
        import shutil
        if not restart_after:raise ValueError('Seeded multi-session mode requires explicit fragment accounting')
        seed_database=Path(seed_database);shutil.copy2(seed_database,output/'rtabmap.db')
        receipt['reference_database']=dict(path=str(seed_database),sha256=sha256(seed_database))
    receipt['fragment_restart_after_failed_frames']=restart_after
    receipt['local_fragment_identity_is_not_global_pose_fill']=bool(restart_after)
    atomic_json(output/'manifest.json',receipt);started=time.perf_counter()
    with (output/'rtabmap.log').open('w') as log:
        done=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env)
    receipt.update(returncode=done.returncode,elapsed_s=time.perf_counter()-started,status='complete' if done.returncode==0 else 'failed')
    atomic_json(output/'manifest.json',receipt)
    if done.returncode:raise RuntimeError('Official RTAB-Map failed: '+str(output/'rtabmap.log'))
    try:return finalize(processed,output,receipt)
    except Exception as exc:
        atomic_json(output/'pose_failure.json',dict(status='failed_global_pose_publication',native_process_returncode=done.returncode,
            error=type(exc).__name__+': '+str(exc),local_tracking_is_not_global_trajectory=True))
        raise


def read_matrix(values):
    result=np.eye(4);result[:3]=np.array(values,dtype=float).reshape(3,4);return result


def finalize(processed,output,receipt):
    manifest=json.loads((processed/'export_manifest.json').read_text())
    k=np.array(manifest['calibration']['camera_info']['/camera/depth/camera_info']['k']).reshape(3,3)
    raw=[];frames=[];times=[];failures=[];quality=[]
    for line in (output/'raw_poses.tsv').read_text().splitlines():
        f=line.split();fid=int(f[0]);t=float(f[1]);valid=int(f[2])
        quality.append(dict(frame_id=fid,elapsed_s=t,valid=bool(valid),features=int(f[3]),inliers=int(f[4]),
            mapping_node=bool(int(f[5])),loop_closure_id=int(f[6])))
        if valid:
            assert len(f)==19;raw.append(read_matrix(f[7:]));frames.append(fid);times.append(t)
        else:failures.append(dict(frame_id=fid,elapsed_s=t,reason='official F2M returned null pose'))
    raw=np.asarray(raw);lookup={fid:i for i,fid in enumerate(frames)}
    nodes=[];slots=[]
    for line in (output/'optimized_nodes.tsv').read_text().splitlines():
        f=line.split();fid=int(f[0])
        if fid in lookup:nodes.append(read_matrix(f[1:]));slots.append(lookup[fid])
    order=np.argsort(slots);slots=np.asarray(slots)[order];nodes=np.asarray(nodes)[order]
    if len(nodes)<2:raise ValueError('Insufficient optimized graph; do not publish a global map')
    fragment_path=output/'frame_fragments.tsv'
    fragment_ids=None
    if fragment_path.exists():
        fragment_lookup={int(v[0]):int(v[1]) for line in fragment_path.read_text().splitlines() for v in [line.split()]}
        fragment_ids=np.array([fragment_lookup[f] for f in frames])
    final,keep=correct_fragment_poses(raw,np.array(times),slots,nodes,fragment_ids)
    if not keep.all():
        for i in np.flatnonzero(~keep):failures.append(dict(frame_id=frames[i],elapsed_s=times[i],reason='local fragment not globally anchored'))
        old_to_new=np.cumsum(keep)-1;slots=old_to_new[slots]
        raw=raw[keep];frames=np.array(frames)[keep].tolist();times=np.array(times)[keep].tolist()
    final=final[keep]
    np.savez_compressed(output/'trajectory.npz',frame_ids=frames,timestamps_s=times,world_from_camera=final,
        raw_world_from_camera=raw,keyframe_indices=slots,keyframe_optimized=nodes,
        initial_world_from_camera=camera_extrinsic(manifest['source']),intrinsics=k)
    links=[line.split() for line in (output/'links.tsv').read_text().splitlines()]
    delta=np.diff(final[:,:3,3],axis=0);dt=np.diff(times)
    speeds=np.linalg.norm(delta,axis=1)/dt
    receipt.update(valid_frames=len(raw),failed_frames=failures,track_coverage=len(raw)/receipt['input_frames'],
        graph_nodes=len(nodes),graph_links=len(links),loop_or_proximity_links=sum(int(r[2])!=0 for r in links),
        trajectory_sha256=sha256(output/'trajectory.npz'),maximum_optimized_speed_m_s=float(speeds.max()),
        estimated_path_length_m=float(np.linalg.norm(delta,axis=1).sum()),estimated_not_ground_truth=True,
        parameter_sha256=sha256(output/'parameters.tsv'),pose_quality=quality)
    atomic_json(output/'pose_manifest.json',receipt);return receipt


def correct_fragment_poses(raw,times,slots,nodes,fragment_ids=None):
    """Optimize each local component separately; never interpolate across resets."""
    if fragment_ids is None:fragment_ids=np.zeros(len(raw),np.int64)
    final=np.zeros_like(raw);keep=np.zeros(len(raw),bool)
    for fragment in sorted(set(fragment_ids)):
        members=np.flatnonzero(fragment_ids==fragment)
        chosen=np.flatnonzero(fragment_ids[slots]==fragment)
        if not len(chosen):continue
        ids=slots[chosen];correction=nodes[chosen]@np.linalg.inv(raw[ids]);kt=times[ids]
        c=np.repeat(np.eye(4)[None],len(members),0)
        if len(chosen)==1:c[:]=correction[0]
        else:
            c[:,:3,:3]=Slerp(kt,Rotation.from_matrix(correction[:,:3,:3]))(np.clip(times[members],kt[0],kt[-1])).as_matrix()
            c[:,:3,3]=np.column_stack([np.interp(times[members],kt,correction[:,j,3]) for j in range(3)])
        final[members]=c@raw[members];keep[members]=True
    return final,keep


def recover_prefix(processed,trajectory,output,*,allow_missing_start=False):
    """Recover startup images geometrically; do not pretend their odom was valid.

    Only the annotated initial stationary interval is eligible. Every added
    camera pose needs independently verified RGB-D correspondences to the first
    official pose. A global coordinate change then places capture-start body at
    the origin; this is not evidence of absolute geolocation or gravity truth.
    """
    import cv2
    from .odometry import PoseConfig,solve_relative,unproject
    processed=Path(processed);trajectory=Path(trajectory);output=Path(output)
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    manifest=json.loads((processed/'export_manifest.json').read_text())
    parent=json.loads((trajectory/'pose_manifest.json').read_text())
    with np.load(trajectory/'trajectory.npz') as f:data={k:f[k].copy() for k in f.files}
    first=int(data['frame_ids'][0]);frames={r['frame_id']:r for r in manifest['frames']}
    k=data['intrinsics'];sift=cv2.SIFT_create(nfeatures=4000,contrastThreshold=.025)
    cfg=PoseConfig(minimum_inliers=55,minimum_inlier_ratio=.5)
    feature_cache={}
    def features(fid):
        if fid in feature_cache:return feature_cache[fid]
        row=frames[fid];rgb=cv2.imread(row['rgb']['path'],0);depth=cv2.imread(row['depth']['path'],-1).astype(np.float32)*.001
        mask=cv2.imread(str(processed/'quality_masks'/f'{fid:06d}.png'),0)
        kp,des=sift.detectAndCompute(rgb,np.where(mask>0,0,255).astype(np.uint8))
        uv=np.array([p.pt for p in kp]).reshape(-1,2)
        feature_cache[fid]=dict(des=des,uv=uv,xyz=unproject(uv,depth,k))
        return feature_cache[fid]
    anchor=features(first);prefix=[];prefix_ids=[];prefix_times=[];receipts=[]
    for fid in range(first):
        if fid not in frames:continue
        result=solve_relative(features(fid),anchor,k,cfg,loop=True)
        if result is None:continue
        rel,q=result
        if q['depth_agreement']<.8 or np.linalg.norm(rel[:3,3])>.3 or Rotation.from_matrix(rel[:3,:3]).magnitude()>.2:continue
        prefix.append(data['world_from_camera'][0]@rel);prefix_ids.append(fid);prefix_times.append(frames[fid]['elapsed_s'])
        receipts.append(dict(frame_id=fid,anchor_frame_id=first,**q))
    if first>0 and prefix_ids and prefix_ids[0]!=0:
        # Startup auto-exposure can make direct 0->15s depth agreement worse
        # than consecutive 0->0.1s. Require the SAME gates on a measured bridge,
        # never relax the gate or assign the first valid pose to frame zero.
        neighbor=prefix_ids[0]
        if neighbor<=10:
            result=solve_relative(features(0),features(neighbor),k,cfg,loop=True)
            if result is not None:
                rel,q=result
                if q['depth_agreement']>=.8 and np.linalg.norm(rel[:3,3])<=.3 and Rotation.from_matrix(rel[:3,:3]).magnitude()<=.2:
                    prefix.insert(0,prefix[0]@rel);prefix_ids.insert(0,0);prefix_times.insert(0,frames[0]['elapsed_s'])
                    receipts.insert(0,dict(frame_id=0,anchor_frame_id=neighbor,bridge_to_official_anchor=True,**q))
    if first>0 and (not prefix_ids or prefix_ids[0]!=0):
        # Exposure may change over several startup frames. Use a measured
        # short-baseline chain, with identical gates on EVERY edge and an
        # additional cumulative stationary-interval drift bound. No identity
        # copy or interpolation fills missing frames.
        localized={fid:p for fid,p in zip(prefix_ids,prefix)}
        localized[first]=data['world_from_camera'][0]
        for fid in range(first-1,-1,-1):
            if fid in localized or fid not in frames:continue
            for neighbor in range(fid+1,min(first,fid+10)+1):
                if neighbor not in localized:continue
                result=solve_relative(features(fid),features(neighbor),k,cfg,loop=True)
                if result is None:continue
                rel,q=result;candidate=localized[neighbor]@rel
                total=np.linalg.inv(data['world_from_camera'][0])@candidate
                if (q['depth_agreement']>=.8 and np.linalg.norm(rel[:3,3])<=.3 and
                    Rotation.from_matrix(rel[:3,:3]).magnitude()<=.2 and np.linalg.norm(total[:3,3])<=.3 and
                    Rotation.from_matrix(total[:3,:3]).magnitude()<=.2):
                    localized[fid]=candidate
                    receipts.append(dict(frame_id=fid,anchor_frame_id=neighbor,measured_startup_chain=True,**q));break
        prefix_ids=sorted(f for f in localized if f<first)
        prefix=[localized[f] for f in prefix_ids];prefix_times=[frames[f]['elapsed_s'] for f in prefix_ids]
    if first>0 and (not prefix_ids or prefix_ids[0]!=0) and not allow_missing_start:
        atomic_json(output/'prefix_failure.json',dict(reason='Capture-start RGB-D could not be geometrically localized',receipts=receipts))
        raise ValueError('Do not invent requested capture-start pose')
    poses=np.concatenate([np.array(prefix).reshape(-1,4,4),data['world_from_camera']])
    extrinsic=camera_extrinsic(manifest['source']);world_from_start_body=poses[0]@np.linalg.inv(extrinsic)
    change=np.linalg.inv(world_from_start_body)
    final=change@poses
    ids=np.r_[prefix_ids,data['frame_ids']].astype(np.int64);times=np.r_[prefix_times,data['timestamps_s']]
    np.savez_compressed(output/'trajectory.npz',frame_ids=ids,timestamps_s=times,world_from_camera=final,
        raw_world_from_camera=change@np.concatenate([np.array(prefix).reshape(-1,4,4),data['raw_world_from_camera']]),
        keyframe_indices=data['keyframe_indices']+len(prefix),keyframe_optimized=change@data['keyframe_optimized'],
        initial_world_from_camera=final[0],intrinsics=k)
    record=dict(parent,source_trajectory=str(trajectory),source_trajectory_sha256=sha256(trajectory/'trajectory.npz'),
        prefix_recovered=receipts,capture_start_frame_id=int(ids[0]),exact_capture_start_available=bool(ids[0]==0),
        observed_start_offset_s=float(times[0]),start_body_at_origin=True,coordinate_change=change.tolist(),
        valid_frames=len(ids),trajectory_sha256=sha256(output/'trajectory.npz'),startup_odom_identity_filled=False)
    atomic_json(output/'pose_manifest.json',record);return record
