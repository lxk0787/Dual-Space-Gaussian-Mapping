"""Geometrically verified multi-session RGB-D localization, never GT poses.

Reference images/depth come exclusively from another user-supplied capture.
This is explicitly NOT an independent single-session reconstruction experiment.
"""
import json
from pathlib import Path
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .io import atomic_json,sha256
from .odometry import PoseConfig,solve_relative,unproject


def features(frame,k,sift,quality_root):
    rgb=cv2.imread(frame['rgb']['path'],0);depth=cv2.imread(frame['depth']['path'],-1).astype(np.float32)*.001
    mask=cv2.imread(str(Path(quality_root)/'quality_masks'/f"{frame['frame_id']:06d}.png"),0)
    kp,des=sift.detectAndCompute(rgb,np.where(mask>0,0,255).astype(np.uint8))
    uv=np.asarray([p.pt for p in kp]).reshape(-1,2)
    return dict(uv=uv,xyz=unproject(uv,depth,k),des=des)


def localize(processed,reference_processed,reference_trajectory,output,*,step=3,reference_step=8):
    processed=Path(processed);reference_processed=Path(reference_processed);reference_trajectory=Path(reference_trajectory);output=Path(output)
    if output.exists():raise FileExistsError('Preserve previous cross-session candidates')
    output.mkdir(parents=True);cv2.setNumThreads(2)
    target=json.loads((processed/'export_manifest.json').read_text())
    ref=json.loads((reference_processed/'export_manifest.json').read_text());trajectory=np.load(reference_trajectory/'trajectory.npz')
    k=np.array(target['calibration']['camera_info']['/camera/depth/camera_info']['k']).reshape(3,3)
    rk=np.array(ref['calibration']['camera_info']['/camera/depth/camera_info']['k']).reshape(3,3)
    if not np.allclose(k,rk):raise ValueError('Cross-camera intrinsics need explicit calibrated match adapter')
    source_frames={r['frame_id']:r for r in ref['frames']};sift=cv2.SIFT_create(nfeatures=2400,contrastThreshold=.025)
    references=[];samples=[];started=time.perf_counter()
    for i,(fid,pose) in enumerate(zip(trajectory['frame_ids'][::reference_step],trajectory['world_from_camera'][::reference_step])):
        fid=int(fid);f=features(source_frames[fid],k,sift,reference_processed)
        if f['des'] is None:continue
        f.update(frame_id=fid,pose=pose);references.append(f);samples.append(f['des'][:40])
        if (i+1)%200==0:print('reference features',i+1,flush=True)
    cv2.setRNGSeed(0);samples=np.vstack(samples)
    _,_,vocabulary=cv2.kmeans(samples,192,None,(cv2.TERM_CRITERIA_MAX_ITER|cv2.TERM_CRITERIA_EPS,20,.01),1,cv2.KMEANS_PP_CENTERS)
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    def histogram(des):
        if des is None:return np.zeros(len(vocabulary))
        return np.bincount([m.trainIdx for m in matcher.match(des,vocabulary)],minlength=len(vocabulary)).astype(float)
    counts=np.array([histogram(r['des']) for r in references]);idf=np.log((1+len(references))/(1+(counts>0).sum(0)))+1
    h=np.sqrt(counts)*idf;h/=np.maximum(np.linalg.norm(h,axis=1,keepdims=True),1e-12)
    cfg=PoseConfig(loop_minimum_inliers=45);rows=[];poses=[];ids=[];times=[];failures=[];previous=None;last_ref=None
    for qi,frame in enumerate(target['frames'][::step]):
        f=features(frame,k,sift,processed);vector=np.sqrt(histogram(f['des']))*idf;vector/=max(np.linalg.norm(vector),1e-12)
        scores=h@vector;order=np.argsort(-scores,kind='stable');candidates=[]
        if last_ref is not None:
            # Local temporal neighbors plus independent global place retrieval.
            candidates.extend(range(max(0,last_ref-3),min(len(references),last_ref+4)))
        for i in order:
            if all(abs(references[i]['frame_id']-references[j]['frame_id'])>=16 for j in candidates):candidates.append(int(i))
            if len(candidates)>=14:break
        solutions=[]
        for ri in candidates:
            r=references[ri];match=solve_relative(r,f,k,cfg,loop=True)
            if match is None:continue
            relative,quality=match;pose=r['pose']@np.linalg.inv(relative)
            if previous is not None:
                dt=frame['elapsed_s']-previous[0]
                distance=np.linalg.norm(pose[:3,3]-previous[1][:3,3])
                angle=Rotation.from_matrix(previous[1][:3,:3].T@pose[:3,:3]).magnitude()
                if distance>max(.75,3*dt) or angle>max(.3,4*dt):continue
            solutions.append((quality['inliers']*quality['depth_agreement'],ri,pose,quality))
            if len(solutions)>=2:break
        if solutions:
            solutions.sort(key=lambda x:(-x[0],x[1]));score,ri,pose,quality=solutions[0]
            if len(solutions)>1 and np.linalg.norm(solutions[0][2][:3,3]-solutions[1][2][:3,3])>1.:
                failures.append(dict(frame_id=frame['frame_id'],elapsed_s=frame['elapsed_s'],reason='inconsistent reference hypotheses'))
            else:
                rows.append(dict(frame_id=frame['frame_id'],elapsed_s=frame['elapsed_s'],reference_frame_id=references[ri]['frame_id'],
                    appearance=float(scores[ri]),**quality));poses.append(pose);ids.append(frame['frame_id']);times.append(frame['elapsed_s'])
                previous=(frame['elapsed_s'],pose);last_ref=ri
        else:failures.append(dict(frame_id=frame['frame_id'],elapsed_s=frame['elapsed_s'],reason='no verified cross-session pose'))
        if (qi+1)%50==0:
            atomic_json(output/'progress.json',dict(queried=qi+1,valid=len(ids),failed=len(failures),total=len(target['frames'][::step]),elapsed_s=time.perf_counter()-started))
            print('cross-session',qi+1,'valid',len(ids),'failed',len(failures),flush=True)
    if not poses:raise ValueError('No verified multi-session localization')
    final=np.array(poses);np.savez_compressed(output/'trajectory.npz',frame_ids=ids,timestamps_s=times,
        world_from_camera=final,raw_world_from_camera=final,keyframe_indices=np.arange(len(final)),keyframe_optimized=final,
        initial_world_from_camera=final[0],intrinsics=k)
    record=dict(schema='go2w_multisession_localization_v1',input_frames=len(target['frames'][::step]),valid_frames=len(ids),
        failed_frames=failures,pose_quality=rows,reference_capture=ref['source'],source=target['source'],
        reference_trajectory_sha256=sha256(reference_trajectory/'trajectory.npz'),source_export_sha256=sha256(processed/'export_manifest.json'),
        track_coverage=len(ids)/len(target['frames'][::step]),query_step=step,reference_step=reference_step,
        uses_other_capture_for_pose=True,reference_ground_truth=False,raw_odom_origins_concatenated=False,
        pose_interpolation_performed=False,gt_accuracy_measured=False,elapsed_s=time.perf_counter()-started,
        trajectory_sha256=sha256(output/'trajectory.npz'))
    atomic_json(output/'pose_manifest.json',record);return record
