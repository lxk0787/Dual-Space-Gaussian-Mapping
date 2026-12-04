"""RGB-D feature odometry and geometrically verified global pose-graph loops.

This estimates trajectories; coverage/residuals are NOT ground-truth accuracy.
Failed frames are absent, never identity-filled or connected across resets.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .io import atomic_json, sha256


@dataclass(frozen=True)
class PoseConfig:
    features: int = 2400
    minimum_inliers: int = 25
    minimum_inlier_ratio: float = .20
    ratio_test: float = .72
    reprojection_pixels: float = 2.5
    maximum_depth_m: float = 12.
    depth_consistency_m: float = .12
    maximum_speed_m_s: float = 3.
    keyframe_seconds: float = .8
    keyframe_translation_m: float = .5
    keyframe_rotation_rad: float = .25
    loop_separation_s: float = 15.
    loop_candidates: int = 4
    loop_minimum_inliers: int = 55
    dense_rgbd_fallback: bool = True


def camera_extrinsic(source):
    from collections import deque
    a=json.loads((Path(source)/'analysis/analysis.json').read_text());edges={}
    for r in a['static_tf']:
        t=np.eye(4);t[:3,:3]=Rotation.from_quat(r['quaternion_xyzw']).as_matrix();t[:3,3]=r['translation']
        edges.setdefault(r['parent'],[]).append((r['child'],t))
        edges.setdefault(r['child'],[]).append((r['parent'],np.linalg.inv(t)))
    queue=deque([('base_link',np.eye(4))]);seen=set()
    while queue:
        name,t=queue.popleft()
        if name=='camera_color_optical_frame':return t
        if name in seen:continue
        seen.add(name)
        queue.extend((n,t@edge) for n,edge in edges.get(name,[]) if n not in seen)
    raise ValueError('Missing base-to-camera static chain; do not substitute body pose')


def unproject(pixels,depth,k):
    pixels=np.asarray(pixels,float);indices=np.rint(pixels).astype(int)
    indices[:,0]=np.clip(indices[:,0],0,depth.shape[1]-1);indices[:,1]=np.clip(indices[:,1],0,depth.shape[0]-1)
    z=depth[indices[:,1],indices[:,0]]
    return np.c_[(pixels[:,0]-k[0,2])*z/k[0,0],(pixels[:,1]-k[1,2])*z/k[1,1],z]


def solve_relative(source,target,k,cfg,*,loop=False):
    """T_target_camera_from_source_camera, with independent target-depth test."""
    if source['des'] is None or target['des'] is None:return None
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    matches=matcher.knnMatch(source['des'],target['des'],k=2)
    good=[a for pair in matches if len(pair)==2 for a,b in [pair] if a.distance<cfg.ratio_test*b.distance]
    if len(good)<cfg.minimum_inliers:return None
    # Unique target measurements; no multiplicity from many-to-one descriptors.
    unique={}
    for m in sorted(good,key=lambda m:(m.distance,m.queryIdx,m.trainIdx)):
        if m.trainIdx not in unique:unique[m.trainIdx]=m
    good=list(unique.values());a=np.array([m.queryIdx for m in good]);b=np.array([m.trainIdx for m in good])
    xyz=source['xyz'][a];uv=target['uv'][b];valid=(xyz[:,2]>.2)&(xyz[:,2]<cfg.maximum_depth_m)&np.isfinite(xyz).all(1)
    xyz=xyz[valid];uv=uv[valid];target_xyz=target['xyz'][b[valid]]
    if len(xyz)<cfg.minimum_inliers:return None
    cv2.setRNGSeed(0)
    ok,rvec,tvec,inliers=cv2.solvePnPRansac(xyz,uv,k,None,iterationsCount=150,
        reprojectionError=cfg.reprojection_pixels,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None:return None
    selected=inliers[:,0]
    required=cfg.loop_minimum_inliers if loop else cfg.minimum_inliers
    if len(selected)<required or len(selected)/len(xyz)<cfg.minimum_inlier_ratio:return None
    rvec,tvec=cv2.solvePnPRefineLM(xyz[selected],uv[selected],k,None,rvec,tvec)
    t=np.eye(4);t[:3,:3]=cv2.Rodrigues(rvec)[0];t[:3,3]=tvec[:,0]
    projected=xyz[selected]@t[:3,:3].T+t[:3,3];other=target_xyz[selected]
    finite=np.isfinite(other).all(1)&(other[:,2]>.2)&(other[:,2]<cfg.maximum_depth_m)
    error=np.linalg.norm(projected[finite]-other[finite],axis=1)
    if len(error)<required//2:return None
    consistent=error<cfg.depth_consistency_m+.015*other[finite,2]
    fraction=float(consistent.mean());median=float(np.median(error))
    if fraction<(.65 if loop else .5):return None
    return t,dict(inliers=len(selected),inlier_ratio=len(selected)/len(xyz),depth_agreement=fraction,
                  median_3d_residual_m=median,matches=len(xyz))


def optimize_graph(poses,edges):
    import open3d as o3d
    reg=o3d.pipelines.registration;graph=reg.PoseGraph()
    for p in poses:graph.nodes.append(reg.PoseGraphNode(p))
    for a,b,t,n,loop in edges:
        graph.edges.append(reg.PoseGraphEdge(a,b,t,np.eye(6)*min(n,200),uncertain=loop))
    reg.global_optimization(graph,reg.GlobalOptimizationLevenbergMarquardt(),
        reg.GlobalOptimizationConvergenceCriteria(),reg.GlobalOptimizationOption(
            max_correspondence_distance=.10,edge_prune_threshold=.25,preference_loop_closure=1.,reference_node=0))
    return np.asarray([n.pose for n in graph.nodes]),[float(e.confidence) for e in graph.edges]


def dense_relative(source,target,k,initial,cfg):
    """Official Open3D hybrid RGB-D odometry plus observed depth verification."""
    import open3d as o3d
    h,w=np.asarray(source['rgbd'].depth).shape
    intrinsic=o3d.camera.PinholeCameraIntrinsic(w,h,k[0,0]/2,k[1,1]/2,k[0,2]/2,k[1,2]/2)
    odom=o3d.pipelines.odometry;options=odom.OdometryOption()
    options.iteration_number_per_pyramid_level=o3d.utility.IntVector([20,10,5])
    options.depth_min=.2;options.depth_max=cfg.maximum_depth_m;options.depth_diff_max=.15
    ok,t,info=odom.compute_rgbd_odometry(source['rgbd'],target['rgbd'],intrinsic,initial,
        odom.RGBDOdometryJacobianFromHybridTerm(),options)
    if not ok or not np.isfinite(t).all():return None
    depth=np.asarray(source['rgbd'].depth);other=np.asarray(target['rgbd'].depth);kh=k.copy();kh[:2]/=2
    rr,cc=np.mgrid[0:h:4,0:w:4];pix=np.c_[cc.ravel(),rr.ravel()]
    xyz=unproject(pix,depth,kh);valid=(xyz[:,2]>.2)&(xyz[:,2]<cfg.maximum_depth_m)
    xyz=xyz[valid]@t[:3,:3].T+t[:3,3];uv=xyz@kh.T;uv=uv[:,:2]/np.maximum(uv[:,2:],1e-10)
    ij=np.rint(uv).astype(int);visible=(xyz[:,2]>.2)&(ij[:,0]>=0)&(ij[:,0]<w)&(ij[:,1]>=0)&(ij[:,1]<h)
    xyz=xyz[visible];ij=ij[visible];z=other[ij[:,1],ij[:,0]];known=z>.2
    error=np.abs(xyz[known,2]-z[known]);threshold=.12+.015*z[known]
    if len(error)<150 or np.mean(error<threshold)<.65:return None
    eig=np.linalg.eigvalsh(info)
    if eig[0]<1e-6:return None
    return t,dict(inliers=int(np.count_nonzero(error<threshold)),dense_fallback=True,
        median_depth_residual_m=float(np.median(error)),depth_agreement=float(np.mean(error<threshold)),
        information_min_eigenvalue=float(eig[0]))


def reconstruct(processed,output,*,last_time_s=None,limit=None):
    from dataclasses import asdict
    processed=Path(processed);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if (output/'trajectory.npz').exists():raise FileExistsError('Use new trajectory output, preserve previous estimates')
    manifest=json.loads((processed/'export_manifest.json').read_text());source=Path(manifest['source'])
    cfg=PoseConfig();cv2.setNumThreads(2);sift=cv2.SIFT_create(nfeatures=cfg.features,contrastThreshold=.025)
    k=np.array(manifest['calibration']['camera_info']['/camera/depth/camera_info']['k']).reshape(3,3)
    frames=[r for r in manifest['frames'] if last_time_s is None or r['elapsed_s']<=last_time_s]
    if limit:frames=frames[:limit]
    samples=[];vocabulary_frames=[]
    for row in frames[::max(1,len(frames)//80)]:
        im=cv2.imread(row['rgb']['path'],0);_,des=sift.detectAndCompute(im,None)
        if des is not None:
            samples.append(des[:200]);vocabulary_frames.append(row['frame_id'])
    if not samples:raise ValueError('No descriptors for loop vocabulary')
    descriptors=np.vstack(samples);cv2.setRNGSeed(0)
    _,_,vocabulary=cv2.kmeans(descriptors,min(128,len(descriptors)),None,
        (cv2.TERM_CRITERIA_MAX_ITER|cv2.TERM_CRITERIA_EPS,25,.01),1,cv2.KMEANS_PP_CENTERS)
    np.savez_compressed(output/'appearance_vocabulary.npz',centers=vocabulary,frame_ids=vocabulary_frames)
    word_matcher=cv2.BFMatcher(cv2.NORM_L2)
    initial=camera_extrinsic(source);keys=[];poses=[];key_frame_slots=[];edges=[];all_frames=[];all_poses=[];times=[]
    failures=[];records=[];previous=None;started=time.perf_counter();loop_records=[];pending_loops=[]
    for index,row in enumerate(frames):
        rgb=cv2.imread(row['rgb']['path']);depth=cv2.imread(row['depth']['path'],-1).astype(np.float32)*.001
        mask=np.full(depth.shape,255,np.uint8)
        clean=processed/'quality_masks'/f"{row['frame_id']:06d}.png"
        if clean.exists():mask[cv2.imread(str(clean),0)>0]=0
        gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY);kp,des=sift.detectAndCompute(gray,mask)
        uv=np.asarray([p.pt for p in kp],float).reshape(-1,2);xyz=unproject(uv,depth,k)
        import open3d as o3d
        valid_depth=depth.copy();valid_depth[mask==0]=0
        rgb_small=cv2.cvtColor(cv2.resize(rgb,(rgb.shape[1]//2,rgb.shape[0]//2)),cv2.COLOR_BGR2RGB)
        depth_small=cv2.resize(valid_depth,(rgb.shape[1]//2,rgb.shape[0]//2),interpolation=cv2.INTER_NEAREST)
        rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(rgb_small),
            o3d.geometry.Image(depth_small),depth_scale=1.,depth_trunc=cfg.maximum_depth_m,convert_rgb_to_intensity=True)
        current=dict(uv=uv,xyz=xyz,des=des,time=row['elapsed_s'],frame_id=row['frame_id'],rgbd=rgbd)
        if previous is None:
            p=initial.copy();quality=dict(initialized=True)
        else:
            p=None;quality=None
            references=[previous]+[v for v in keys[-8:][::-1] if v['frame_id']!=previous['frame_id']]
            for ref in references:
                result=solve_relative(ref,current,k,cfg)
                if result is None:continue
                rel,quality=result;candidate=ref['pose']@np.linalg.inv(rel)
                dt=current['time']-previous['time']
                if dt<=0:raise ValueError('Non-increasing image time')
                speed=np.linalg.norm(candidate[:3,3]-previous['pose'][:3,3])/dt
                angle=Rotation.from_matrix(previous['pose'][:3,:3].T@candidate[:3,:3]).magnitude()/dt
                if speed>cfg.maximum_speed_m_s or angle>4.:continue
                p=candidate;quality.update(reference=ref['frame_id'],speed_m_s=float(speed));break
            if p is None and cfg.dense_rgbd_fallback and current['time']-previous['time']<.5:
                result=dense_relative(previous,current,k,np.eye(4),cfg)
                if result is not None:
                    rel,q=result;candidate=previous['pose']@np.linalg.inv(rel)
                    dt=current['time']-previous['time']
                    speed=np.linalg.norm(candidate[:3,3]-previous['pose'][:3,3])/dt
                    angle=Rotation.from_matrix(previous['pose'][:3,:3].T@candidate[:3,:3]).magnitude()/dt
                    if speed<=cfg.maximum_speed_m_s and angle<=4.:
                        p=candidate;quality=dict(q,reference=previous['frame_id'],speed_m_s=float(speed))
            if p is None:
                failures.append(dict(frame_id=row['frame_id'],elapsed_s=row['elapsed_s'],reason='No geometrically validated pose'))
                if (index+1)%100==0:print('pose',source.name,index+1,'failed',len(failures),flush=True)
                continue
        current['pose']=p;previous=current
        all_frames.append(row['frame_id']);all_poses.append(p);times.append(row['elapsed_s'])
        records.append(dict(frame_id=row['frame_id'],elapsed_s=row['elapsed_s'],**quality))
        new=not keys
        if keys:
            relative=np.linalg.inv(keys[-1]['pose'])@p
            new=(current['time']-keys[-1]['time']>=cfg.keyframe_seconds or
                 np.linalg.norm(relative[:3,3])>=cfg.keyframe_translation_m or
                 Rotation.from_matrix(relative[:3,:3]).magnitude()>=cfg.keyframe_rotation_rad)
        if new:
            ni=len(keys)
            if ni:edges.append((ni-1,ni,np.linalg.inv(p)@keys[-1]['pose'],quality.get('inliers',25),False))
            if des is not None:
                words=[m.trainIdx for m in word_matcher.match(des,vocabulary)]
                hist=np.sqrt(np.bincount(words,minlength=len(vocabulary)).astype(float));hist/=max(np.linalg.norm(hist),1e-12)
            else:hist=np.zeros(len(vocabulary))
            current['hist']=hist
            eligible=[i for i,key in enumerate(keys) if current['time']-key['time']>=cfg.loop_separation_s]
            if eligible:
                similarities=np.array([keys[i]['hist']@hist for i in eligible])
                choices=[]
                for j in np.argsort(-similarities,kind='stable'):
                    if all(abs(keys[eligible[j]]['time']-keys[eligible[v]]['time'])>4 for v in choices):choices.append(j)
                    if len(choices)==cfg.loop_candidates:break
                for j in choices:
                    ki=eligible[j]
                    result=solve_relative(keys[ki],current,k,cfg,loop=True)
                    if result is None:continue
                    rel,q=result;correction=keys[ki]['pose']@np.linalg.inv(rel)@np.linalg.inv(p)
                    confirmed=False
                    for old in pending_loops[-40:]:
                        if not .4<=current['time']-old['target_time']<=6:continue
                        if abs(keys[ki]['time']-old['source_time'])>6:continue
                        view=np.linalg.inv(old['target_pose'])@p
                        if np.linalg.norm(view[:3,3])<.15 and Rotation.from_matrix(view[:3,:3]).magnitude()<.1:continue
                        delta=np.linalg.inv(old['correction'])@correction
                        if np.linalg.norm(delta[:3,3])<.35 and Rotation.from_matrix(delta[:3,:3]).magnitude()<.15:
                            confirmed=True;break
                    pending_loops.append(dict(target_time=current['time'],source_time=keys[ki]['time'],correction=correction,target_pose=p))
                    if not confirmed:continue
                    edges.append((ki,ni,rel,q['inliers'],True))
                    loop_records.append(dict(source_frame=keys[ki]['frame_id'],target_frame=current['frame_id'],
                        source_node=ki,target_node=ni,appearance=float(similarities[j]),**q))
            keys.append(current);poses.append(p);key_frame_slots.append(len(all_frames)-1)
        if (index+1)%100==0:
            atomic_json(output/'progress.json',dict(processed=index+1,total=len(frames),valid=len(all_frames),
                failed=len(failures),keyframes=len(keys),verified_loop_candidates=len(loop_records),elapsed_s=time.perf_counter()-started))
            print('pose',source.name,index+1,'valid',len(all_frames),'loops',len(loop_records),flush=True)
    if not len(all_frames):raise ValueError('No poses')
    optimized,confidence=optimize_graph(poses,edges)
    raw=np.asarray(all_poses);corrections=optimized@np.linalg.inv(np.asarray(poses));kt=np.array(times)[key_frame_slots]
    if len(keys)>1:
        rotations=Slerp(kt,Rotation.from_matrix(corrections[:,:3,:3]))(np.clip(times,kt[0],kt[-1])).as_matrix()
        translations=np.column_stack([np.interp(times,kt,corrections[:,j,3]) for j in range(3)])
        c=np.repeat(np.eye(4)[None],len(raw),0);c[:,:3,:3]=rotations;c[:,:3,3]=translations
        final=c@raw
    else:final=raw
    np.savez_compressed(output/'trajectory.npz',frame_ids=np.array(all_frames),timestamps_s=np.array(times),
        world_from_camera=final,raw_world_from_camera=raw,keyframe_indices=np.array(key_frame_slots),
        keyframe_optimized=optimized,initial_world_from_camera=initial,intrinsics=k)
    edges_json=[dict(source=a,target=b,transformation=t.tolist(),inliers=n,loop=loop,optimized_confidence=confidence[i]) for i,(a,b,t,n,loop) in enumerate(edges)]
    result=dict(schema='go2w_feature_dense_pose_graph_v2',config=asdict(cfg),source_manifest_sha256=sha256(processed/'export_manifest.json'),
        source=str(source),processed=str(processed),input_frames=len(frames),valid_frames=len(all_frames),failed_frames=failures,
        keyframes=len(keys),loops=loop_records,edges=edges_json,pose_quality=records,last_time_s=last_time_s,
        track_coverage=len(all_frames)/len(frames),trajectory_sha256=sha256(output/'trajectory.npz'),
        elapsed_s=time.perf_counter()-started,uses_original_odom=False,gt_accuracy_measured=False,
        loop_closure_is_offline=True,failed_frames_identity_filled=False,geometric_input='unchanged registered RGB/depth pixels; D2C calibration contract unverified')
    result['implementation_sha256']=sha256(__file__)
    atomic_json(output/'pose_manifest.json',result);return result
