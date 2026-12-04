"""Audit the high-camera blind-area hypothesis without turning unknown to free."""
import json
from pathlib import Path
import cv2,numpy as np
from .io import atomic_json,sha256
from .surface_visibility import classify_surface_points,VISIBILITY_NAMES
from .odometry import camera_extrinsic


def audit(profiles,support,output):
    profiles,support,output=map(Path,[profiles,support,output]);output.mkdir(parents=True,exist_ok=False)
    profile=json.loads(profiles.read_text());K=np.asarray(profile['profiles']['indoor']['intrinsics']);s=np.load(support)
    centers=s['centers'];height=float(s['body_floor_height_m'])
    keep=(centers[:,0]>6)&(centers[:,0]<10)&(centers[:,1]>-68)&(centers[:,1]<-51)
    indices=np.flatnonzero(keep);points=centers[indices]-[0,0,height]
    counts=np.zeros((len(points),2,len(VISIBILITY_NAMES)),int);witness=[{'outgoing':[],'return':[]} for _ in points]
    rows=sorted([r for d in profile['profiles'].values() for r in d['frames']],key=lambda r:r['elapsed_s']);chosen=[]
    for r in rows:
        if not(165<=r['elapsed_s']<=200 or 765<=r['elapsed_s']<=805):continue
        if not chosen or r['elapsed_s']-chosen[-1]['elapsed_s']>=.2:chosen.append(r)
    E=camera_extrinsic(profile['source']);blind=[]
    for r in chosen:
        T=np.asarray(r['world_from_camera']);d=cv2.imread(r['depth'],-1)*.001
        if 'quality_mask' in r:d[cv2.imread(r['quality_mask'],0)>0]=0
        status=classify_surface_points(points,d,K,T);phase=0 if r['elapsed_s']<707 else 1
        counts[np.arange(len(points)),phase,status]+=1
        for i in np.flatnonzero(status==3):
            key='outgoing' if phase==0 else 'return'
            if len(witness[i][key])<3:witness[i][key].append(r['source_frame_id'])
        body=T@np.linalg.inv(E);camera_height=T[2,3]-(body[2,3]-height)
        bottom=np.array([0.,(399-K[1,2])/K[1,1],1.]);ray=T[:3,:3]@bottom
        near=camera_height*np.linalg.norm(ray[:2])/(-ray[2]) if ray[2]<-1e-8 and camera_height>0 else None
        blind.append(dict(source_frame_id=r['source_frame_id'],elapsed_s=r['elapsed_s'],nominal_camera_ground_height_m=float(camera_height),
            ideal_flat_ground_near_limit_m=None if near is None else float(near)))
    return_only=(counts[:,0,3]==0)&(counts[:,0,4]==0)&(counts[:,1,3]>=2)
    contradiction=(counts[:,0,4]>=3)&(counts[:,1,3]>=2)
    both=(counts[:,0,3]>=2)&(counts[:,1,3]>=2)
    np.savez_compressed(output/'visibility.npz',support_indices=indices,nominal_floor_points=points,counts=counts,return_only=return_only,return_surface_outgoing_conflict=contradiction,both_seen=both)
    ranges=[r['ideal_flat_ground_near_limit_m'] for r in blind if r['ideal_flat_ground_near_limit_m'] is not None]
    result=dict(schema='doorway_bidirectional_visibility_audit_v1',profiles_sha256=sha256(profiles),support_sha256=sha256(support),source_sha256=sha256(__file__),
        names=VISIBILITY_NAMES,cells=len(points),frames=len(chosen),return_only_without_outgoing_free_contradiction=int(return_only.sum()),
        return_surface_with_outgoing_point_depth_conflict=int(contradiction.sum()),seen_both_directions=int(both.sum()),
        median_ideal_flat_ground_blind_limit_m=float(np.median(ranges)),blind_limit=blind,witnesses=witness,
        policy='Point projection diagnostics only, NOT whole-ellipsoid free certificates. Outside FOV/unknown/occluded are distinct from contradiction. No geometry is removed.',
        interpretation='High-camera occlusion and estimated-pose/depth inconsistency can coexist. Two height layers alone cannot identify either cause. Ideal flat-ground blind limit is a nominal model, not a measured stair profile.')
    atomic_json(output/'results.json',result);return result
