"""Measured small tread support omitted by dominant-plane RANSAC.

No floor is interpolated across a gap. Local depth derivatives identify actual
horizontal surface interiors, with dynamic masks and multi-view confirmation.
This is nominal geometric support, not a gait/contact feasibility guarantee.
"""
import json
from pathlib import Path
import cv2,numpy as np
from .io import atomic_json,sha256
from .odometry import camera_extrinsic


def horizontal_samples(depth,K,T,*,stride=4):
    h,w=depth.shape;rr,cc=np.mgrid[h//2+2:h-2:stride,2:w-2:stride]
    def xyz(y,x):
        z=depth[y,x];return np.stack([(x-K[0,2])*z/K[0,0],(y-K[1,2])*z/K[1,1],z],axis=-1)
    p=xyz(rr,cc);left,right=xyz(rr,cc-2),xyz(rr,cc+2);top,bottom=xyz(rr-2,cc),xyz(rr+2,cc)
    good=(p[:,:,2]>.2)&(p[:,:,2]<5)
    for q in [left,right,top,bottom]:good&=(q[:,:,2]>.2)&(abs(q[:,:,2]-p[:,:,2])<.06+.015*p[:,:,2])
    n=np.cross(right-left,bottom-top);length=np.linalg.norm(n,axis=2);n/=np.maximum(length[:,:,None],1e-15)
    world_n=n@T[:3,:3].T;good&=(length>1e-8)&(abs(world_n[:,:,2])>=np.cos(np.deg2rad(12)))
    return p[good]@T[:3,:3].T+T[:3,3]


def complete(profiles,processed,base_support,output):
    profiles,processed,base_support,output=map(Path,[profiles,processed,base_support,output]);output.mkdir(parents=True,exist_ok=False)
    data=json.loads(profiles.read_text());export=json.loads((processed/'export_manifest.json').read_text())
    source=np.load(Path(data['trajectory'])/'trajectory.npz');pose={int(f):T for f,T in zip(source['frame_ids'],source['world_from_camera'])}
    E=camera_extrinsic(data['source']);K=np.asarray(data['profiles']['indoor']['intrinsics']);base=np.load(base_support/'ground_support.npz')
    spacing=float(base['spacing']);height=float(base['body_floor_height_m']);points=[];views=[];observations=[]
    overrides={r['source_frame_id']:r for p in data['profiles'].values() for r in p['frames']}
    # Fixed annotated building-transition windows, not semantic/GT targets or
    # a chosen successful path. Inspect both outgoing and incoming observations.
    rows=[r for r in export['frames'] if r['frame_id'] in pose and (165<=r['elapsed_s']<=200 or 765<=r['elapsed_s']<=805)]
    for i,r in enumerate(rows):
        fid=r['frame_id'];T=pose[fid];body=(T@np.linalg.inv(E))[:3,3];override=overrides.get(fid)
        dpath=override['depth'] if override else r['depth']['path'];qpath=override['quality_mask'] if override else str(processed/'quality_masks'/f'{fid:06d}.png')
        depth=cv2.imread(dpath,-1)*.001;depth[cv2.imread(qpath,0)>0]=0
        p=horizontal_samples(depth,K,T);p[:,2]+=height
        keep=(abs(p[:,2]-body[2])<=.35)&(np.linalg.norm(p[:,:2]-body[:2],axis=1)<=3.)
        p=p[keep];points.append(p);views.append(np.full(len(p),fid,int));observations.append(dict(source_frame_id=fid,points=len(p)))
        if (i+1)%100==0:print('dense tread observations',i+1,'/',len(rows),flush=True)
    p=np.concatenate(points);view=np.concatenate(views);keys=np.c_[np.floor(p[:,:2]/spacing).astype(int),np.rint(p[:,2]/.12).astype(int)]
    order=np.lexsort((view,keys[:,2],keys[:,1],keys[:,0]));keys,p,view=keys[order],p[order],view[order]
    starts=np.r_[0,np.flatnonzero(np.any(keys[1:]!=keys[:-1],axis=1))+1,len(keys)]
    merged={tuple(key):(point,int(count),'dominant measured plane') for key,point,count in zip(
        np.c_[np.floor(base['centers'][:,:2]/spacing).astype(int),np.rint(base['centers'][:,2]/.12).astype(int)],base['centers'],base['view_counts'])}
    additions=[]
    for a,b in zip(starts[:-1],starts[1:]):
        ids=np.unique(view[a:b]);key=tuple(keys[a])
        if len(ids)<3 or ids[-1]-ids[0]<5 or b-a<8 or key in merged:continue
        center=np.r_[(keys[a,:2]+.5)*spacing,np.median(p[a:b,2])]
        merged[key]=(center,len(ids),'local measured horizontal depth derivatives');additions.append(dict(key=list(map(int,key)),source_views=ids.tolist(),points=int(b-a)))
    ordered=[merged[key] for key in sorted(merged)]
    np.savez_compressed(output/'ground_support.npz',centers=np.array([r[0] for r in ordered]),view_counts=[r[1] for r in ordered],
        spacing=spacing,body_floor_height_m=height)
    result=dict(schema='measured_tread_completion_v1',base_support_sha256=sha256(base_support/'ground_support.npz'),profiles_sha256=sha256(profiles),
        source_export_sha256=sha256(processed/'export_manifest.json'),base_cells=len(base['centers']),added_cells=len(additions),cells=len(ordered),
        added_cells_observations=additions,windows_s=[[165,200],[765,805]],derivative_normal_max_tilt_deg=12,
        minimum_views=3,minimum_source_frame_span=5,actual_rgbd_observations=observations,unobserved_space_interpolated=False,
        navigation_method_tuned=False,note='Small measured treads; no dominant-plane area requirement, no gap filling, no robot actuation.')
    atomic_json(output/'manifest.json',result);return result
