"""Additional same-session RGB-D place verification for the difficult return.

Search is independent of the recorded odometry and ignores estimated height in
candidate generation. A new loop needs two distinct agreeing reference views,
bidirectional PnP/depth and cycle checks; ambiguity is not silently accepted.
"""
import json,subprocess,shutil,time
from pathlib import Path
import cv2,numpy as np
from scipy.spatial.transform import Rotation
from .io import atomic_json,sha256
from .odometry import camera_extrinsic,solve_relative,PoseConfig
from .relocalization import features
from .structural_graph import publish_poses,parallel_angle
from .rtabmap import read_matrix


def search(processed,parent,output,binary):
    processed,parent,output,binary=map(Path,[processed,parent,output,binary]);output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(2)
    cv2.setRNGSeed(0)
    source=json.loads((processed/'export_manifest.json').read_text());rows={r['frame_id']:r for r in source['frames']}
    manifest=json.loads((parent/'pose_manifest.json').read_text());native=Path(manifest['source_trajectory']);z=np.load(parent/'trajectory.npz');K=z['intrinsics'];E=camera_extrinsic(source['source'])
    index={int(f)+1:i for i,f in enumerate(z['frame_ids'])};nodes=[int(v.split()[0]) for v in (parent/'nodes.tsv').read_text().splitlines()]
    refs=[n for n in nodes if 20<=rows[n-1]['elapsed_s']<=180]
    targets=[n for n in nodes if 790<=rows[n-1]['elapsed_s']<=920][::2]
    sift=cv2.SIFT_create(nfeatures=3000,contrastThreshold=.025);cache={};flann=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=64))
    def feature(n):
        if n not in cache:cache[n]=features(rows[n-1],K,sift,processed)
        return cache[n]
    for n in refs:feature(n)
    cfg=PoseConfig(minimum_inlier_ratio=.3,loop_minimum_inliers=70)
    existing={tuple(sorted(map(int,v.split()[:2]))) for v in (parent/'edges.tsv').read_text().splitlines()}
    accepted=[];attempts=[];tick=time.perf_counter()
    for ti,n in enumerate(targets):
        target=feature(n);current=z['world_from_camera'][index[n]];ranking=[]
        if target['des'] is None:continue
        for ref in refs:
            anchor=z['world_from_camera'][index[ref]]
            if np.linalg.norm(anchor[:2,3]-current[:2,3])>10:continue
            if Rotation.from_matrix(anchor[:3,:3].T@current[:3,:3]).magnitude()>1.1:continue
            descriptor=feature(ref)['des']
            if descriptor is None:continue
            pairs=flann.knnMatch(target['des'],descriptor,k=2)
            count=sum(len(v)==2 and v[0].distance<.7*v[1].distance for v in pairs);ranking.append((-count,ref))
        solutions=[]
        for negative,ref in sorted(ranking)[:10]:
            if -negative<70:continue
            result=solve_relative(feature(ref),target,K,cfg,loop=True)
            if result is None:continue
            T,q=result
            if q['depth_agreement']<.85 or q['median_3d_residual_m']>.08:continue
            back=solve_relative(target,feature(ref),K,cfg,loop=True)
            if back is None or back[1]['depth_agreement']<.85:continue
            cycle=T@back[0]
            if np.linalg.norm(cycle[:3,3])>.05 or Rotation.from_matrix(cycle[:3,:3]).magnitude()>.03:continue
            solution=z['world_from_camera'][index[ref]]@np.linalg.inv(T);solutions.append((ref,T,q,solution))
        consistent=[]
        for a in solutions:
            witnesses=[b for b in solutions if abs(rows[b[0]-1]['elapsed_s']-rows[a[0]-1]['elapsed_s'])>=.5 and
                np.linalg.norm(a[3][:3,3]-b[3][:3,3])<.3 and Rotation.from_matrix(a[3][:3,:3].T@b[3][:3,:3]).magnitude()<.08]
            if witnesses:consistent.append(a)
        record=dict(node=n,elapsed_s=rows[n-1]['elapsed_s'],candidates_tested=min(10,len(ranking)),verified_solutions=len(solutions),consensus_solutions=len(consistent),accepted=False)
        if consistent:
            a=sorted(consistent,key=lambda v:(-v[2]['inliers'],v[0]))[0];ref,T,q,solution=a
            ambiguous=any(np.linalg.norm(other[3][:3,3]-solution[:3,3])>.5 for other in consistent)
            if not ambiguous and (ref,n) not in existing:
                # Pose graph expects body A_from_B, not PnP B_from_A.
                B=E@np.linalg.inv(T)@np.linalg.inv(E);I=np.diag([1/.06**2]*3+[1/.04**2]*3)
                accepted.append((ref,n,1,B,I));record.update(accepted=True,reference_node=ref,quality=q)
            elif ambiguous:record['reason']='Multiple geometrically verified but inconsistent places'
        attempts.append(record)
        if (ti+1)%20==0:
            atomic_json(output/'progress.json',dict(queried=ti+1,total=len(targets),new_loops=len(accepted),elapsed_s=time.perf_counter()-tick));print('return loop search',ti+1,len(targets),'new',len(accepted),flush=True)
    atomic_json(output/'search.json',dict(attempts=attempts,new_loop_count=len(accepted),gt_used=False,recorded_odom_used=False))
    if not accepted:raise ValueError('No new two-view-consensus return loops; preserve prior graph')
    shutil.copy2(parent/'nodes.tsv',output/'nodes.tsv');shutil.copy2(parent/'geometry.tsv',output/'geometry.tsv')
    (output/'edges.tsv').write_text((parent/'edges.tsv').read_text()+''.join('\t'.join(map(str,[a,b,k,*T[:3].ravel(),*I.ravel()]))+'\n' for a,b,k,T,I in accepted))
    with (output/'optimizer.log').open('w') as log:subprocess.run([str(binary),str(output/'nodes.tsv'),str(output/'edges.tsv'),str(output/'geometry.tsv'),str(min(nodes)),str(output/'optimized.tsv')],stdout=log,stderr=subprocess.STDOUT,check=True)
    poses=publish_poses(native,output,E);directions=[poses[w['last']][:2,3]-poses[w['first']][:2,3] for w in manifest['parallel_windows']]
    result=dict(manifest,measurement_parent=str(parent),additional_return_loops=len(accepted),search_sha256=sha256(output/'search.json'),
        parallel_angle_after_deg=[float(np.degrees(parallel_angle(directions[0],v))) for v in directions[1:]],trajectory_sha256=sha256(output/'trajectory.npz'),native_optimizer_sha256=sha256(binary))
    atomic_json(output/'pose_manifest.json',result);shutil.copy2(parent/'measurements.json',output/'measurements.json');return result
