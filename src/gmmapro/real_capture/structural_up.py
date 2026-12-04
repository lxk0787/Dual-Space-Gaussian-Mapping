"""Optional RGB-D structural-up graph constraint, not an invented IMU signal.

Only measured approximately horizontal floor/tread planes contribute. No
constant-height constraint is introduced: stairs and floor changes remain 3D.
The horizontal-structure assumption is explicit, and all candidates retained.
"""
import json,os,sqlite3,subprocess
from pathlib import Path
import cv2,numpy as np
from scipy.spatial.transform import Rotation,Slerp
from .io import atomic_json,sha256
from .odometry import unproject,camera_extrinsic
from .rtabmap import read_matrix


def align_vector(a,b):
    a=np.asarray(a,float)/np.linalg.norm(a);b=np.asarray(b,float)/np.linalg.norm(b)
    axis=np.cross(a,b);s=np.linalg.norm(axis);c=float(a@b)
    if s<1e-10:
        if c>0:return np.eye(3)
        raise ValueError('opposed structural directions are not a small correction')
    return Rotation.from_rotvec(axis/s*np.arctan2(s,c)).as_matrix()


def floor_plane(depth,K,nominal_up,seed=0):
    import open3d as o3d
    rr,cc=np.mgrid[depth.shape[0]//2:depth.shape[0]:6,0:depth.shape[1]:6]
    xyz=unproject(np.c_[cc.ravel(),rr.ravel()],depth,K)
    xyz=xyz[(xyz[:,2]>.4)&(xyz[:,2]<5.)&np.isfinite(xyz).all(1)]
    if len(xyz)<150:return None
    original=len(xyz);o3d.utility.random.seed(seed)
    for attempt in range(4):
        cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(xyz)
        if len(xyz)<150:break
        plane,inliers=cloud.segment_plane(distance_threshold=.035,ransac_n=3,num_iterations=300,probability=.999)
        plane=np.array(plane,float)
        if plane[:3]@nominal_up<0:plane=-plane
        chosen=xyz[inliers];fraction=len(chosen)/original
        if len(chosen)>=180 and fraction>=.18 and plane[:3]@nominal_up>np.cos(np.deg2rad(35)) and .35<plane[3]<1.8:
            eig=np.linalg.eigvalsh(np.cov(chosen.T))
            if eig[1]>.015:
                return dict(normal_camera=plane[:3].tolist(),camera_height_m=float(plane[3]),inliers=len(chosen),
                    fraction=fraction,median_plane_error_m=float(np.median(abs(chosen@plane[:3]+plane[3]))))
        xyz=np.delete(xyz,inliers,axis=0)
    return None


def refine(processed,trajectory,native_run,output,binary):
    processed,trajectory,native_run,output=map(Path,[processed,trajectory,native_run,output])
    output.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(2)
    e=json.loads((processed/'export_manifest.json').read_text());by_fid={r['frame_id']:r for r in e['frames']}
    z=np.load(trajectory/'trajectory.npz');fid_to_slot={int(f):i for i,f in enumerate(z['frame_ids'])};E=camera_extrinsic(e['source']);K=z['intrinsics']
    # The non-fragmented selected native runs use explicit fid+1 node IDs.
    with sqlite3.connect('file:'+str(native_run/'rtabmap.db')+'?mode=ro&immutable=1',uri=True) as db:
        node_ids=[r[0] for r in db.execute('select id from Node order by id')]
        links=db.execute('select from_id,to_id,type,transform from Link where from_id<to_id').fetchall()
    if any(n-1 not in fid_to_slot for n in node_ids):raise ValueError('Explicit native frame-ID node contract required; not a fragment database')
    nodes={n:z['world_from_camera'][fid_to_slot[n-1]].copy() for n in node_ids};constraints=[];observations=[]
    for a,b,kind,blob in links:
        if a not in nodes or b not in nodes:continue
        T=np.linalg.inv(E)@read_matrix(np.frombuffer(blob,np.float32))@E
        constraints.append((a,b,kind,T,np.diag([1/.04**2]*3+[1/.025**2]*3)))
    up_camera=E[:3,:3].T@np.array([0.,0.,1.])
    for i,n in enumerate(node_ids):
        r=by_fid[n-1];depth=cv2.imread(r['depth']['path'],-1)*.001
        bad=cv2.imread(str(processed/'quality_masks'/f'{n-1:06d}.png'),0);depth[bad>0]=0
        observed=floor_plane(depth,K,up_camera,seed=n)
        if observed is None:continue
        normal=np.array(observed['normal_camera']);T=nodes[n].copy()
        R=align_vector(T[:3,:3]@normal,np.array([0.,0.,1.]))@T[:3,:3];T[:3,:3]=R
        constraints.append((n,n,9,T,np.eye(6)))
        observations.append(dict(node_id=n,frame_id=n-1,elapsed_s=r['elapsed_s'],**observed))
        if (i+1)%100==0:print('structural up',i+1,'/',len(node_ids),'measurements',len(observations),flush=True)
    if len(observations)<30:raise ValueError('Insufficient independent floor observations; retain original candidate')
    (output/'nodes.tsv').write_text(''.join(str(n)+'\t'+'\t'.join(map(str,T[:3].ravel()))+'\n' for n,T in sorted(nodes.items())))
    (output/'edges.tsv').write_text(''.join('\t'.join(map(str,[a,b,k,*T[:3].ravel(),*I.ravel()]))+'\n' for a,b,k,T,I in constraints))
    env=dict(os.environ,LD_LIBRARY_PATH='/opt/ros/noetic/lib/x86_64-linux-gnu:/opt/ros/noetic/lib:/usr/lib/x86_64-linux-gnu')
    with (output/'optimizer.log').open('w') as log:
        subprocess.run([str(binary),str(output/'nodes.tsv'),str(output/'edges.tsv'),str(output/'optimized.tsv'),str(min(nodes))],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    opt={int(v[0]):read_matrix(v[1:]) for line in (output/'optimized.tsv').read_text().splitlines() for v in [line.split()]}
    ordered=sorted((fid_to_slot[n-1],T) for n,T in opt.items());slots=np.array([i for i,T in ordered]);values=np.array([T for i,T in ordered])
    correction=values@np.linalg.inv(z['world_from_camera'][slots]);kt=z['timestamps_s'][slots];times=z['timestamps_s']
    c=np.repeat(np.eye(4)[None],len(times),axis=0)
    c[:,:3,:3]=Slerp(kt,Rotation.from_matrix(correction[:,:3,:3]))(np.clip(times,kt[0],kt[-1])).as_matrix()
    c[:,:3,3]=np.column_stack([np.interp(times,kt,correction[:,j,3]) for j in range(3)])
    final=c@z['world_from_camera'];change=np.linalg.inv(final[0]@np.linalg.inv(E));final=change@final
    np.savez_compressed(output/'trajectory.npz',frame_ids=z['frame_ids'],timestamps_s=times,world_from_camera=final,
        raw_world_from_camera=z['world_from_camera'],keyframe_indices=slots,keyframe_optimized=change@values,
        initial_world_from_camera=final[0],intrinsics=K)
    residuals=[]
    for obs in observations:
        n=obs['node_id'];normal=np.array(obs['normal_camera'])
        if n not in opt:continue
        residuals.append(float(np.arccos(np.clip((opt[n][:3,:3]@normal)[2],-1,1))))
    parent=json.loads((trajectory/'pose_manifest.json').read_text())
    result=dict(parent,schema='go2w_visual_structural_up_v1',source_trajectory=str(trajectory),
        source_trajectory_sha256=sha256(trajectory/'trajectory.npz'),structural_up_measurements=observations,
        structural_up_assumption='approximately horizontal observed floor/tread; NOT IMU or absolute GT gravity',
        imposed_constant_height=False,native_optimizer_sha256=sha256(binary),gravity_sigma_rad=.1,
        floor_normal_residual_p50_p95_rad=np.percentile(residuals,[50,95]).tolist(),
        connected_graph_nodes=len(opt),unconnected_native_nodes=sorted(set(nodes)-set(opt)),
        trajectory_sha256=sha256(output/'trajectory.npz'))
    atomic_json(output/'pose_manifest.json',result);return result
