"""Recover explicit local fragments using verified cross-session observations.

This is an estimated multi-session graph, not an independent SLAM benchmark.
No reset poses are published until connected through measured constraints.
"""
import json,os,sqlite3,subprocess
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .io import atomic_json,sha256
from .odometry import camera_extrinsic
from .rtabmap import read_matrix,correct_fragment_poses


def assemble(processed,fragments,localization,output,binary):
    processed,fragments,localization,output=map(Path,[processed,fragments,localization,output])
    output.mkdir(parents=True,exist_ok=False)
    export=json.loads((processed/'export_manifest.json').read_text());ext=camera_extrinsic(export['source'])
    records={int(r[0]):r for s in (fragments/'raw_poses.tsv').read_text().splitlines() for r in [s.split()] if int(r[2])}
    fids=sorted(records);raw=np.array([read_matrix(records[f][7:]) for f in fids]);lookup={f:i for i,f in enumerate(fids)}
    entries=[list(map(int,r.split())) for r in (fragments/'frame_fragments.tsv').read_text().splitlines()]
    frag={f:g for f,g,n in entries};node_to_fid={n:f for f,g,n in entries if n>0 and f in lookup}
    with sqlite3.connect('file:'+str(fragments/'rtabmap.db')+'?mode=ro&immutable=1',uri=True) as db:
        node_rows=db.execute('select id,pose from Node order by id').fetchall()
        links=db.execute('select from_id,to_id,type,transform,information_matrix from Link where from_id<to_id').fetchall()
    nodes={i:read_matrix(np.frombuffer(p,np.float32))@ext for i,p in node_rows if i in node_to_fid}
    native=[]
    # RTAB link transform is body_i <- body_j. Convert by the actual TF chain.
    for a,b,kind,p,info in links:
        if a not in nodes or b not in nodes:continue
        T=np.linalg.inv(ext)@read_matrix(np.frombuffer(p,np.float32))@ext
        # Rotation of information alone is insufficient under a translated
        # extrinsic. Use conservative declared camera-frame noise instead.
        I=np.diag([1/.04**2]*3+[1/.025**2]*3)
        native.append((a,b,kind,T,I))
    localized=np.load(localization/'trajectory.npz');loc_manifest=json.loads((localization/'pose_manifest.json').read_text())
    keyframes=np.array(sorted(node_to_fid.values()));fid_to_node={f:n for n,f in node_to_fid.items()}
    anchors=[]
    for f,T in zip(localized['frame_ids'],localized['world_from_camera']):
        f=int(f)
        if f not in lookup:continue
        near=int(keyframes[np.argmin(abs(keyframes-f))])
        if abs(near-f)>5 or frag[near]!=frag[f]:continue
        expected=T@np.linalg.inv(raw[lookup[f]])@raw[lookup[near]]
        anchors.append(dict(fid=f,node=fid_to_node[near],fragment=frag[f],pose=expected))
    if not anchors:raise ValueError('No geometrically verified cross-session anchors')
    root=max(nodes)+1;nodes[root]=np.eye(4);accepted=[];rejected=[];initial={}
    for g in sorted(set(frag.values())):
        candidates=[a for a in anchors if a['fragment']==g]
        if len(candidates)<3:continue
        corrections=np.array([a['pose']@np.linalg.inv(nodes[a['node']]) for a in candidates])
        # Reject isolated appearance aliases with a robust rigid consensus;
        # enough local VO drift is allowed, but never arbitrary mismatches.
        distance=np.linalg.norm(corrections[:,:3,3,None]-corrections[:,:3,3].T[None],axis=1)
        rotations=Rotation.from_matrix(corrections[:,:3,:3]);angles=np.array([(rotations[i].inv()*rotations).magnitude() for i in range(len(candidates))])
        scores=((distance<2.)&(angles<.35)).sum(1);best=int(np.argmax(scores));keep=(distance[best]<2.)&(angles[best]<.35)
        selected=[a for i,a in enumerate(candidates) if keep[i]]
        if len(selected)<3 or len({a['fid']//10 for a in selected})<3:continue
        initial[g]=corrections[best]
        accepted.extend(selected);rejected.extend([a['fid'] for i,a in enumerate(candidates) if not keep[i]])
    if 0 not in initial:raise ValueError('Original capture fragment has no robust global anchor')
    for n in list(nodes):
        if n==root:continue
        g=frag[node_to_fid[n]]
        if g in initial:nodes[n]=initial[g]@nodes[n]
    # At most one measured anchor per node; highest original inlier evidence.
    unique={}
    qualities={r['frame_id']:r for r in loc_manifest['pose_quality']}
    for a in accepted:
        score=qualities[a['fid']]['inliers']
        if a['node'] not in unique or score>unique[a['node']][0]:unique[a['node']]=(score,a)
    edges=native+[(root,a['node'],4,a['pose'],np.diag([1/.2**2]*3+[1/.1**2]*3)) for _,a in unique.values()]
    (output/'nodes.tsv').write_text(''.join(str(n)+'\t'+'\t'.join(map(str,T[:3].ravel()))+'\n' for n,T in sorted(nodes.items())))
    (output/'edges.tsv').write_text(''.join('\t'.join(map(str,[a,b,k,*T[:3].ravel(),*I.ravel()]))+'\n' for a,b,k,T,I in edges))
    env=dict(os.environ,LD_LIBRARY_PATH='/opt/ros/noetic/lib/x86_64-linux-gnu:/opt/ros/noetic/lib:/usr/lib/x86_64-linux-gnu')
    with (output/'optimizer.log').open('w') as log:
        subprocess.run([str(binary),str(output/'nodes.tsv'),str(output/'edges.tsv'),str(output/'optimized.tsv'),str(root)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    optimized={int(v[0]):read_matrix(v[1:]) for line in (output/'optimized.tsv').read_text().splitlines() for v in [line.split()]}
    ordered=sorted((node_to_fid[n],T) for n,T in optimized.items() if n in node_to_fid)
    slots=np.array([lookup[f] for f,T in ordered]);poses=np.array([T for f,T in ordered]);times=np.array([float(records[f][1]) for f in fids])
    final,keep=correct_fragment_poses(raw,times,slots,poses,np.array([frag[f] for f in fids]))
    residuals=[]
    for a,b,k,T,I in edges:
        if a not in optimized or b not in optimized:continue
        err=np.linalg.inv(T)@np.linalg.inv(optimized[a])@optimized[b]
        residuals.append(dict(a=a,b=b,kind=k,translation_m=float(np.linalg.norm(err[:3,3])),rotation_rad=float(Rotation.from_matrix(err[:3,:3]).magnitude())))
    before=np.cumsum(keep)-1
    np.savez_compressed(output/'trajectory.npz',frame_ids=np.array(fids)[keep],timestamps_s=times[keep],world_from_camera=final[keep],raw_world_from_camera=raw[keep],
        keyframe_indices=before[slots],keyframe_optimized=poses,intrinsics=np.array(export['calibration']['camera_info']['/camera/depth/camera_info']['k']).reshape(3,3))
    record=dict(schema='go2w_multisession_fragment_graph_v1',source=export['source'],input_frames=len(records),valid_frames=int(keep.sum()),
        failed_frames=[dict(frame_id=f,reason='null F2M pose or unanchored local fragment') for f in [r['frame_id'] for r in export['frames']] if f not in set(np.array(fids)[keep])],
        reference_localization=str(localization),uses_other_capture_for_pose=True,reference_ground_truth=False,gt_accuracy_measured=False,
        raw_odom_origins_concatenated=False,independent_single_session=False,anchored_fragments=sorted(initial),verified_camera_priors=len(unique),
        fragment_input=str(fragments),raw_poses_sha256=sha256(fragments/'raw_poses.tsv'),localization_sha256=sha256(localization/'trajectory.npz'),
        adapter_source_sha256=sha256(Path(__file__).resolve().parents[3]/'scripts/native/go2w_graph_optimize.cpp'),python_source_sha256=sha256(__file__),
        rejected_localizations=rejected,constraint_residuals=residuals,binary_sha256=sha256(binary),
        covariance_policy='declared conservative camera graph std: native .04m/.025rad, cross-session .2m/.1rad; not measured covariance',
        trajectory_sha256=sha256(output/'trajectory.npz'),reference_trajectory_sha256=loc_manifest['reference_trajectory_sha256'])
    atomic_json(output/'pose_manifest.json',record);return record
