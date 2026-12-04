"""RGB-D-only graph revision; recording odometry is never a measurement."""
import json,os,sqlite3,subprocess
from pathlib import Path
import cv2,numpy as np
from scipy.spatial.transform import Rotation
from .io import atomic_json,sha256
from .odometry import camera_extrinsic,PoseConfig,solve_relative
from .rtabmap import read_matrix,correct_fragment_poses
from .structural_up import floor_plane
from .relocalization import features

ROOT=Path(__file__).resolve().parents[3]
WINDOWS=[('indoor_corridor',125.,167.),('outdoor_outgoing_straight',225.,259.),('outdoor_incoming_straight',715.,746.)]


def parallel_angle(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    return float(np.arccos(np.clip(abs(a@b)/(np.linalg.norm(a)*np.linalg.norm(b)),-1,1)))


def publish_poses(native_run,output,E):
    z=np.load(Path(native_run)/'trajectory.npz');lookup={int(f):i for i,f in enumerate(z['frame_ids'])}
    optimized={int(v[0]):read_matrix(v[1:]) for line in (Path(output)/'optimized.tsv').read_text().splitlines() for v in [line.split()]}
    ordered=sorted((lookup[n-1],T@E) for n,T in optimized.items());slots=np.array([i for i,T in ordered]);keyposes=np.array([T for i,T in ordered])
    final,keep=correct_fragment_poses(z['world_from_camera'],z['timestamps_s'],slots,keyposes)
    if not keep.all():raise ValueError('Refusing unanchored trajectory')
    np.savez_compressed(Path(output)/'trajectory.npz',frame_ids=z['frame_ids'],timestamps_s=z['timestamps_s'],world_from_camera=final,
        raw_world_from_camera=z['world_from_camera'],keyframe_indices=slots,keyframe_optimized=keyposes,initial_world_from_camera=final[0],intrinsics=z['intrinsics'])
    return optimized


def floor_only_variant(measurements,output,binary):
    """Exact same measured links/normals; remove human line/parallel priors."""
    import shutil
    measurements,output,binary=map(Path,[measurements,output,binary]);output.mkdir(parents=True,exist_ok=False)
    parent=json.loads((measurements/'pose_manifest.json').read_text());native_run=Path(parent['source_trajectory'])
    source=json.loads((native_run/'manifest.json').read_text())['source'];E=camera_extrinsic(source)
    for name in ['nodes.tsv','edges.tsv']:shutil.copy2(measurements/name,output/name)
    (output/'geometry.tsv').write_text(''.join(r+'\n' for r in (measurements/'geometry.tsv').read_text().splitlines() if r.startswith('floor\t')))
    first=int((output/'nodes.tsv').read_text().split()[0])
    with (output/'optimizer.log').open('w') as log:subprocess.run([str(binary),str(output/'nodes.tsv'),str(output/'edges.tsv'),str(output/'geometry.tsv'),str(first),str(output/'optimized.tsv')],stdout=log,stderr=subprocess.STDOUT,check=True)
    poses=publish_poses(native_run,output,E);windows=parent['parallel_windows']
    directions=[poses[w['last']][:2,3]-poses[w['first']][:2,3] for w in windows]
    result=dict(parent,measurement_parent=str(measurements),parallel_prior_is_user_supplied=False,
        diagnostic_windows_only=True,parallel_angle_after_deg=[float(np.degrees(parallel_angle(directions[0],v))) for v in directions[1:]],
        trajectory_sha256=sha256(output/'trajectory.npz'))
    atomic_json(output/'pose_manifest.json',result);return result


def compile_optimizer(output):
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    source=ROOT/'scripts/native/go2w_structural_graph.cpp'
    command=['g++','-std=c++14','-O2','-I/opt/ros/noetic/include','-I/usr/include/eigen3',str(source),
        '-L/opt/ros/noetic/lib/x86_64-linux-gnu','-Wl,--disable-new-dtags,-rpath,/opt/ros/noetic/lib/x86_64-linux-gnu','-lgtsam','-lboost_serialization','-ltbb','-o',str(output)]
    result=subprocess.run(command,capture_output=True,text=True)
    if result.returncode:
        atomic_json(str(output)+'.build-failed.json',dict(command=command,stderr=result.stderr,source_sha256=sha256(source)))
        raise RuntimeError('GTSAM adapter compile failed: '+result.stderr[-3000:])
    atomic_json(str(output)+'.build.json',dict(command=command,source_sha256=sha256(source),binary_sha256=sha256(output),
        library_sha256=sha256('/opt/ros/noetic/lib/x86_64-linux-gnu/libgtsam.so.4.2.0')))
    return output


def refine(processed,native_run,output,binary,*,parallel_prior=True):
    processed,native_run,output,binary=map(Path,[processed,native_run,output,binary]);output.mkdir(parents=True,exist_ok=False)
    export=json.loads((processed/'export_manifest.json').read_text());by_id={r['frame_id']:r for r in export['frames']}
    source_manifest=json.loads((native_run/'manifest.json').read_text())
    if source_manifest['uses_recorded_odom']:raise ValueError('Independent refinement rejects recorded-odom input')
    z=np.load(native_run/'trajectory.npz');lookup={int(f):i for i,f in enumerate(z['frame_ids'])};E=camera_extrinsic(export['source']);K=z['intrinsics']
    with sqlite3.connect('file:'+str(native_run/'rtabmap.db')+'?mode=ro&immutable=1',uri=True) as database:
        # RTAB stores weight=-9 intermediate images too; these have no graph
        # constraints and are NOT independent optimizable camera variables.
        node_ids=[v[0] for v in database.execute('select id from Node where weight>=0 order by id')]
        links=database.execute('select from_id,to_id,type,transform,information_matrix from Link where from_id<to_id').fetchall()
    if any(n-1 not in lookup for n in node_ids):raise ValueError('Requires explicit fid+1 graph, no concatenated local fragments')
    nodes={n:z['world_from_camera'][lookup[n-1]]@np.linalg.inv(E) for n in node_ids}
    cv2.setNumThreads(2);sift=cv2.SIFT_create(nfeatures=3000,contrastThreshold=.025);cache={};constraints=[];verification=[]
    def feature(n):
        if n not in cache:cache[n]=features(by_id[n-1],K,sift,processed)
        return cache[n]
    for i,(a,b,kind,blob,information) in enumerate(links):
        if a not in nodes or b not in nodes:continue
        T=read_matrix(np.frombuffer(blob,np.float32));I=np.frombuffer(information,np.float64).reshape(6,6)
        if kind not in [0,6]:
            matched=solve_relative(feature(a),feature(b),K,PoseConfig(loop_minimum_inliers=45),loop=True)
            accepted=matched is not None and matched[1]['depth_agreement']>=.8
            verification.append(dict(a=a,b=b,type=kind,accepted=accepted,quality=None if matched is None else matched[1]))
            if not accepted:continue
            # Input from RTAB is A_from_B. PnP returns B_from_A. Retain actual
            # native visual link but verify its direction against new matches.
            relative,q=matched;delta=np.linalg.inv(E@relative@np.linalg.inv(E))
            error=np.linalg.inv(T)@delta
            if np.linalg.norm(error[:3,3])>.3 or Rotation.from_matrix(error[:3,:3]).magnitude()>.15:
                verification[-1].update(accepted=False,reason='native visual link disagrees with independent RGB-D match');continue
        constraints.append((a,b,kind,T,I))
        if (i+1)%200==0:print('graph links',i+1,'/',len(links),'accepted',len(constraints),flush=True)
    adjacency={n:[] for n in nodes}
    for a,b,*_ in constraints:adjacency[a].append(b);adjacency[b].append(a)
    connected=set();queue=[min(nodes)]
    while queue:
        n=queue.pop()
        if n in connected:continue
        connected.add(n);queue.extend(adjacency[n])
    excluded=sorted(set(nodes)-connected);nodes={n:T for n,T in nodes.items() if n in connected};node_ids=sorted(nodes)
    constraints=[r for r in constraints if r[0] in connected and r[1] in connected]
    geometry=[];floors=[];up=E[:3,:3].T@np.array([0.,0.,1.])
    for i,n in enumerate(node_ids):
        frame=by_id[n-1];depth=cv2.imread(frame['depth']['path'],-1)*.001
        depth[cv2.imread(str(processed/'quality_masks'/f'{n-1:06d}.png'),0)>0]=0
        plane=floor_plane(depth,K,up,seed=n)
        if plane is not None:
            normal=E[:3,:3]@plane['normal_camera'];geometry.append(('floor',n,*normal,.1));floors.append(dict(node=n,**plane))
        if (i+1)%200==0:print('floor observations',i+1,'/',len(node_ids),len(floors),flush=True)
    windows=[]
    if parallel_prior:
        for name,a,b in WINDOWS:
            members=[n for n in node_ids if a<=by_id[n-1]['elapsed_s']<=b]
            if len(members)<3:raise ValueError('Insufficient measured straight-segment nodes')
            first,last=members[0],members[-1]
            if np.linalg.norm(nodes[last][:2,3]-nodes[first][:2,3])<5:raise ValueError('Degenerate user structural prior')
            windows.append(dict(name=name,time_window=[a,b],first=first,last=last,members=members))
            geometry.extend(('line',first,last,n,.3) for n in members[1:-1])
        base=windows[0]
        for w in windows[1:]:geometry.append(('parallel',base['first'],base['last'],w['first'],w['last'],float(np.sin(np.deg2rad(3)))))
    (output/'nodes.tsv').write_text(''.join(str(n)+'\t'+'\t'.join(map(str,T[:3].ravel()))+'\n' for n,T in sorted(nodes.items())))
    (output/'edges.tsv').write_text(''.join('\t'.join(map(str,[a,b,k,*T[:3].ravel(),*I.ravel()]))+'\n' for a,b,k,T,I in constraints))
    (output/'geometry.tsv').write_text(''.join('\t'.join(map(str,r))+'\n' for r in geometry))
    atomic_json(output/'measurements.json',dict(verified_loop_links=verification,floor_observations=floors,
        parallel_windows=windows,excluded_unconnected_nodes=excluded,raw_vo_frames=len(z['frame_ids']),graph_nodes=len(nodes)))
    with (output/'optimizer.log').open('w') as log:subprocess.run([str(binary),str(output/'nodes.tsv'),str(output/'edges.tsv'),str(output/'geometry.tsv'),str(min(nodes)),str(output/'optimized.tsv')],stdout=log,stderr=subprocess.STDOUT,check=True)
    optimized=publish_poses(native_run,output,E)
    directions=lambda data:[data[w['last']][:2,3]-data[w['first']][:2,3] for w in windows]
    before,after=directions(nodes),directions(optimized)
    parent=json.loads((native_run/'pose_manifest.json').read_text())
    receipt=dict(parent,schema='go2w_independent_structural_graph_v1',source_trajectory=str(native_run),recorded_odom_used=False,
        verified_loop_links=verification,floor_observations=floors,parallel_prior_is_user_supplied=parallel_prior,parallel_windows=windows,
        parallel_angle_before_deg=[float(np.degrees(parallel_angle(before[0],v))) for v in before[1:]],
        parallel_angle_after_deg=[float(np.degrees(parallel_angle(after[0],v))) for v in after[1:]],
        constant_height_constraint=False,graph_information='actual native RTAB Link matrices, [translation,rotation] permuted for GTSAM',
        native_optimizer_sha256=sha256(binary),trajectory_sha256=sha256(output/'trajectory.npz'),gt_accuracy_measured=False)
    atomic_json(output/'pose_manifest.json',receipt);return receipt
