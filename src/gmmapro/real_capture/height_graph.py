"""Verified overlapping RGB-D floor planes, not a constant-height prior.

For matched coplanar patches in body coordinates n_a^T p + d_a = 0,
n_a^T t_ab + d_a - d_b = 0. A changing body/floor distance is measured, not
erased. Different treads/levels are not associated without actual 3D overlap.
"""
import json,shutil,subprocess
from pathlib import Path
import cv2,numpy as np
from scipy.spatial import cKDTree
from .io import atomic_json,sha256
from .odometry import unproject,camera_extrinsic
from .structural_graph import publish_poses,parallel_angle
from .rtabmap import read_matrix


def plane_pair_residual(A,B,normal,da,db):
    return float(np.asarray(normal)@(np.linalg.inv(A)@B)[:3,3]+da-db)


def verify_overlap(a,b,T):
    normal=T[:3,:3]@b['normal'];angle=float(np.degrees(np.arccos(np.clip(a['normal']@normal,-1,1))))
    offset=float(b['offset']-normal@T[:3,3]-a['offset'])
    if angle>5 or abs(offset)>.08:return dict(accepted=False,normal_angle_deg=angle,plane_offset_m=offset,reason='non-coplanar measured planes')
    points=b['points']@T[:3,:3].T+T[:3,3];distance=cKDTree(a['points']).query(points)[0]
    close=int((distance<.12).sum());fraction=close/max(1,len(points))
    return dict(accepted=close>=20 and fraction>=.15,normal_angle_deg=angle,plane_offset_m=offset,
        overlapping_points=close,overlap_fraction=fraction,reason='measured plane and finite RGB-D patch overlap')


def refine(processed,parent,output,binary,*,shared_indoor_planes=False):
    processed,parent,output,binary=map(Path,[processed,parent,output,binary]);output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((parent/'pose_manifest.json').read_text());measurement=json.loads((parent/'measurements.json').read_text())
    export=json.loads((processed/'export_manifest.json').read_text());frames={r['frame_id']:r for r in export['frames']}
    native=Path(manifest['source_trajectory']);z=np.load(native/'trajectory.npz');K=z['intrinsics'];E=camera_extrinsic(export['source'])
    patches={};rr,cc=np.mgrid[200:400:8,0:640:8];uv=np.c_[cc.ravel(),rr.ravel()]
    for observation in measurement['floor_observations']:
        n=int(observation['node']);nc=np.asarray(observation['normal_camera']);normal=E[:3,:3]@nc
        offset=observation['camera_height_m']-normal@E[:3,3]
        if not .3<offset<.85:continue
        r=frames[n-1];depth=cv2.imread(r['depth']['path'],-1)*.001
        depth[cv2.imread(str(processed/'quality_masks'/f'{n-1:06d}.png'),0)>0]=0
        pc=unproject(uv,depth,K);good=np.isfinite(pc).all(1)&(pc[:,2]>.4)&(pc[:,2]<5.)
        good&=abs(pc@nc+observation['camera_height_m'])<.035;pc=pc[good]
        if len(pc)<100:continue
        patches[n]=dict(normal=normal,offset=offset,points=pc@E[:3,:3].T+E[:3,3])
    constraints=[];checks=[]
    for line in (parent/'edges.tsv').read_text().splitlines():
        values=line.split();a,b,kind=map(int,values[:3]);T=read_matrix(values[3:15])
        if a not in patches or b not in patches:continue
        A,B=patches[a],patches[b];check=verify_overlap(A,B,T);checks.append(dict(a=a,b=b,type=kind,**check))
        if check['accepted']:constraints.append(('plane_pair',a,b,*A['normal'],A['offset'],B['offset'],.04))
    if len(constraints)<100:raise ValueError('Insufficient verified floor-patch associations; do not impose a height prior')
    components=[]
    if shared_indoor_planes:
        from .mapping import scene_categories
        labels=scene_categories(export['source'],[frames[n-1] for n in sorted(patches)])
        indoor={n for n,(_,kind) in zip(sorted(patches),labels) if not kind.startswith('outdoor')}
        parent_id={n:n for n in indoor}
        def find(n):
            while parent_id[n]!=n:parent_id[n]=parent_id[parent_id[n]];n=parent_id[n]
            return n
        for check in checks:
            a,b=check['a'],check['b']
            if check['accepted'] and a in indoor and b in indoor:
                a,b=find(a),find(b);parent_id[max(a,b)]=min(a,b)
        groups={}
        for n in sorted(indoor):groups.setdefault(find(n),[]).append(n)
        # Only a transitive component of independently overlapping patches can
        # share a horizontal indoor floor offset. No outdoor flatness prior.
        for anchor,members in sorted(groups.items()):
            if len(members)<4:continue
            components.append(dict(anchor=anchor,nodes=members,indoor_horizontal_assumption=True))
            for n in members[1:]:constraints.append(('plane_level',anchor,n,patches[anchor]['offset'],patches[n]['offset'],.05))
    for name in ['nodes.tsv','edges.tsv']:shutil.copy2(parent/name,output/name)
    (output/'geometry.tsv').write_text((parent/'geometry.tsv').read_text()+''.join('\t'.join(map(str,row))+'\n' for row in constraints))
    first=int((output/'nodes.tsv').read_text().split()[0])
    with (output/'optimizer.log').open('w') as log:
        subprocess.run([str(binary),str(output/'nodes.tsv'),str(output/'edges.tsv'),str(output/'geometry.tsv'),str(first),str(output/'optimized.tsv')],stdout=log,stderr=subprocess.STDOUT,check=True)
    poses=publish_poses(native,output,E);directions=[poses[w['last']][:2,3]-poses[w['first']][:2,3] for w in manifest['parallel_windows']]
    result=dict(manifest,measurement_parent=str(parent),plane_pair_count=len(constraints),plane_pair_checks=checks,
        shared_indoor_plane_components=components,outdoor_constant_height_prior=False,
        plane_pair_sigma_m=.04,plane_pair_constraint='n_a dot t_ab + d_a - d_b = 0; finite RGB-D overlap independently gated',
        constant_height_constraint=False,parallel_angle_after_deg=[float(np.degrees(parallel_angle(directions[0],v))) for v in directions[1:]],
        native_optimizer_sha256=sha256(binary),trajectory_sha256=sha256(output/'trajectory.npz'))
    atomic_json(output/'pose_manifest.json',result);atomic_json(output/'measurements.json',dict(measurement,plane_pair_checks=checks))
    return result
