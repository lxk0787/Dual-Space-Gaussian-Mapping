"""Snapshot-scoped, reversible collision overlay for contradicted supports.

This is an OFFLINE reference-pass consistency condition, not ground truth or
an online mapper. Native data, instance IDs and semantics are never edited.
"""
import json
from pathlib import Path
import cv2
import numpy as np
from .io import sha256,atomic_json
from .depth_region_free import DepthFreeFrustum


def verified_quarantine(packet,audit,profile):
    if audit['support_sigma']!=2 or audit['minimum_independent_views']<3:
        raise ValueError('Whole 2-sigma support and three distinct views required')
    rows={r['source_frame_id']:r for d in profile['profiles'].values() for r in d['frames']}
    lookup={int(v):i for i,v in enumerate(packet['component_ids'])};selected=[];used=set();frames={}
    for record in audit['records']:
        if not record['quarantine_candidate']:continue
        cid=record['component_id']
        if cid in used or cid not in lookup:raise ValueError('Duplicate or stale component ID')
        used.add(cid);i=lookup[cid]
        if packet['is_free'][i]:raise ValueError('Free components cannot be quarantined as occupied')
        if not np.array_equal(packet['means'][i],record['mean']):raise ValueError('Changed component geometry')
        proofs=record['proofs']
        if len(proofs)<audit['minimum_independent_views']:raise ValueError('Insufficient independent depth views')
        camera=[];times=[];ids=[]
        for proof in proofs:
            fid=proof['source_frame_id'];r=rows[fid];T=np.asarray(r['world_from_camera'])
            if not r['elapsed_s']<707:raise ValueError('Reference pass must precede the repeated-return map')
            if not np.array_equal(T[:3,3],proof['camera']) or r['elapsed_s']!=proof['elapsed_s']:
                raise ValueError('Changed observation pose or timestamp')
            camera.append(T[:3,3]);times.append(r['elapsed_s']);ids.append(fid)
            frames.setdefault(fid,[]).append((i,proof))
        if len(set(ids))!=len(ids):raise ValueError('Repeated view cannot vote multiple times')
        for j in range(len(proofs)):
            for k in range(j):
                if abs(times[j]-times[k])<audit['minimum_pairwise_time_s'] or np.linalg.norm(camera[j]-camera[k])<audit['minimum_view_baseline_m']:
                    raise ValueError('Insufficient viewpoint separation')
        selected.append(i)
    K=np.asarray(profile['profiles']['indoor']['intrinsics'])
    # Re-read and recheck ALL selected supports, not only audit booleans or
    # their centers. Batch by source image to avoid repeated depth I/O.
    for fid,records in sorted(frames.items()):
        row=rows[fid];digest=sha256(row['depth'])
        if any(proof['depth_sha256']!=digest for _,proof in records):raise ValueError('Changed depth observation')
        depth=cv2.imread(row['depth'],-1)*.001
        if 'quality_mask' in row:depth[cv2.imread(row['quality_mask'],0)>0]=0
        frustum=DepthFreeFrustum(depth,K,row['world_from_camera'],margin=audit['depth_margin_m'],
            relative=audit['relative_depth_margin'],pixel_padding=audit['pixel_padding'])
        ii=np.array([i for i,_ in records]);m=packet['means'][ii]
        radius=2*np.sqrt(np.diagonal(packet['covariances'][ii],axis1=1,axis2=2))+1e-6
        lo=np.minimum(m-radius,packet['bounds_min'][ii]);hi=np.maximum(m+radius,packet['bounds_max'][ii])
        if not frustum.boxes(lo,hi).all():raise ValueError('Whole support is NOT observed free in every recorded proof')
    return np.array(sorted(selected),int)


def export_overlay(source,audit_path,profile_path,output):
    source,audit_path,profile_path,output=map(Path,[source,audit_path,profile_path,output])
    audit=json.loads(audit_path.read_text());profile=json.loads(profile_path.read_text())
    if audit['map_sha256']!=sha256(source):raise ValueError('Quarantine evidence belongs to a different native snapshot')
    with np.load(source) as z:packet={k:z[k] for k in z.files}
    removed=verified_quarantine(packet,audit,profile);keep=np.ones(len(packet['means']),bool);keep[removed]=False
    output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(output/'native_geometry.npz',**{k:v[keep] for k,v in packet.items()})
    result=dict(schema='reference_depth_collision_overlay_v1',source_geometry=str(source),source_map_sha256=sha256(source),
        audit_path=str(audit_path),audit_sha256=sha256(audit_path),profiles_sha256=sha256(profile_path),
        source_sha256=sha256(__file__),derived_map_sha256=sha256(output/'native_geometry.npz'),
        quarantined_occupied=len(removed),retained_occupied=int((~packet['is_free'][keep]).sum()),
        retained_free=int(packet['is_free'][keep].sum()),quarantined_component_ids=packet['component_ids'][removed].tolist(),
        source_native_map_modified=False,free_geometry_modified=False,semantics_modified=False,
        collision_sigma=2.,reference_pass_before_s=707.,rollback='Use source_geometry; mask is snapshot-scoped, never migrate to another lineage without revalidation.',
        scope='Offline measured-reference-pass consistency candidate. Certificate applies ONLY to derived committed collision map, conditional on estimated poses/calibration. NOT physical truth or final full native-posterior certification.')
    atomic_json(output/'manifest.json',result);return result
