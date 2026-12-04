"""Frozen top-ranked bench candidates, depth audit and explicit vantage tasks.

An ID is not a distinct physical bench. Depth-layer diagnostics never delete
samples from the primary coverage score or modify the native geometry.
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .io import atomic_json,sha256
from .object_support import ObservedNativeSupport,lift_mask
from .clear_targets import view_quality
from .tasks import load_objects,retrieval_eligibility
from .odometry import camera_extrinsic
from ..outdoor.proposals import load_proposal_frame
from ..navigation.retrieval import rank_objects


def depth_neighbor_consistency(depth):
    """At least 3 of 4 real neighbors agree; diagnostic only, never a mask edit."""
    depth=np.asarray(depth,float)
    if depth.ndim!=2:raise ValueError('Expected aligned 2D depth')
    valid=np.isfinite(depth)&(depth>.2)&(depth<=12.)
    count=np.zeros(depth.shape,np.uint8)
    for a,b in [(np.s_[1:,:],np.s_[:-1,:]),(np.s_[:-1,:],np.s_[1:,:]),
                (np.s_[:,1:],np.s_[:,:-1]),(np.s_[:,:-1],np.s_[:,1:])]:
        good=valid[a]&valid[b]&(abs(depth[a]-depth[b])<=.08+.015*depth[a])
        count[a]+=good
    return valid&(count>=3)


def depth_band_stats(depths,covered2,covered3,occupancy):
    depths=np.asarray(depths,float)
    if not all(np.asarray(a).shape==depths.shape for a in [covered2,covered3,occupancy]):
        raise ValueError('Depth/support/occupancy samples must align')
    edges=np.arange(.2,12.21,.25)
    hist=lambda weights:np.histogram(depths,bins=edges,weights=weights)[0].tolist()
    return dict(edges=edges.tolist(),points=hist(None),support2=hist(np.asarray(covered2,int)),
                support3=hist(np.asarray(covered3,int)),occupied=hist((np.asarray(occupancy)>.500001).astype(int)))


def group_vantage_tasks(candidates,start,*,distance=.75,height=.15):
    """Group nearby ENDPOINTS, not identities. Keep the first exact pose; no averaging."""
    if distance<=0 or height<=0:raise ValueError('Invalid endpoint grouping radius')
    groups=[]
    for c in sorted(candidates,key=lambda c:c['rank']):
        if not c.get('views'):continue
        goal=np.asarray(c['views'][0]['body_position'],float)
        group=next((g for g in groups if np.linalg.norm(goal-np.asarray(g['goal']))<=distance
                   and abs(goal[2]-g['goal'][2])<=height),None)
        if group is None:
            group=dict(query_id=f'bench_vantage_{len(groups):02d}',arrival_policy='observed_viewpoint',
                object_id=c['object_id'],start=np.asarray(start,float).tolist(),goal=goal.tolist(),
                reference_frame=c['views'][0]['frame']['source_frame_id'],member_object_ids=[],
                target_scope='estimated recorded robot vantage, NOT a physical-bench GT location')
            groups.append(group)
        group['member_object_ids'].append(c['object_id'])
        c['vantage_task_id']=group['query_id']
    return groups


def compute(output,*,top_k=30,source_root='/runs/go2w_ramp_outdoor_20261109',
            vector_cache='/runs/go2w_whole_object_retrieval_20261109/v4/text_vectors.npz'):
    if not isinstance(top_k,int) or top_k<1:raise ValueError('Positive fixed cohort size required')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    root=Path(source_root);manifest_path=root/'task-map/manifest.json';manifest=json.loads(manifest_path.read_text())
    profile=json.loads(Path(manifest['profiles']).read_text());frames={int(r['frame_id']):r for r in profile['profiles']['outdoor']['frames']}
    ids,features,support,provenance=load_objects(manifest,'outdoor')
    eligible,_=retrieval_eligibility(ids,support,require_support=True)
    with np.load(vector_cache) as z:vector=z['courtyard_bench']
    ranked=rank_objects(ids,features,vector,top_k=top_k,eligible=eligible)
    cohort=[dict(rank=i+1,object_id=int(r['object_id']),cosine=float(r['cosine']),views=[]) for i,r in enumerate(ranked)]
    config=dict(schema='go2w_bench_catalog_v1',query='a bench in an outdoor courtyard',top_k=top_k,
        cohort=[dict(rank=r['rank'],object_id=r['object_id'],cosine=r['cosine']) for r in cohort],
        sample_budget=4096,diagnostic_depth_noise_m=.08,diagnostic_relative_noise=.015,
        endpoint_group_distance_m=.75,endpoint_group_height_m=.15,
        policy='All frozen raw top-K candidates, including false/duplicate/fragment candidates. No GT or coverage-based cohort filtering.',
        source_root=str(root),vector_cache=str(vector_cache),input_sha256={str(p):sha256(p) for p in
            [manifest_path,Path(manifest['profiles']),Path(vector_cache),Path(__file__)]})
    outside=Path(manifest['outdoor']);m=json.loads((outside/'manifest.json').read_text())
    receipts={int(r['frame_id']):r for r in m['instance_proposal_manifest']['frames']};cache=Path(m['instance_proposal_cache'])
    timing_path=outside/'online_instance_timing.json';timing=json.loads(timing_path.read_text())
    for p in [timing_path,outside/'manifest.json',outside/'field_map/field_query.npz',outside/'maps/gmmap/object_language_bank.npz']:
        config['input_sha256'][str(p)]=sha256(p)
    source_map=Path(manifest['source_task_map']);sm=json.loads((source_map/'manifest.json').read_text())
    geom_path=source_map/'native_geometry.npz'
    if sha256(geom_path)!=sm['native_geometry_sha256']:raise ValueError('Changed complete native geometry')
    native_path=Path(manifest['planning_geometry']['source'])/'map.gmmap'
    if sha256(native_path)!=manifest['planning_geometry']['map_sha256']:raise ValueError('Changed complete native occupied/free model')
    config['input_sha256'].update({str(geom_path):sha256(geom_path),str(native_path):sha256(native_path)})
    atomic_json(output/'config.resolved.json',config)
    import sys
    sys.path.insert(0,'/runs/gmmap-build-shape-coherent-v1-cuda/python')
    from gmmapro.backends.gmmap_instance import load_native_module
    module=load_native_module();mc=module.MapConfig();mc.use_cuda=False;mc.num_threads=4
    native=module.InstanceMap(mc);native.load(str(native_path))
    # Constructor dataset defaults above are NOT the recorded integration parameters.
    with np.load(geom_path) as z:geom={k:z[k].copy() for k in ['component_ids','means','covariances','is_free']}
    observer=ObservedNativeSupport(geom)
    camera_to_body=np.linalg.inv(camera_extrinsic(profile['source']))
    trajectory=Path(profile['trajectory'])/'trajectory.npz'
    with np.load(trajectory) as z:start=(z['world_from_camera'][0]@camera_to_body)[:3,3]
    stats_before=native.component_statistics()
    for c in cohort:
        observer.reset();obj=c['object_id'];folder=output/f'candidate-{obj}';folder.mkdir();started=time.perf_counter()
        for r in timing:
            selected=[a for a in r['assignments'] if int(a['track_id'])==obj]
            if not selected:continue
            fid=int(r['frame_id']);frame=frames[fid];path=cache/f'{fid:06d}.npz'
            if sha256(path)!=receipts[fid]['sha256'] or sha256(frame['rgb'])!=receipts[fid]['rgb_sha256']:raise ValueError('Changed mask/RGB')
            p=load_proposal_frame(path);local=[int(a['entity_id'])-1 for a in selected];mask=np.any(p.masks[local],axis=0)
            depth=cv2.imread(frame['depth'],-1)*.001;pose=np.asarray(frame['world_from_camera'])
            points,rc=lift_mask(mask,depth,pose,np.asarray(profile['profiles']['outdoor']['intrinsics']),maximum_points=4096)
            observer.observe(fid,points)
            query=observer.index.query(points,gradients=False)
            cov3=np.diff(query.indptr)>0;cov2=np.bincount(query.rows[query.likelihood>=np.exp(-2.)],minlength=len(points))>0
            occupancy,variance=native.query_occupancy_batch(np.asarray(points,np.float32))
            coherent=depth_neighbor_consistency(depth)[rc[:,0],rc[:,1]]
            z=depth[rc[:,0],rc[:,1]];raw_image=cv2.cvtColor(cv2.imread(frame['rgb']),cv2.COLOR_BGR2RGB)
            arrays=folder/f'view-{fid}.npz'
            np.savez_compressed(arrays,points=points,pixel_rc=rc,depth=z,coherent=coherent,covered2=cov2,covered3=cov3,
                                occupancy=occupancy,variance=variance)
            n=len(points);g=int(coherent.sum());v=depth[mask&(depth>.2)&(depth<=12)]
            c['views'].append(dict(frame=frame,mask_path=str(path),mask_entities=[i+1 for i in local],mask_sha256=sha256(path),
                rgb_sha256=sha256(frame['rgb']),depth_sha256=sha256(frame['depth']),arrays=str(arrays),arrays_sha256=sha256(arrays),
                quality=view_quality(raw_image,mask,float(np.mean(p.scores[local]))),body_position=(pose@camera_to_body)[:3,3].tolist(),
                mask_pixels=int(mask.sum()),valid_depth_pixels=len(v),samples=n,covered2=int(cov2.sum()),covered3=int(cov3.sum()),
                coherent_samples=g,coherent_covered2=int((coherent&cov2).sum()),coherent_covered3=int((coherent&cov3).sum()),
                occupancy_gt_half=int((occupancy>.500001).sum()),occupancy_lt_half=int((occupancy<.499999).sum()),
                occupancy_unknown_half=int((abs(occupancy-.5)<=.000001).sum()),
                depth_quantiles=np.percentile(v,[0,5,25,50,75,95,100]).tolist() if len(v) else None,
                depth_bands=depth_band_stats(z,cov2,cov3,occupancy)))
        c['views'].sort(key=lambda v:(-v['quality']['display_score'],v['frame']['frame_id']))
        geometry=observer.result();np.savez_compressed(folder/'native_support.npz',**geometry)
        old=support(obj);np.savez_compressed(folder/'old_sparse.npz',means=old[0],covariances=old[1],weights=old[2])
        c.update(native_support=str(folder/'native_support.npz'),native_support_sha256=sha256(folder/'native_support.npz'),
            old_sparse=str(folder/'old_sparse.npz'),native_components=len(geometry['means']),old_sparse_components=len(old[0]),
            status='observed_candidate' if c['views'] else 'no_saved_mask_observations',elapsed_s=time.perf_counter()-started,
            totals={k:sum(v[k] for v in c['views']) for k in ['samples','mask_pixels','valid_depth_pixels','covered2','covered3',
                'coherent_samples','coherent_covered2','coherent_covered3','occupancy_gt_half','occupancy_lt_half','occupancy_unknown_half']})
        print('bench',c['rank'],obj,'views',len(c['views']),'native',c['native_components'],flush=True)
        atomic_json(output/'progress.json',dict(candidates=cohort))
    if native.component_statistics()!=stats_before:raise ValueError('Audit mutated native map')
    tasks=group_vantage_tasks(cohort,start)
    atomic_json(output/'tasks.json',dict(tasks=tasks,scope='Recorded body viewpoints, not object centroids; grouping does not merge physical bench identities',
                source_sha256=sha256(__file__),config_sha256=sha256(output/'config.resolved.json')))
    for p,h in config['input_sha256'].items():
        if sha256(p)!=h:raise ValueError('Input changed during audit: '+p)
    atomic_json(output/'catalog.json',dict(candidates=cohort,tasks=len(tasks),top_k=top_k,query=config['query'],
        source_sha256=sha256(__file__),original_native_geometry_unchanged=True,
        native_geometry_source=str(geom_path),native_map_source=str(native_path),
        no_new_gaussians=True,free_has_semantics=False,no_gt_available=True,
        note='Top-K candidate tracks are not a complete ground-truth physical-bench census. All candidates retained. Coherent-depth metrics are diagnostic only.'))
    print('Complete: candidates',len(cohort),'distinct vantage tasks',len(tasks),flush=True)
