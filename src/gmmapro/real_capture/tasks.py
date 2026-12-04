"""Read-only map publication and object retrieval for private real captures."""
import json,sys,time
from pathlib import Path
import cv2
import numpy as np
from scipy.sparse import csr_matrix
from .io import atomic_json,sha256

QUERIES=[('blue_door','a blue door','indoor'),('laundry','clothes hanging to dry','outdoor'),
         ('courtyard_bench','a bench in an outdoor courtyard','outdoor')]


def native_geometry(path):
    sys.path.insert(0,'/runs/gmmap-build-shape-coherent-v1-cuda/python')
    from gmmapro.backends.gmmap_instance import load_native_module
    module=load_native_module();config=module.MapConfig();config.use_cuda=False
    print('Read-only native loader: constructor adaptive-depth log is NOT the recorded integration configuration; no depth integration is performed here.',flush=True)
    native=module.InstanceMap(config);native.load(str(path))
    rows=[]
    for occupied in [False,True]:rows.extend(native.query_components(np.full(3,-1e6,np.float32),np.full(3,1e6,np.float32),occupied))
    return dict(component_ids=np.array([r['component_id'] for r in rows],np.uint64),
        means=np.array([r['mean'] for r in rows],float).reshape(-1,3),
        covariances=np.array([r['covariance'] for r in rows],float).reshape(-1,3,3),
        is_free=np.array([r['is_free'] for r in rows],bool),
        mixture_weights=np.array([r['mixture_weight'] for r in rows],float),
        bounds_min=np.array([r['bounds_min'] for r in rows],float).reshape(-1,3),
        bounds_max=np.array([r['bounds_max'] for r in rows],float).reshape(-1,3))


def indoor_root(path):
    path=Path(path)
    found=list(path.glob('mapping/gmmap_ovi_instance_gmm/indoor/seed-0/serialized_map/map.gmmap'))
    if len(found)!=1:raise FileNotFoundError('Indoor serialization not ready: '+str(path))
    return found[0].parent


def validate_geometry_source(geometry,profiles):
    geometry,profiles=Path(geometry),Path(profiles)
    receipt=json.loads((geometry/'manifest.json').read_text());data=json.loads(profiles.read_text())
    expected=sorted(r['source_frame_id'] for p in data['profiles'].values() for r in p['frames'])
    if receipt['status']!='complete' or receipt['profile_sha256']!=sha256(profiles):raise ValueError('Wrong/incomplete pure geometry stream')
    if receipt['frames']!=len(expected) or [r['source_frame_id'] for r in receipt['frame_records']]!=expected:raise ValueError('Partial geometry stream cannot replace the complete scene')
    if receipt['language_used'] or receipt['instance_labels_used'] or receipt['statistics'].get('occupied_evidence_entries',0):raise ValueError('Expected independent geometry-only branch')
    if receipt['map_sha256']!=sha256(geometry/'map.gmmap'):raise ValueError('Native geometry file hash changed')
    return receipt


def publish(profiles,indoor,outdoor,output,*,geometry_override=None):
    """Export ALL native occupied/free geometry, not a re-fit object surrogate."""
    override_receipt=validate_geometry_source(geometry_override,profiles) if geometry_override is not None else None
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    data=json.loads(Path(profiles).read_text());inside=indoor_root(indoor);outside=Path(outdoor)/'mapping'
    geometry=[];receipts={}
    for i,(domain,folder) in enumerate([('indoor',inside),('outdoor',outside/'maps/gmmap')]):
        g=native_geometry(folder/'map.gmmap');g['component_ids']+=np.uint64((i+1)<<56)
        geometry.append(g)
        receipts[domain]=dict(path=str(folder),native_sha256=sha256(folder/'map.gmmap'),
            native_bytes=(folder/'map.gmmap').stat().st_size,occupied=int((~g['is_free']).sum()),free=int(g['is_free'].sum()),
            serialized_files={str(p.relative_to(folder)):p.stat().st_size for p in sorted(folder.rglob('*')) if p.is_file()},
            all_saved_map_directory_bytes=sum(p.stat().st_size for p in folder.rglob('*') if p.is_file()))
    merged={k:np.concatenate([g[k] for g in geometry]) for k in geometry[0]}
    planning_receipt=None
    if geometry_override is not None:
        geometry_override=Path(geometry_override);receipt=override_receipt
        np.savez_compressed(output/'domain_geometry.npz',**merged)
        merged=native_geometry(geometry_override/'map.gmmap');merged['component_ids']+=np.uint64(3<<56)
        planning_receipt=dict(source=str(geometry_override),source_manifest_sha256=sha256(geometry_override/'manifest.json'),
            source_config_sha256=sha256(geometry_override/'config.resolved.json'),map_sha256=sha256(geometry_override/'map.gmmap'),
            native_bytes=(geometry_override/'map.gmmap').stat().st_size,occupied=int((~merged['is_free']).sum()),free=int(merged['is_free'].sum()),
            geometry_only=True,labels_or_language_used=False,frames=receipt['frames'],elapsed_s=receipt['elapsed_s'],
            peak_rss_bytes=receipt['peak_rss_bytes'],options=receipt['options'],
            serialized_scope='Native map; replay input/lineage journals are separate research artifacts, not embedded map bytes')
    np.savez_compressed(output/'native_geometry.npz',**merged)
    # Deterministic sensor surface for context ONLY; no mesh/GT is fabricated.
    points=[];colors=[]
    for domain,profile in data['profiles'].items():
        K=np.array(profile['intrinsics']);h,w=profile['image_size'];rr,cc=np.mgrid[0:h:6,0:w:6]
        for r in profile['frames'][::3]:
            depth=cv2.imread(r['depth'],-1)[::6,::6]*.001;rgb=cv2.cvtColor(cv2.imread(r['rgb']),cv2.COLOR_BGR2RGB)[::6,::6]
            good=(depth>.2)&(depth<12);z=depth[good];xy=np.c_[(cc[good]-K[0,2])*z/K[0,0],(rr[good]-K[1,2])*z/K[1,1],z]
            T=np.array(r['world_from_camera']);points.append(xy@T[:3,:3].T+T[:3,3]);colors.append(rgb[good])
    xyz=np.concatenate(points);rgb=np.concatenate(colors)
    _,keep=np.unique(np.floor(xyz/.03).astype(np.int64),axis=0,return_index=True);keep=np.sort(keep)
    np.savez_compressed(output/'observed_surface.npz',xyz=xyz[keep],rgb=rgb[keep])
    import open3d as o3d
    cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(xyz[keep]);cloud.colors=o3d.utility.Vector3dVector(rgb[keep]/255.)
    o3d.io.write_point_cloud(str(output/'observed_surface.ply'),cloud,write_ascii=False,compressed=True)
    result=dict(schema='go2w_task_map_v1',profiles=str(profiles),profiles_sha256=sha256(profiles),indoor=str(inside),outdoor=str(outside),
        native=receipts,native_geometry_sha256=sha256(output/'native_geometry.npz'),surface_points=len(keep),surface_voxel_m=.03,
        planning_geometry=planning_receipt,semantic_native_geometry='domain_geometry.npz' if geometry_override is not None else 'native_geometry.npz',
        ground_truth_available=False,domain_identity_namespaces_separate=True,free_has_language=False,
        note='Pure native geometry integrates the complete chronological depth stream across domains; semantic maps stay separate for identity/language, not planner obstacles.' if geometry_override is not None else
            'Domain maps share estimated world poses; duplicate boundary geometry is retained, not silently re-fitted.')
    atomic_json(output/'manifest.json',result);return result


def load_objects(manifest,domain):
    if domain=='indoor':
        from gmmapro.evaluation.gmm_compression import load_model,_covariances_from_records
        folder=Path(manifest['indoor']);table=np.load(folder/'object_table.npz');model=load_model(folder/'lineage_instance_gmm.bin')
        ids=table['instance_ids'];features=table['semantic_embeddings'].copy();records=model.records
        def support(obj):
            sel=records['label']==obj
            return records['mean'][sel].astype(float),_covariances_from_records(records[sel]),records['weight'][sel].astype(float)
        provenance=dict(provider='official OVI SigLIP',checkpoint='/checkpoints/huggingface/google/siglip-large-patch16-384')
        support.spatial={int(i):dict(center=c.tolist(),source='frozen indoor object table') for i,c in zip(ids,table['centroids']) if np.isfinite(c).all()}
        # Reuse EXACT official final selected views/visibility aggregation,
        # rather than silently substituting an online running feature buffer.
        import pickle
        from gmmapro.semantics import aggregate_object_features
        candidates=list(folder.parent.glob('cropformer_inst/inst_sem_siglip-l-16-384_*.pkl'))
        if len(candidates)!=1:raise ValueError('Exactly one official final indoor semantic artifact required')
        with candidates[0].open('rb') as f:semantics=pickle.load(f)
        config=json.loads((folder.parent/'launcher.resolved.json').read_text());policy=config['semantic_aggregation_policy']
        for i,obj in enumerate(ids):
            row=semantics.get(int(obj));features[i]=0
            if row is not None and len(row['frame_id'])>=2:
                features[i]=aggregate_object_features(np.asarray(row['feat'])[-8:],np.asarray(row['vis_area'])[-8:],policy=policy).numpy()
        provenance.update(aggregation_policy=policy,selected_view_tail=8,official_semantic_artifact=str(candidates[0]),official_semantic_sha256=sha256(candidates[0]))
        support.history=semantics
    else:
        from gmmapro.outdoor.object_language_bank import TrackLanguageBank
        folder=Path(manifest['outdoor']);bank=TrackLanguageBank.load(folder/'maps/gmmap/object_language_bank.npz')
        z=np.load(folder/'field_map/field_query.npz');ids=z['feature_ids'];features=z['features'];objects=z['query_objects']
        mass=csr_matrix((z['query_mass'],z['query_columns'],z['query_indptr']),shape=(len(z['component_ids']),len(objects))).tocsc()
        means=z['means'];cov=z['covariance'];index={int(obj):i for i,obj in enumerate(objects)}
        def support(obj):
            if obj not in index:return np.empty((0,3)),np.empty((0,3,3)),np.empty(0)
            c=index[obj];a,b=mass.indptr[c:c+2];rows=mass.indices[a:b];weights=mass.data[a:b]
            good=weights>0;rows=rows[good]
            return means[rows],cov[rows],weights[good]
        provenance=bank.feature_provenance
        spatial=np.load(folder/'maps/gmmap/object_language_bank.npz')
        support.spatial={int(i):dict(center=c.tolist(),bounds_min=lo.tolist(),bounds_max=hi.tolist(),points=int(n),
            source='frozen tracker accumulated lifted observations, not a Gaussian center')
            for i,c,lo,hi,n in zip(spatial['track_ids'],spatial['spatial_centroids'],spatial['spatial_aabb_min'],spatial['spatial_aabb_max'],spatial['spatial_point_counts'])
            if n>0 and np.isfinite(c).all()}
    return ids,features,support,provenance


def encode(provenance,texts,domain,device):
    if domain=='outdoor':
        from gmmapro.outdoor.language_query import encode_queries
        return encode_queries(provenance,texts,device=device)
    import torch
    from transformers import AutoProcessor,AutoModel
    checkpoint=provenance['checkpoint'];processor=AutoProcessor.from_pretrained(checkpoint,local_files_only=True)
    model=AutoModel.from_pretrained(checkpoint,local_files_only=True).to(device).eval()
    with torch.inference_mode():v=model.get_text_features(**processor(text=texts,padding='max_length',return_tensors='pt').to(device))
    return v.float().cpu().numpy(),texts,dict(encoder_kind='OVI SigLIP',checkpoint=checkpoint,visual_forward_performed=False)


def object_observations(means,cov,weights,profile,top_k=3,*,target_center=None):
    """Rank actual RGB-D views by front-facing depth-consistent support."""
    if not len(means) and target_center is None:return []
    order=np.argsort(-weights,kind='stable')[:512];xyz=means[order];out=[];K=np.array(profile['intrinsics']);h,w=profile['image_size']
    if target_center is not None:xyz=np.vstack([np.asarray(target_center,float).reshape(1,3),xyz])
    for r in profile['frames']:
        inv=np.linalg.inv(np.array(r['world_from_camera']));p=xyz@inv[:3,:3].T+inv[:3,3];good=p[:,2]>.2
        uv=p@K.T;uv=uv[:,:2]/np.maximum(uv[:,2:],1e-8);uv=np.rint(uv).astype(int)
        good&=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        if not good.any():continue
        rows=np.flatnonzero(good);d=cv2.imread(r['depth'],-1)*.001;obs=d[uv[rows,1],uv[rows,0]]
        # Center may be slightly behind an observed thin support, never accept
        # another surface far in front or invalid/removed depth as evidence.
        consistent=(obs>.2)&(abs(obs-p[rows,2])<.20+.02*p[rows,2]);rows=rows[consistent]
        if not len(rows):continue
        out.append(dict(frame_id=r['frame_id'],source_frame_id=r['source_frame_id'],elapsed_s=r['elapsed_s'],
            visible_components=len(rows),rgb=r['rgb'],world_from_camera=r['world_from_camera'],
            source='depth-consistent projection of decoded object support',pixels=uv[rows].tolist()))
    out.sort(key=lambda r:(-r['visible_components'],r['frame_id']));selected=[]
    for r in out:
        if all(abs(r['elapsed_s']-a['elapsed_s'])>=2 for a in selected):selected.append(r)
        if len(selected)>=top_k:break
    return selected


def projected_context_views(center,profile,top_k=3):
    """Actual nearby photos, explicitly NOT depth-verified object witnesses."""
    center=np.asarray(center,float);K=np.asarray(profile['intrinsics']);h,w=profile['image_size'];rows=[]
    for r in profile['frames']:
        inv=np.linalg.inv(np.asarray(r['world_from_camera']));p=inv[:3,:3]@center+inv[:3,3]
        if not .2<p[2]<12:continue
        uv=K@p;uv=uv[:2]/uv[2]
        if not (0<=uv[0]<w and 0<=uv[1]<h):continue
        score=float(np.linalg.norm((uv-[w/2,h/2])/[w,h])+.01*p[2])
        rows.append(dict(frame_id=r['frame_id'],source_frame_id=r['source_frame_id'],elapsed_s=r['elapsed_s'],
            rgb=r['rgb'],world_from_camera=r['world_from_camera'],projection_score=score,
            source='centroid projection only; contextual RGB, NOT verified object or unoccluded support',
            depth_consistency_verified=False))
    rows.sort(key=lambda r:(r['projection_score'],r['frame_id']));selected=[]
    for r in rows:
        if all(abs(r['elapsed_s']-v['elapsed_s'])>=2 for v in selected):selected.append(r)
        if len(selected)>=top_k:break
    return selected


def retrieval_eligibility(ids,support,*,require_support=False):
    """Navigation targets must have current geometric evidence, not just a stale centroid.

    The old policy remains available for an explicit archived ranking. This is
    a map-availability filter, never a semantic/GT correctness filter.
    """
    counts=np.asarray([len(support(int(i))[0]) for i in ids],int)
    spatial=np.asarray([int(i) in support.spatial for i in ids],bool)
    return (counts>0 if require_support else spatial|(counts>0)),counts


def retrieval_queries(queries=None):
    rows=list(QUERIES if queries is None else queries)
    if not rows or any(len(q)!=3 or not all(isinstance(v,str) and v.strip() for v in q)
        or q[2] not in ['indoor','outdoor'] or not all(c.isalnum() or c=='_' for c in q[0]) for q in rows):
        raise ValueError('Nonempty (safe unique query ID, text, indoor/outdoor) specifications required')
    if len({q[0] for q in rows})!=len(rows):raise ValueError('Duplicate retrieval query ID')
    return rows


def retrieve(task_map,*,device='cuda:0',require_support=False,output_subdir='retrieval',queries=None):
    from gmmapro.navigation.retrieval import rank_objects
    task_map=Path(task_map);manifest=json.loads((task_map/'manifest.json').read_text());profiles=json.loads(Path(manifest['profiles']).read_text())
    if Path(output_subdir).name!=output_subdir:raise ValueError('Retrieval output must be a single child folder')
    selected_queries=retrieval_queries(queries)
    folder=task_map/output_subdir;folder.mkdir(exist_ok=False);rows=[];started=time.perf_counter();availability={}
    for domain in ['indoor','outdoor']:
        domain_queries=[q for q in selected_queries if q[2]==domain]
        if not domain_queries:continue
        ids,vectors,support,provenance=load_objects(manifest,domain)
        features,prompts,receipt=encode(provenance,[q[1] for q in domain_queries],domain,device)
        eligible,counts=retrieval_eligibility(ids,support,require_support=require_support)
        availability[domain]=dict(objects=len(ids),eligible=int(eligible.sum()),without_current_support=[int(i) for i,n in zip(ids,counts) if n==0])
        atomic_json(folder/(domain+'_text_encoder.json'),dict(provenance=provenance,encoding=receipt,prompts=prompts))
        for (key,text,_),query in zip(domain_queries,features):
            ranked=rank_objects(ids,vectors,query,top_k=3,eligible=eligible)
            for rank,row in enumerate(ranked,1):
                m,c,w=support(row['object_id']);np.savez_compressed(folder/f'{key}-rank{rank}.npz',means=m,covariances=c,weights=w)
                spatial=support.spatial.get(row['object_id']);center=spatial['center'] if spatial is not None else np.average(m,axis=0,weights=w).tolist()
                observations=object_observations(m,c,w,profiles['profiles'][domain],target_center=center)
                if hasattr(support,'history') and row['object_id'] in support.history:
                    history=support.history[row['object_id']];observations=[]
                    order=np.argsort(-np.asarray(history['vis_area']),kind='stable')
                    for index in order:
                        fid=int(history['frame_id'][index]);r=profiles['profiles'][domain]['frames'][fid]
                        if any(abs(r['elapsed_s']-v['elapsed_s'])<2 for v in observations):continue
                        observations.append(dict(frame_id=fid,source_frame_id=r['source_frame_id'],elapsed_s=r['elapsed_s'],rgb=r['rgb'],
                            world_from_camera=r['world_from_camera'],bounding_box=list(map(int,history['box_2d'][index])),
                            source='official OVI selected SigLIP view; observational bbox, not GT'))
                        if len(observations)>=3:break
                row.update(rank=rank,support_components=len(m),center=center,object_spatial_metadata=spatial,
                    support_kind='object GMM' if domain=='indoor' else 'shared native parents with nonzero sparse responsibility, not complete object shape',
                    geometry=str(folder/f'{key}-rank{rank}.npz'),observations=observations)
            rows.append(dict(query_id=key,text=text,domain=domain,candidates=ranked,verified_ground_truth=False,
                decision='ranked candidate, not ground-truth identity or probability'))
    result=dict(schema='go2w_retrieval_v1',queries=rows,elapsed_s=time.perf_counter()-started,task_map_sha256=sha256(task_map/'manifest.json'),
        require_current_geometric_support=require_support,object_availability=availability,
        eligibility_note='Current support availability only; not a semantic correctness or GT filter.')
    atomic_json(folder/'results.json',result);return result
