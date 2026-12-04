#!/usr/bin/env python3
"""Paired three-sensor cached-observation mapping gate; GT only after export."""
import argparse
from dataclasses import replace, asdict
import hashlib
import importlib.util
import json
import os
import resource
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def record(path):
    path=Path(path)
    return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write(path,payload):
    # Optional bridge diagnostics may be undefined; predictions remain untouched.
    def ready(x):
        if isinstance(x,dict):return {k:ready(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [ready(v) for v in x]
        if isinstance(x,np.ndarray):return ready(x.tolist())
        if isinstance(x,np.generic):return ready(x.item())
        if isinstance(x,float) and not np.isfinite(x):return None
        return x
    temporary=Path(str(path)+'.tmp')
    temporary.write_text(json.dumps(ready(payload),indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def load_script(name):
    spec=importlib.util.spec_from_file_location(name.replace('-','_'),ROOT/'scripts'/f'{name}.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',choices=('semantickitti','kitti360','tartanground'),required=True)
    p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/benchmark/outdoor_v73_consensus_gate.json')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--condition',choices=('paired','control','consensus'),default='paired')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if a.condition=='paired':
        # Native CUDA stores map parameters globally; isolate maps by process.
        a.output.mkdir(parents=True)
        results=[]
        for condition in ('control','consensus'):
            command=[sys.executable,__file__,'--dataset',a.dataset,'--gpu',str(a.gpu),
                '--config',str(a.config),'--output',str(a.output/condition),'--condition',condition]
            with (a.output/f'{condition}.log').open('w') as log:
                result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
            results.append(dict(condition=condition,exit_code=result.returncode,command=command))
            write(a.output/'paired_manifest.json',results)
        if any(r['exit_code'] for r in results):raise RuntimeError('paired run failed; inspect child logs')
        return
    c=json.loads(a.config.read_text());d=c[a.dataset];ref=Path(d['reference_run'])
    frozen=json.loads((ref/'resolved_config.json').read_text());gm=frozen['gmmap'];build=Path(c['native_build'])
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID';os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu)
    sys.path.insert(0,str(build/'python'));sys.path.insert(0,'/data/external/kitti360Scripts')
    import torch
    torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0)
    from gmmapro.outdoor.config import gaussian_semantic_config_from_mapping
    from gmmapro.outdoor.lidar_geometry import organized_lidar_config_from_mapping
    from gmmapro.outdoor.semantic_map import GaussianSemanticMap, depth_to_world
    from gmmapro.outdoor.segmentation import CachedSemanticProvider,ProposalCLIPSemanticProvider
    from gmmapro.outdoor.region_local_consensus import region_local_consensus
    from gmmapro.backends.gmmap_instance import load_native_module,native_config_from_camera
    from gmmapro.outdoor.instance_tracks import CausalOutdoorInstanceTracker,OutdoorTrackConfig,OutdoorTrackObservation,OutdoorProjectionContext
    from gmmapro.outdoor.ellipsoid_instances import (OnlineEllipsoidInstanceGraph,OnlineEllipsoidInstanceGraphConfig,
        cluster_surface_instances_hierarchical_ellipsoid,HierarchicalEllipsoidInstanceConfig,merge_instance_cores_by_entity_evidence)
    from gmmapro.outdoor.proposals import load_proposal_frame,lift_proposal_masks_to_world,rasterize_stable_proposal_entities
    from gmmapro.outdoor.object_language_bank import TrackLanguageBank,TrackLanguageObservation
    organized=organized_lidar_config_from_mapping(gm,default_max_range_m=float(gm['max_depth_m']))
    common=dict(start=d['start'],end=d['end'],step=d['step'],max_depth_m=float(gm['max_depth_m']))
    if a.dataset=='semantickitti':
        from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset,SemanticKittiDatasetConfig
        from gmmapro.evaluation.semantic_kitti import OFFICIAL_CLASS_NAMES
        data=SemanticKittiDataset(SemanticKittiDatasetConfig(Path('/data/datasets/semantic_kitti'),sequence=8,organized_lidar=organized,**common))
        names=tuple(OFFICIAL_CLASS_NAMES[1:]);ids=(10,11,15,18,20,30,31,32,40,44,48,49,50,51,70,71,72,80,81)
    elif a.dataset=='kitti360':
        from gmmapro.outdoor.kitti360 import Kitti360Dataset,Kitti360DatasetConfig
        data=Kitti360Dataset(Kitti360DatasetConfig(Path('/data/datasets/kitti360'),sequence=0,organized_lidar=organized,**common))
        names=('road','sidewalk','building','wall','fence','pole','traffic light','traffic sign','vegetation','terrain','sky','person','rider','car','truck','bus','train','motorcycle','bicycle')
        ids=(7,8,11,12,13,17,19,20,21,22,23,24,25,26,27,28,31,32,33)
    else:
        from gmmapro.outdoor.tartanground import TartanGroundDataset,TartanGroundDatasetConfig
        data=TartanGroundDataset(TartanGroundDatasetConfig(Path('/data/datasets/tartanground'),scene='Downtown',output_resolution=(480,640),**common))
        names=data.class_names[1:];ids=tuple(range(1,len(names)+1))
    limit=c.get('maximum_frames',10)
    selected=list(data.selected_indices())[:limit]
    if len(selected)!=int(c.get('expected_frames',10)):raise ValueError('preregistered frame count mismatch')
    if c.get('evaluation_mode','common')=='kitti360_official' and a.dataset!='kitti360':
        raise ValueError('official KITTI evaluation requires KITTI input')
    allowed=d.get('allowed_ids',[i for n,i in zip(names,ids) if n in d.get('allowed_names',[])])
    cache=ref/'frozen_predictions';proposals=Path(d['proposals'])
    for f in selected:
        if not (cache/f'{f:06d}.npz').exists() or not (proposals/f'{f:06d}.npz').exists():
            raise FileNotFoundError(f'preregistered frame cache/proposal missing: {f}')
    a.output.mkdir(parents=True)
    manifest=dict(status='running',dataset=a.dataset,scene=d['scene'],selected_frames=selected,seed=0,
        gpu=a.gpu,gpu_status=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,utilization.gpu','--format=csv'],text=True),
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source=[record(__file__),record(ROOT/'src/gmmapro/outdoor/region_local_consensus.py'),record(a.config),record(ref/'resolved_config.json'),record(ref/'manifest.json')],
        frames=[],failures=[],scope=c['scope'],end_to_end_realtime_claim=False,
        old_frontend_rerun=False,gt_in_mapping=False)
    write(a.output/'manifest.json',manifest)
    try:
        if c.get('evaluation_mode')=='kitti360_official':
            manifest['official_adapter_source']=record(ROOT/'scripts/outdoor-consensus-kitti-official.py')
        predictor=ProposalCLIPSemanticProvider(names,proposals,ids,device='cuda',maximum_regions=48,
            region_descriptor_provider='native_shared_naclip',dense_local_completion=True,
            local_encoder_provider='native_naclip',local_encoder_sliding=True,
            local_encoder_checkpoint='/checkpoints/CLIP/ViT-B-16.pt',
            local_prompt_overrides={'trunk':'tree trunk'} if 'trunk' in names else {},
            persist_region_features=True,retain_region_class_scores=True)
        manifest['new_encoder']=predictor.feature_provenance
        old=CachedSemanticProvider(cache,int(frozen['input'].get('semantic_evidence_top_k',1)))
        module=load_native_module()
        if Path(module.__file__).resolve().parent != (build/'python').resolve():raise ValueError('wrong native binding')
        manifest['native_binding']=record(module.__file__)
        manifest['native_commit']=subprocess.check_output(['git','-C',str(ROOT/'third_party/GMMap'),'rev-parse','HEAD'],text=True).strip()
        maps={};graphs={};runtime=gaussian_semantic_config_from_mapping(gm,semantic_stride=int(frozen['input'].get('semantic_stride',1)))
        track_cfg={k:v for k,v in frozen.get('outdoor_instance_tracker',{}).items() if k in OutdoorTrackConfig.__dataclass_fields__}
        tracker=CausalOutdoorInstanceTracker(OutdoorTrackConfig(**track_cfg));bank=TrackLanguageBank(minimum_observations=2,retraction_window_frames=8,feature_provenance=predictor.feature_provenance)
        graph_cfg=frozen.get('evaluation',{}).get('online_instance_graph',{})
        graph_options={k:v for k,v in graph_cfg.items() if k in OnlineEllipsoidInstanceGraphConfig.__dataclass_fields__}
        write(a.output/'resolved_config.json',dict(source_config=frozen,consensus_gate=c,gaussian_runtime=asdict(runtime),tracker=asdict(tracker.config),target_names=names,target_ids=ids,allowed_ids=allowed))
        frame_dir=a.output/'sensor_frames';frame_dir.mkdir()
        for step,frame in enumerate(data):
            if frame.frame_id not in selected:continue
            # Tartan exposes semantic GT for its evaluator; strip it at the boundary.
            frame=replace(frame,ground_truth_labels=None)
            fid=int(frame.frame_id);start=time.perf_counter()
            base=old.predict(frame);predictor.predict(frame)
            candidate,diag=region_local_consensus(base,predictor.last_local_class_evidence,predictor.last_region_class_evidence,
                ids,allowed,c['minimum_log_ratio'],c['minimum_quality'])
            frontend_s=time.perf_counter()-start
            if not maps:
                view=frame.geometry_views[0] if frame.geometry_views else frame
                native=native_config_from_camera(height=view.depth_m.shape[0],width=view.depth_m.shape[1],
                    intrinsics=view.intrinsics,num_threads=4,use_cuda=True,native_module=module,
                    **load_script('replay-outdoor-native-geometry').native_options(gm))
                for key in (a.condition,):
                    maps[key]=GaussianSemanticMap(module.InstanceMap(native),runtime)
                    graphs[key]=OnlineEllipsoidInstanceGraph(OnlineEllipsoidInstanceGraphConfig(**graph_options))
            prop=load_proposal_frame(proposals/f'{fid:06d}.npz',image_shape=frame.depth_m.shape)
            world=depth_to_world(frame);valid=np.isfinite(frame.depth_m)&(frame.depth_m>0)
            lifted=lift_proposal_masks_to_world(prop.masks,valid,world,maximum_mask_pixels=4096,
                include_mask_pixels=tracker.config.projection_affinity_weight>0 or tracker.config.projection_rescue_only)
            assignments=tracker.update(step,[OutdoorTrackObservation(x.entity_id,x.points_world,x.mask_pixels_rc) for x in lifted],OutdoorProjectionContext(frame.intrinsics,frame.world_from_camera,frame.depth_m))
            local_to_track={x.entity_id:x.track_id for x in assignments}
            bank.update_frame(step,[TrackLanguageObservation(local_to_track[r.entity_id],r.feature,r.weight)
                for r in predictor.last_region_features if r.entity_id in local_to_track])
            entities=rasterize_stable_proposal_entities(lifted,local_to_track,frame.depth_m.shape)
            row=dict(frame_id=fid,frontend_s=frontend_s,consensus=diag,cache=record(cache/f'{fid:06d}.npz'),proposals=record(proposals/f'{fid:06d}.npz'),
                rgb_sha=hashlib.sha256(frame.rgb.tobytes()).hexdigest(),depth_sha=hashlib.sha256(frame.depth_m.tobytes()).hexdigest(),pose_sha=hashlib.sha256(frame.world_from_camera.tobytes()).hexdigest())
            for key,pred in (('control',base),('consensus',candidate)):
                if key!=a.condition:continue
                started=time.perf_counter();mapper=maps[key];mapper.integrate(frame,pred)
                graphs[key].migrate_lineage_events(mapper.last_occupied_lineage_events())
                evidence,occupied=mapper.component_entity_evidence(frame,entities)
                graphs[key].update(step,evidence,occupied_component_ids=occupied)
                row[key+'_mapping_s']=time.perf_counter()-started
            if step%int(c.get('sensor_snapshot_stride',1))==0 or fid==selected[-1]:
                np.savez_compressed(frame_dir/f'{fid:06d}.npz',depth=frame.depth_m,pose=frame.world_from_camera,intrinsics=frame.intrinsics,
                    base_labels=base.labels,candidate_labels=candidate.labels,rgb=frame.rgb)
            manifest['frames'].append(row)
            if len(manifest['frames'])%50==0:
                write(a.output/'manifest.json',manifest);print('mapped',len(manifest['frames']),flush=True)
            if len(manifest['frames'])==len(selected):break
        language=bank.save(a.output/'object_language_bank.npz');manifest['object_language_bank']=language
        manifest['maps']={}
        for key,mapper in maps.items():
            xyz,labels,confidence=mapper.surface();e=mapper.ellipsoids();occupied=~e['is_free'].astype(bool)
            assert not np.count_nonzero(e['semantic_labels'][~occupied])
            np.savez_compressed(a.output/f'{key}_ellipsoids.npz',**e)
            identity=np.zeros(len(xyz),np.int64);decoder=None
            if a.dataset!='tartanground':
                h=dict(frozen['evaluation']['hierarchical_ellipsoid'])
                h['core_radius_by_label']=tuple((int(k),float(v)) for k,v in h['core_radius_by_label'].items())
                h['structure_labels']=tuple(h.get('structure_labels',()))
                identity,decoder=cluster_surface_instances_hierarchical_ellipsoid(xyz,labels,e['means'][occupied],e['covariances'][occupied],e['semantic_labels'][occupied],
                    e['appearance_mean'][occupied],e['appearance_variance'][occupied],e['appearance_weight'][occupied],
                    instance_label_ids=tuple(frozen['evaluation'].get('instance_label_ids',(11,26))),config=HierarchicalEllipsoidInstanceConfig(**h),return_diagnostics=True)
                graph_ids=graphs[key].decode(mapper.assign_occupied_component_ids(xyz))
                identity=merge_instance_cores_by_entity_evidence(identity,labels,graph_ids)
            np.savez_compressed(a.output/f'{key}.npz',xyz=xyz,labels=labels,confidence=confidence,instance_ids=identity)
            serialized=mapper.save(a.output/key)
            manifest['maps'][key]=dict(surface=record(a.output/f'{key}.npz'),serialized=serialized,
                statistics=mapper.statistics(),identity_graph=graphs[key].statistics(),decoder=decoder)
            if c.get('evaluation_mode')=='kitti360_official':
                official=load_script('outdoor-consensus-kitti-official')
                manifest['official_surface']=official.prepare(a.output,mapper,graphs[key],frozen,xyz,labels,confidence,e)
        # No model or mapper is invoked after evaluation starts.
        manifest['status']='mapped';write(a.output/'manifest.json',manifest)
        if c.get('evaluation_mode')=='kitti360_official':
            manifest['official_evaluation']=official.evaluate(a.output,ref)
        else:
            evaluate(a,data,selected,names,ids,frame_dir,manifest)
        manifest['status']='complete'
    except Exception as error:
        manifest.update(status='failed',failures=[dict(type=type(error).__name__,message=str(error))]);raise
    finally:
        manifest['peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        manifest['peak_torch_allocated_bytes']=torch.cuda.max_memory_allocated()
        manifest['peak_torch_reserved_bytes']=torch.cuda.max_memory_reserved()
        manifest['vram_note']='PyTorch counters exclude native GMMap CUDA allocations and are not process-total VRAM'
        write(a.output/'manifest.json',manifest)


def evaluate(a,data,selected,names,ids,frame_dir,manifest):
    from gmmapro.evaluation.outdoor_common import CommonSurfaceEvaluator,OutdoorCommonProtocol,assert_comparable
    from gmmapro.evaluation.outdoor_queries import kitti360_packet
    from gmmapro.outdoor.semantic_map import SemanticFrame,depth_to_world
    engines={};rows={key:[] for key in manifest['maps']};windows={}
    for key in rows:
        with np.load(a.output/f'{key}.npz') as z:engines[key]=CommonSurfaceEvaluator(z['xyz'],z['labels'],z['instance_ids'])
    def remap(values):
        out=np.zeros(np.asarray(values).shape,np.uint16)
        for j,i in enumerate(ids,1):out[values==i]=j
        return out
    tartan={f.frame_id:f for f in data} if a.dataset=='tartanground' else {}
    query_dir=a.output/'queries';query_dir.mkdir()
    for fid in selected:
        if a.dataset=='semantickitti':
            path=Path('/runs/outdoor-common-canonical-dev100-r2/queries')/f'{fid:06d}.npz'
            with np.load(path) as z:q={k:z[k] for k in z.files}
            sources=[record(path)];things=tuple(range(1,9))
        elif a.dataset=='kitti360':
            q,meta=kitti360_packet(data,fid,window_cache=windows);sources=meta['sources']
            things=tuple(i for i,name in enumerate(names,1) if name in ('person','rider','car','truck','bus','train','motorcycle','bicycle'))
        else:
            f=tartan[fid];world=depth_to_world(f).reshape(-1,3);valid=(np.isfinite(f.depth_m)&(f.depth_m>0)).ravel()
            q=dict(query_xyz=world[valid],ranges_m=np.linalg.norm(world[valid]-f.world_from_camera[:3,3],axis=1),
                gt_semantic_raw=f.ground_truth_labels.ravel()[valid],gt_instance=np.zeros(valid.sum(),np.uint32),observed_mask=np.ones(valid.sum(),bool),static_mask=np.ones(valid.sum(),bool))
            sources=[record(data._image_path(fid,'seg','_seg.png'))];things=()
        np.savez_compressed(query_dir/f'{fid:06d}.npz',**q)
        raw=q.pop('gt_semantic_raw');reference=None
        for key,engine in engines.items():
            row=engine.evaluate(**q,gt_semantic=remap(raw),taxonomy={i:n for i,n in enumerate(names,1)},thing_ids=things,
                dataset=a.dataset,sequence=str(manifest['scene']),frame_id=fid,snapshot_last_frame=max(selected),
                protocol=OutdoorCommonProtocol(temporal_mode='retrospective',max_projection_distance_m=.5),semantic_mapping=remap)
            if reference is not None:assert_comparable(reference,row)
            reference=row
            if not things:
                for scope in row['scopes'].values():scope['instance']=None
            row['query_sources']=sources;rows[key].append(row)
    summary=load_script('evaluate-outdoor-common-semantic-dev')
    write(a.output/'scene_wise.json',rows)
    write(a.output/'aggregate.json',{key:summary.summarize(value,len(ids),bool(things)) for key,value in rows.items()})
    manifest['evaluation']=dict(queries=[record(p) for p in sorted(query_dir.glob('*.npz'))],
        aggregate=record(a.output/'aggregate.json'),source=record(ROOT/'src/gmmapro/evaluation/outdoor_common.py'),
        no_persistent_instance_gt=a.dataset=='tartanground',bootstrap95=None)


if __name__=='__main__':main()
