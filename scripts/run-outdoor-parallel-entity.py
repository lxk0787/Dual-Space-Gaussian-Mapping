#!/usr/bin/env python3
"""Frozen U15: class-agnostic mapping, post-map vocabulary, existing evaluators."""
import argparse
import dataclasses
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=('kitti360','semantickitti','tartanground'), required=True)
    p.add_argument('--scene', default='Downtown')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--proposals', type=Path, required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--smoke-frames', type=int, choices=(0,2), default=0)
    p.add_argument('--config', type=Path, default=ROOT/'configs/benchmark/outdoor_parallel_entity_v1.json')
    a = p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu)
    os.environ.setdefault('OMP_NUM_THREADS','4')
    os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    import numpy as np
    import torch
    torch.set_num_threads(4)
    np.random.seed(0); torch.manual_seed(0)
    from gmmapro.outdoor.unified_candidate import UnifiedCandidateAdapter, validate_proposals, digest
    from gmmapro.outdoor import load_extended_benchmark_json, organized_lidar_config_from_mapping
    from gmmapro.outdoor.findanything_gt_input import record
    from gmmapro.outdoor.semantic_map import GaussianSemanticMap, GaussianSemanticConfig
    from gmmapro.outdoor.instance_tracks import CausalOutdoorInstanceTracker, OutdoorTrackConfig
    from gmmapro.outdoor.ellipsoid_instances import OnlineEllipsoidInstanceGraph, OnlineEllipsoidInstanceGraphConfig
    from gmmapro.outdoor.object_language_bank import TrackLanguageBank
    from gmmapro.outdoor.native_local_clip import NativeNACLIPLocalEncoder
    from gmmapro.outdoor.parallel_entities import ParallelEntityConfig, ParallelEntityMap
    from gmmapro.outdoor.object_support_index import ObjectSupportIndex
    from gmmapro.outdoor.proposals import load_proposal_frame
    from gmmapro.backends.gmmap_instance import load_native_module, native_config_from_camera
    config_path = a.config.resolve()
    cfg=json.loads(config_path.read_text())
    reference=load_extended_benchmark_json(config_path.parent/cfg['geometry_reference'])
    # Reuse sensor/evaluation adapters, NOT their semantic-dependent resolve_policy.
    if a.dataset=='tartanground' and a.scene!='Downtown':
        spec=importlib.util.spec_from_file_location('extra_sensor',ROOT/'scripts/run-tartanground-unified-extra.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        adapter=mod.ExtraTartanAdapter(a.scene,a.output,a.gpu,a.smoke_frames,'U7',
            ROOT/'configs/benchmark/outdoor_common_environments_v1.json')
    else:
        adapter=UnifiedCandidateAdapter(a.dataset,'U7',a.output,a.gpu,a.smoke_frames)
    adapter.candidate=cfg['candidate']
    adapter.contract=dict(candidate=cfg['candidate'],scope=adapter.scope,gt_in_mapping=False,
        vocabulary_in_identity=False,smoke_frames=a.smoke_frames, config_sha256=record(config_path)['sha256'])
    gm=dict(reference['gmmap'])
    gm['max_depth_m']=adapter.scope['max_depth_m']
    if a.dataset=='tartanground':
        gm['geometry_source']='camera_projected_depth';gm.pop('organized_lidar',None)
    else:
        gm['organized_lidar']=dict(gm['organized_lidar'],max_range_m=adapter.scope['max_depth_m'])
    data=adapter.make_dataset(organized_lidar_config_from_mapping(gm,default_max_range_m=adapter.scope['max_depth_m']))
    validate_proposals(json.loads((a.proposals/'manifest.json').read_text()),adapter.scope,data,a.proposals,a.dataset)
    build=Path('/runs/gmmap-build-covariance-audit-cuda')
    sys.path.insert(0,str(build/'python'))
    module=load_native_module()
    if build.resolve() not in Path(module.__file__).resolve().parents: raise ValueError('wrong native binding')
    native_kwargs=dict(height=data.geometry_image_size[0],width=data.geometry_image_size[1],intrinsics=data.geometry_intrinsics,
        max_depth_m=gm['max_depth_m'],num_threads=4,use_cuda=True,
        hellinger_occupied_scale=gm['hellinger_occupied_scale'],hellinger_free=gm['hellinger_free_squared'],
        hellinger_oversized=gm['hellinger_oversized_squared'],min_gaussian_length=gm['min_gaussian_length_m'],
        frame_max_scale=gm['frame_max_scale'],fusion_max_scale=gm['fusion_max_scale'],minimum_pixels=gm['minimum_pixels'],
        minimum_lines=gm['minimum_lines'],preserve_details_far_objects=gm['preserve_details_far_objects'],
        preserve_details_min_range_m=gm['preserve_details_min_range_m'],adaptive_threshold_scale=gm['adaptive_threshold_scale'],
        noise_threshold=gm['noise_threshold_m'])
    geometry_config=GaussianSemanticConfig(geometry_bounds_from_depth=True,entity_evidence_cache_policy='complete_geometry',
        candidate_components=gm['candidate_components'],support_sigma=gm['support_sigma'],
        surface_sample_spacing_m=gm['surface_sample_spacing_m'],surface_extent_sigma=gm['surface_extent_sigma'],
        surface_max_samples_per_mode=gm['surface_max_samples_per_mode'])
    entity_config=ParallelEntityConfig(**cfg['parallel_entity'])
    track_config=OutdoorTrackConfig(**cfg.get('tracker',{}))
    graph_config=OnlineEllipsoidInstanceGraphConfig()
    a.output.mkdir(parents=True)
    status=dict(status='initializing',argv=sys.argv,config=record(config_path),contract=adapter.contract,
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),seed=0,failures=[],
        git_status=subprocess.check_output(['git','status','--short'],text=True),
        upstream={name:subprocess.check_output(['git','-C',str(ROOT/'third_party'/name),'rev-parse','HEAD'],text=True).strip() for name in ('GMMap','OVI-MAP')},
        native_binding=record(module.__file__),proposal_manifest=record(a.proposals/'manifest.json'),
        device=dict(physical_index=a.gpu,cuda_device=torch.cuda.get_device_name(0),torch=torch.__version__,python=sys.version),
        source_files=[record(ROOT/name) for name in ('scripts/run-outdoor-parallel-entity.py','src/gmmapro/outdoor/parallel_entities.py',
            'src/gmmapro/outdoor/semantic_map.py','src/gmmapro/outdoor/native_local_clip.py',
            'src/gmmapro/outdoor/scene_entities.py','src/gmmapro/outdoor/instance_tracks.py',
            'src/gmmapro/outdoor/object_language_bank.py','src/gmmapro/outdoor/unified_candidate.py',
            'src/gmmapro/outdoor/owned_scene_entities.py')])
    def save(name,value): (a.output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    save('manifest.json',status)
    serial_native={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in native_kwargs.items()}
    save('config.resolved.json',dict(config=cfg,native=serial_native,geometry=dataclasses.asdict(geometry_config),
        tracker=dataclasses.asdict(track_config),graph=dataclasses.asdict(graph_config),scope=adapter.scope,
        selected_frames=list(data.selected_indices()),query_vocabulary=dict(zip(adapter.class_names,adapter.label_ids))))
    rows=[]
    try:
        encoder_cfg=dict(cfg['encoder']);encoder_cfg.pop('sliding')
        encoder=NativeNACLIPLocalEncoder(None,device='cuda',**encoder_cfg)
        encoder.sliding=True
        bank=TrackLanguageBank(minimum_observations=2,retraction_window_frames=8,feature_provenance=encoder.provenance())
        geometry=GaussianSemanticMap(module.InstanceMap(native_config_from_camera(**native_kwargs,native_module=module)),geometry_config)
        if cfg.get('backend','parallel') in ('scene_entity','scene_entity_owned'):
            from gmmapro.outdoor.scene_entities import SceneEntityMap, SceneEntityTracker, SceneEntityConfig
            scene_config=SceneEntityConfig(**cfg['scene_entity'])
            backend_type=SceneEntityMap
            if cfg['backend']=='scene_entity_owned':
                from gmmapro.outdoor.owned_scene_entities import OwnedSceneEntityMap
                backend_type=OwnedSceneEntityMap
            backend=backend_type(geometry,SceneEntityTracker(track_config,scene_config),OnlineEllipsoidInstanceGraph(graph_config),bank,encoder,entity_config,scene_config)
        else:
            backend=ParallelEntityMap(geometry,CausalOutdoorInstanceTracker(track_config),OnlineEllipsoidInstanceGraph(graph_config),bank,encoder,entity_config)
        status.update(status='mapping',encoder=encoder.provenance());save('manifest.json',status)
        torch.cuda.reset_peak_memory_stats()
        previous=time.perf_counter()
        for index,frame in enumerate(data):
            begin=time.perf_counter()
            proposal=load_proposal_frame(a.proposals/f'{frame.frame_id:06d}.npz',image_shape=frame.depth_m.shape)
            row=backend.integrate(frame,proposal.masks,index)
            torch.cuda.synchronize()
            row.update(frame_id=int(frame.frame_id),mapping_s=time.perf_counter()-begin,latency_s=time.perf_counter()-previous)
            rows.append(row)
            previous=time.perf_counter()
            if index%25==0:
                print(json.dumps(dict(frame=index,total=len(data.selected_indices()),**row)),flush=True)
                save('timing.json',rows)
        save('timing.json',rows)
        export_start=time.perf_counter()
        identity,lifecycle=backend.identity_surface()
        raw=a.output/'raw_predictions';raw.mkdir()
        np.savez_compressed(raw/'identity_surface.npz',**identity)
        # Evaluation words are introduced ONLY after the identity map is frozen.
        with torch.inference_mode(): text=encoder.encoder.encode_labels(list(adapter.class_names)).cpu().numpy()
        result=backend.query_surface(identity,text,adapter.label_ids)
        np.savez_compressed(raw/'gmmap.npz',**result)
        ellipsoids=geometry.ellipsoids()
        assert not ellipsoids['semantic_labels'].any()  # no persistent class evidence anywhere
        np.savez_compressed(raw/'gmmap_ellipsoids.npz',**ellipsoids)
        maps=a.output/'maps';maps.mkdir()
        geometry.native_map.save(str(maps/'map.gmmap'))
        bank.save(maps/'object_language_bank.npz')
        support,track_ids,_=backend.tracker.support(minimum_observation_frames=entity_config.minimum_track_views)
        if hasattr(backend.tracker,'fragment_support'):
            # Store original fragment support, not destructive root relabeling;
            # scene_entity_state.json records the reversible query-time aliases.
            support,track_ids=backend.tracker.fragment_support(minimum_observation_frames=entity_config.minimum_track_views)
        if hasattr(backend,'published_support'):
            support,track_ids=backend.published_support()
        np.savez_compressed(maps/'track_support.npz',xyz=support,track_ids=track_ids)
        if hasattr(backend.tracker,'state'):
            save('maps/scene_entity_state.json',backend.tracker.state())
        index=ObjectSupportIndex(backend.graph.spatial_support_rows(ellipsoids['component_ids'][~ellipsoids['is_free']],np.unique(track_ids)))
        index.save(maps/'object_support_index.npz',native_map=maps/'map.gmmap',language_bank=maps/'object_language_bank.npz',frame_index=len(rows)-1)
        memory={file.name:file.stat().st_size for file in maps.iterdir() if file.is_file()}
        summary=dict(frames=len(rows),snapshot_bytes=memory,total_snapshot_bytes=sum(memory.values()),
            statistics=geometry.statistics(),tracks=backend.tracker.statistics(),graph=backend.graph.statistics(),bank=bank.statistics(),
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            peak_torch_vram_bytes=torch.cuda.max_memory_allocated(),export_s=time.perf_counter()-export_start,
            instance_unlabeled_fraction=float(np.mean(identity['instance_ids']==0)),semantic_unlabeled_fraction=float(np.mean(result['labels']==0)),
            timing={key:dict(mean=float(np.mean([r[key] for r in rows])),p50=float(np.median([r[key] for r in rows])),p95=float(np.percentile([r[key] for r in rows],95)))
                    for key in ('geometry_s','tracking_s','component_evidence_s','language_s','reconciliation_s','owned_support_s','mapping_s','latency_s') if key in rows[0]})
        save('summary.json',summary);save('track_lifecycle.json',lifecycle)
        status.update(status='evaluating');save('manifest.json',status)
        status['evaluation']=adapter.evaluate(raw/'gmmap.npz',[r['frame_id'] for r in rows])
        status['status']='smoke_complete' if a.smoke_frames else 'complete'
    except BaseException as e:
        status.update(status='failed',failures=[dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc())])
        raise
    finally: save('manifest.json',status)


if __name__=='__main__':main()
