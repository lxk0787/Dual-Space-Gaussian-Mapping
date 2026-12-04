"""Complete native online occupied/free branch at the frozen indoor scale.

Independent of identity/language: same selected measured depths and new poses,
chronological integration through the pinned native GMMap API, no final GMM
re-fit. The .08m source setting is copied from the actual indoor launcher,
not chosen from task success. Free never receives labels or language.
"""
import gzip,json,os,time,sys,resource
from pathlib import Path
import cv2,numpy as np
from .io import atomic_json,sha256


def indoor_native_options(launcher):
    if launcher['gmmap_config_preset']!='three_branch_indoor_v1':raise ValueError('Expected frozen best indoor geometry source')
    command=launcher['mapping'];options={}
    for name in ['hellinger_occupied_scale','hellinger_free','hellinger_oversized','min_gaussian_length','frame_max_scale',
        'fusion_max_scale','minimum_pixels','minimum_lines','adaptive_threshold_scale','noise_threshold','boundary_max_scale',
        'boundary_hellinger_scale','instance_conflict_min_confidence','instance_conflict_min_weight']:
        value=command[command.index('--gmmap_'+name)+1];options[name]=int(value) if name in ['minimum_pixels','minimum_lines'] else float(value)
    options['boundary_adaptive']='--gmmap_boundary_adaptive' in command
    options['max_depth_m']=float(command[command.index('--raycast_max_depth_m')+1]) if '--raycast_max_depth_m' in command else 50.
    return options


def run(profiles,launcher_path,output,*,gpu=None,cpu=False,prefix=None):
    profiles,launcher_path,output=map(Path,[profiles,launcher_path,output]);output.mkdir(parents=True,exist_ok=False)
    if not cpu and gpu is None:raise ValueError('Explicit physical GPU required')
    if not cpu:os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(gpu))
    sys.path.insert(0,'/runs/gmmap-build-shape-coherent-v1-cuda/python')
    from gmmapro.backends.gmmap_instance import load_native_module,native_config_from_camera
    data=json.loads(profiles.read_text());launcher=json.loads(launcher_path.read_text());options=indoor_native_options(launcher)
    rows=sorted([r for p in data['profiles'].values() for r in p['frames']],key=lambda r:r['source_frame_id'])
    if len({r['source_frame_id'] for r in rows})!=len(rows):raise ValueError('Duplicate selected frame')
    if prefix is not None:rows=rows[:prefix]
    K=np.asarray(data['profiles']['indoor']['intrinsics']);module=load_native_module()
    if not all(np.array_equal(K,np.asarray(p['intrinsics'])) and p['image_size']==[400,640] for p in data['profiles'].values()):raise ValueError('Mixed camera calibration requires a separate geometry adapter')
    config=native_config_from_camera(400,640,K,num_threads=4,use_cuda=not cpu,native_module=module,**options)
    resolved={name:getattr(config,name) for name in dir(config) if not name.startswith('_') and isinstance(getattr(config,name),(bool,int,float,str))}
    atomic_json(output/'config.resolved.json',dict(native=resolved,source_launcher=str(launcher_path),source_launcher_sha256=sha256(launcher_path),
        source_preset='three_branch_indoor_v1',semantic_or_instance_parameters_changed=False))
    native=module.InstanceMap(config);records=[];tick=time.perf_counter();event_counts={}
    with gzip.open(output/'lineage.jsonl.gz','wt',compresslevel=2) as journal:
        for index,row in enumerate(rows):
            begin=time.perf_counter();depth=cv2.imread(row['depth'],-1).astype(np.float32)*.001;T=np.asarray(row['world_from_camera'],np.float32)
            integrate=time.perf_counter();native.integrate_depth(depth,T);integration_s=time.perf_counter()-integrate
            events=list(native.drain_lineage_events())
            for event in events:
                key=str(event['kind'])+':'+str(event['operation']);event_counts[key]=event_counts.get(key,0)+1
            journal.write(json.dumps(dict(source_frame_id=row['source_frame_id'],events=events),separators=(',',':'))+'\n')
            records.append(dict(source_frame_id=row['source_frame_id'],elapsed_s=row['elapsed_s'],depth_sha256=sha256(row['depth']),
                integration_s=integration_s,frame_wall_s=time.perf_counter()-begin,lineage_events=len(events)))
            if (index+1)%50==0:
                atomic_json(output/'progress.json',dict(mapped_frames=index+1,expected_frames=len(rows),elapsed_s=time.perf_counter()-tick))
                print('complete native geometry',index+1,'/',len(rows),flush=True)
    native.save(str(output/'map.gmmap'));stats=dict(native.component_statistics())
    if stats.get('occupied_evidence_entries',0)!=0:raise ValueError('Geometry-only branch acquired instance evidence')
    result=dict(schema='go2w_complete_native_geometry_v1',status='complete',frames=len(rows),frame_records=records,
        profile_sha256=sha256(profiles),source_sha256=sha256(__file__),native_binding_sha256=sha256(module.__file__),
        options=options,statistics=stats,lineage_event_counts=event_counts,lineage_journal_sha256=sha256(output/'lineage.jsonl.gz'),
        map_sha256=sha256(output/'map.gmmap'),native_serialized_bytes=(output/'map.gmmap').stat().st_size,
        elapsed_s=time.perf_counter()-tick,peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
        cuda=not cpu,gpu=gpu,language_used=False,instance_labels_used=False,gt_used=False,
        note='Actual causal native integrate_depth, not a point-cloud or per-object final GMM fit; full frozen selected RGB-D stream across domains.')
    atomic_json(output/'manifest.json',result);return result
