"""Real RGB-D sensor adapter for the frozen domain pipelines, without GT.

The outdoor benchmark's evaluator is deliberately not used on this robot data.
Image geometry/range and explicit task vocabulary are sensor adaptations, not
claims of a new benchmark score. Native free space never receives semantics.
"""
import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .io import atomic_json,sha256

ROOT=Path(__file__).resolve().parents[3]


def validate_sensor_mapping_manifest(path,*,scenes,data_root,start,end,step,stop_after):
    """Explicit opt-in; never rename a real capture to an official test scene."""
    path=Path(path);manifest=json.loads(path.read_text())
    if manifest.get('schema')!='go2w_domain_inputs_v1' or manifest.get('evaluation_ground_truth_available') is not False:
        raise ValueError('Sensor-only manifest schema/GT contract')
    if stop_after!='mapping':raise ValueError('Real sensor-only scenes cannot enter benchmark evaluation')
    if set(scenes)-set(manifest['profiles']):raise ValueError('Unregistered sensor scene')
    for scene in scenes:
        record=manifest['profiles'][scene]
        if Path(record['root']).resolve()!=(Path(data_root)/scene).resolve():raise ValueError('Sensor scene root mismatch')
        if [r['frame_id'] for r in record['frames']]!=list(range(start,end,step)):raise ValueError('Sensor frame grid mismatch')
    return dict(experiment_kind='real_capture_sensor_only',manifest=str(path.resolve()),sha256=sha256(path),
        benchmark_dataset=None,accuracy_evaluated=False,data_format='scannet_nyu')


def import_runner(filename):
    spec=importlib.util.spec_from_file_location(filename.replace('-','_'),ROOT/'scripts'/filename)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def scene_categories(source,frames):
    segments=list(csv.DictReader((Path(source)/'analysis/scene_segments.csv').open()))
    result=[]
    for frame in frames:
        t=frame['elapsed_s'];match=next((r for r in segments if float(r['start_s'])<=t<=float(r['end_s'])),None)
        if match is None:raise ValueError('Frame outside documented scene intervals')
        result.append((match['scene'],match['category']))
    return result


def prepare_domain_inputs(processed,trajectory,output,*,selection_reference=None):
    processed=Path(processed);trajectory=Path(trajectory);output=Path(output)
    if (output/'profiles.json').exists():raise FileExistsError('Preserve completed profile inputs')
    manifest=json.loads((processed/'export_manifest.json').read_text());poses=np.load(trajectory/'trajectory.npz')
    frames={r['frame_id']:r for r in manifest['frames']};selected=[];last=None
    reference=None;reference_last=-1
    if selection_reference is not None:
        previous=json.loads(Path(selection_reference).read_text())
        if previous['source']!=manifest['source']:raise ValueError('Frame-grid reference belongs to another capture')
        reference={r['source_frame_id'] for p in previous['profiles'].values() for r in p['frames']};reference_last=max(reference)
        if not reference.issubset(set(map(int,poses['frame_ids']))):raise ValueError('New trajectory drops reference frames')
    for fid,p,t in zip(poses['frame_ids'],poses['world_from_camera'],poses['timestamps_s']):
        fid=int(fid)
        if last is None:take=True
        else:
            dt=t-last[2];motion=np.linalg.inv(last[1])@p
            take=dt>=.5 or np.linalg.norm(motion[:3,3])>=.25 or Rotation.from_matrix(motion[:3,:3]).magnitude()>=.15
        if reference is not None and fid<=reference_last:take=fid in reference
        if take:selected.append((fid,p,float(t)));last=(fid,p,float(t))
    rows=[frames[r[0]] for r in selected];categories=scene_categories(manifest['source'],rows)
    profiles={};output.mkdir(parents=True,exist_ok=True)
    for domain in ['indoor','outdoor']:
        folder=output/domain
        for name in ['color','depth','pose','intrinsic']:(folder/name).mkdir(parents=True,exist_ok=True)
        k=np.eye(4);k[:3,:3]=poses['intrinsics']
        for name in ['color','depth']:np.savetxt(folder/'intrinsic'/('intrinsic_'+name+'.txt'),k)
        records=[]
        for (fid,p,t),meta,category in zip(selected,rows,categories):
            scene,kind=category;which='outdoor' if kind.startswith('outdoor') else 'indoor'
            if which!=domain:continue
            index=len(records);rgb=cv2.imread(meta['rgb']['path']);depth=cv2.imread(meta['depth']['path'],-1)
            bad=cv2.imread(str(processed/'quality_masks'/f'{fid:06d}.png'),0)
            if bad is None:raise FileNotFoundError('Quality masks required before mapping')
            depth[bad>0]=0;depth[(depth<200)|(depth>12000)]=0
            # RGB remains original (apart from the declared JPEG export); no
            # inpainting. Invalid depth excludes masked pixels from all 3D rays.
            if not cv2.imwrite(str(folder/'color'/f'{index}.jpg'),rgb,[cv2.IMWRITE_JPEG_QUALITY,98]):raise OSError('RGB write')
            if not cv2.imwrite(str(folder/'depth'/f'{index}.png'),depth):raise OSError('Depth write')
            cv2.imwrite(str(folder/'color'/f'.quality_{index}.png'),bad)
            np.savetxt(folder/'pose'/f'{index}.txt',p)
            records.append(dict(frame_id=index,source_frame_id=fid,elapsed_s=t,scene=scene,category=kind,
                world_from_camera=p.tolist(),rgb=str(folder/'color'/f'{index}.jpg'),depth=str(folder/'depth'/f'{index}.png'),
                quality_mask=str(folder/'color'/f'.quality_{index}.png')))
        # Hidden quality PNGs must not enter OVI's loader's unfiltered os.listdir.
        quality_folder=folder/'quality';quality_folder.mkdir(exist_ok=True)
        for record in records:
            p=Path(record['quality_mask']);target=quality_folder/f"{record['frame_id']}.png";p.replace(target);record['quality_mask']=str(target)
        profiles[domain]=dict(scene=domain,root=str(folder),frames=records,intrinsics=k[:3,:3].tolist(),image_size=[400,640])
    result=dict(schema='go2w_domain_inputs_v1',source=manifest['source'],processed=str(processed),
        trajectory=str(trajectory),trajectory_sha256=sha256(trajectory/'trajectory.npz'),
        adaptive_keyframes=dict(max_interval_s=.5,translation_m=.25,rotation_rad=.15),
        profiles=profiles,scene_boundaries='user-provided visual annotations, not GT',evaluation_ground_truth_available=False)
    if reference is not None:result['selection_reference']=dict(path=str(selection_reference),sha256=sha256(selection_reference),
        overlapping_frame_grid_fixed=True,tail_selection='same adaptive rules on independently recovered RGB-D tail')
    atomic_json(output/'profiles.json',result);return result


def repose_profiles(profiles,trajectory,output):
    """Pose-only input revision with EXACTLY the same masks/RGB-D/frame grid."""
    import shutil
    original=Path(profiles);trajectory=Path(trajectory);output=Path(output)
    if output.exists():raise FileExistsError(output)
    data=json.loads(original.read_text());z=np.load(trajectory/'trajectory.npz');lookup={int(f):p for f,p in zip(z['frame_ids'],z['world_from_camera'])}
    for profile in data['profiles'].values():
        if any(r['source_frame_id'] not in lookup for r in profile['frames']):raise ValueError('New poses cannot drop existing frame inputs')
    output.mkdir(parents=True)
    for domain,profile in data['profiles'].items():
        previous=Path(profile['root']);root=output/domain;shutil.copytree(previous,root)
        for r in profile['frames']:
            for key in ['rgb','depth','quality_mask']:r[key]=str(root/Path(r[key]).relative_to(previous))
            pose=lookup[r['source_frame_id']];r['world_from_camera']=pose.tolist();np.savetxt(root/'pose'/f"{r['frame_id']}.txt",pose)
        profile['root']=str(root)
    data.update(trajectory=str(trajectory),trajectory_sha256=sha256(trajectory/'trajectory.npz'),
        pose_only_revision=dict(parent=str(original),parent_sha256=sha256(original),rgb_depth_and_frame_grid_identical=True))
    atomic_json(output/'profiles.json',data);return data


class CaptureOutdoorDataset:
    def __init__(self,profile):
        self.profile=profile;self.frames=profile['frames'];self.intrinsics=np.array(profile['intrinsics'])
        self.geometry_intrinsics=self.intrinsics;self.image_size=tuple(profile['image_size']);self.geometry_image_size=self.image_size
        self.config=SimpleNamespace(root=Path(profile['root']),sequence=0,max_depth_m=12.)
    def selected_indices(self):return range(len(self.frames))
    def __iter__(self):
        from gmmapro.outdoor.semantic_map import SemanticFrame
        for r in self.frames:
            depth=cv2.imread(r['depth'],-1).astype(np.float32)*.001;depth[depth==0]=np.nan
            rgb=cv2.cvtColor(cv2.imread(r['rgb']),cv2.COLOR_BGR2RGB)
            yield SemanticFrame(r['frame_id'],rgb,depth,np.array(r['world_from_camera']),self.intrinsics,ground_truth_labels=None)


def proposals(profiles,output):
    import torch,ultralytics
    from ultralytics import FastSAM
    from gmmapro.outdoor.proposals import OutdoorProposalConfig,select_overlapping_proposals,save_proposal_frame
    profile=json.loads(Path(profiles).read_text())['profiles']['outdoor'];output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if (output/'manifest.json').exists():raise FileExistsError('Preserve completed proposal cache')
    checkpoint=Path('/checkpoints/FastSAM/FastSAM-s.pt');model=FastSAM(str(checkpoint))
    torch.manual_seed(0);torch.cuda.manual_seed_all(0);config=OutdoorProposalConfig(minimum_score=.4,minimum_area=32,maximum_area_fraction=.75,duplicate_iou=.9)
    rows=[]
    for i,r in enumerate(profile['frames']):
        rgb=cv2.imread(r['rgb']);result=model.predict(rgb,device=0,retina_masks=True,imgsz=1024,conf=.4,iou=.9,verbose=False)[0]
        if result.masks is None:
            masks=np.empty((0,*rgb.shape[:2]),bool);boxes=np.empty((0,4),np.float32);scores=np.empty(0,np.float32)
        else:
            masks=result.masks.data.cpu().numpy().astype(bool);boxes=result.boxes.xyxy.cpu().numpy();scores=result.boxes.conf.cpu().numpy()
        bad=cv2.imread(r['quality_mask'],0)>0;masks[:,bad]=False
        selected=select_overlapping_proposals(masks,scores,boxes,None,config,source='frozen FastSAM-s plus explicit sensor exclusion mask')
        path=output/f'{i:06d}.npz';save_proposal_frame(path,selected)
        rows.append(dict(frame_id=i,masks=len(selected.masks),sha256=sha256(path),rgb_sha256=sha256(r['rgb'])))
        if (i+1)%50==0:
            print('proposals',i+1,'/',len(profile['frames']),flush=True)
            atomic_json(output/'progress.json',dict(frames=i+1,total=len(profile['frames'])))
    atomic_json(output/'manifest.json',dict(schema='go2w_fastsam_v1',frames=rows,checkpoint_sha256=sha256(checkpoint),
        ultralytics_version=ultralytics.__version__,gt_used=False,semantic_labels_used=False))


def outdoor_mapping(profiles,proposal_directory,output,gpu):
    import sys
    from gmmapro.outdoor.unified_candidate import resolve_policy,CITY_NAMES,CITY_IDS
    from gmmapro.outdoor.field_observer import OutdoorFieldObserver
    profile=json.loads(Path(profiles).read_text())['profiles']['outdoor'];output=Path(output);output.mkdir(parents=True,exist_ok=False)
    field=json.loads((ROOT/'configs/benchmark/outdoor_three_branch_coherent_v1.json').read_text())
    vocabulary=list(CITY_NAMES)+['door','bench','clothes hanging to dry','stairs','chair','table']
    ids=list(CITY_IDS)+list(range(1001,1007))
    class Adapter:
        dataset_name='real_capture_rgbd';class_names=vocabulary;label_ids=ids
        scope=dict(sequence='real_capture',start=0,end=len(profile['frames']),step=1,max_depth_m=12.,
                   evaluation=dict(ground_truth_available=False,task='qualitative real-data transfer'))
        contract=dict(source_profiles=str(profiles),sensor='real registered RGB-D',gt_in_mapping=False,
            frozen_reference='three_branch_converged_v1 / outdoor R',new_task_vocabulary=vocabulary)
        def resolve(self,base):
            c=resolve_policy(base,self.class_names,self.label_ids,self.scope,'tartanground','U18')
            c['dataset']['name']=self.dataset_name
            self.resolved=c;atomic_json(output/'real_capture_resolved.json',c);return c
        def make_dataset(self,organized):return CaptureOutdoorDataset(profile)
        def make_observer(self,resolved,provider,graph):
            self.observer=OutdoorFieldObserver(dict(field['field'],stage='R'),output,proposal_directory,graph.config)
            return self.observer
        def evaluate(self,surface,selected):
            if list(selected)!=list(range(len(profile['frames']))):raise ValueError('Changed real-data selection')
            from gmmapro.outdoor.field_snapshot import save_query_snapshot
            save_query_snapshot(self.observer.backend,output/'field_map/field_query.npz')
            return dict(status='mapping_complete_no_gt',accuracy_measured=False,real_robot_motion_executed=False)
    adapter=Adapter();adapter.output=output
    runner=import_runner('run-semantickitti-outdoor-benchmark.py')
    args=runner.arguments(['--config',str(ROOT/field['reference_config']),'--runs-root',str(output),'--gpu',str(gpu),
        '--methods','gmmap','--instance-proposal-cache',str(proposal_directory),'--gmmap-cuda',
        '--gmmap-native-build-dir',field['native_build'],'--num-threads','4','--seed','0'])
    runner.main(args,adapter)
