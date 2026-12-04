"""One mapping pipeline and name-based policy, with sensor/evaluator adapters.

U0/U1 are new cross-dataset transfers of v56/v72, not renamed old results.
No decision below depends on GT arrays or measured validation scores.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SUITE = ROOT/'configs/benchmark/outdoor_three_fullscene_v1.json'
BASES = {'U0':'semantickitti_outdoor_v56_fastsam_language_dev.json',
         'U1':'outdoor_unified_u1_v1.json',
         'U2':'outdoor_unified_u2_taxonomy_v1.json',
         'U3':'outdoor_unified_u3_missing_taxonomy_v1.json',
         'U4':'outdoor_unified_u4_surface_competition_v1.json',
         'U5':'outdoor_unified_u5_full_rate_v1.json',
         'U6':'outdoor_unified_u6_native_scale_v1.json',
         'U7':'outdoor_unified_u7_geometry_identity_v1.json',
         'U8':'outdoor_unified_u8_observed_support_v1.json',
         'U9':'outdoor_unified_u9_san_frontend_v1.json',
         'U10':'outdoor_unified_u10_centered_sampling_v1.json',
         'U11':'outdoor_unified_u11_identity_partition_v1.json',
         'U12':'outdoor_unified_u12_sampling_partition_v1.json',
         'U13':'outdoor_unified_u13_coarse_ontology_v1.json',
         'U14':'outdoor_unified_u14_unknown_completion_v1.json',
         'U17':'outdoor_unified_u17_owned_language_v1.json',
         'U18':'outdoor_unified_u18_region_odds_v1.json'}
SCENES = {'kitti360':'kitti360_0000', 'semantickitti':'semantickitti_08',
          'tartanground':'tartanground_Downtown_P0000'}
SK_NAMES = ('car','bicycle','motorcycle','truck','other vehicle','person','bicyclist','motorcyclist',
            'road','parking','sidewalk','other ground','building','fence','vegetation','trunk','terrain','pole','traffic sign')
SK_IDS = (10,11,15,18,20,30,31,32,40,44,48,49,50,51,70,71,72,80,81)
CITY_NAMES = ('road','sidewalk','building','wall','fence','pole','traffic light','traffic sign','vegetation',
              'terrain','sky','person','rider','car','truck','bus','train','motorcycle','bicycle')
CITY_IDS = (7,8,11,12,13,17,19,20,21,22,23,24,25,26,27,28,31,32,33)
THINGS = {'car','bicycle','motorcycle','truck','other vehicle','person','bicyclist','motorcyclist',
          'rider','bus','train'}
FINE_PARENTS = {'trunk':['vegetation'],'parking':['road','sidewalk'],
                'other ground':['road','sidewalk','terrain']}
RADII = {'building':2.,'car':1.,'bicycle':.5,'motorcycle':.5,'truck':1.5,'other vehicle':1.5,
         'person':.4,'bicyclist':.6,'motorcyclist':.6}


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def validate_proposals(manifest, scope, data, directory, dataset_name):
    """Verify actual sensor/mask bytes, not just a cache folder's name."""
    expected = dict(status='complete',schema='outdoor_fastsam_proposals_v1',
        gt_used=False,semantic_labels_used=False,ultralytics_version='8.3.40',
        image_size=1024,confidence=.4,nms_iou=.9,retina_masks=True,seed=0)
    for key,value in expected.items():
        if key not in manifest or manifest[key]!=value:
            raise ValueError(f'proposal contract mismatch: {key}')
    full = list(data.data.selected_indices())
    if len(full)!=scope['expected_frames'] or manifest['selected_frames']!=full:
        raise ValueError('proposal full frame list mismatch')
    rows=manifest['frames']
    if [r['frame_id'] for r in rows]!=full or manifest.get('failures'):
        raise ValueError('proposal cache incomplete or contains failures')
    checkpoint=manifest['checkpoint']
    if checkpoint['sha256']!='c9f78716a81c7aff0d608ccc73e1b82ab3aaad86005049f6a92106a0be6d0844':
        raise ValueError('different FastSAM checkpoint')
    def check(path, record):
        path=Path(path)
        if path.stat().st_size!=record['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:
            raise ValueError(f'cache bytes differ: {path}')
    check(checkpoint['path'],checkpoint)
    for r in rows:
        if r['frame_id'] not in data.selected:continue
        fid=r['frame_id'];sensor=data.data
        if dataset_name=='semantickitti':rgb=sensor.image_path(fid)
        elif dataset_name=='kitti360':rgb=sensor._image_path(fid)
        else:rgb=sensor._image_path(fid,'image','.png')
        check(rgb,r['rgb'])
        check(Path(directory)/f'{fid:06d}.npz',r['output'])


def resolve_policy(base, names, ids, scope, dataset_name, candidate):
    """Only sensor bounds and name-to-ID translation may vary by dataset."""
    from .segmentation import CityscapesSegFormerProvider
    c = copy.deepcopy(base)
    mapping = dict(zip(names,ids))
    if len(mapping)!=len(names) or len(set(ids))!=len(ids):
        raise ValueError('taxonomy must be one-to-one')
    reachable = set(CityscapesSegFormerProvider._reachable_target_class_names(
        names, c['segmentation']['lightweight'].get('structure_taxonomy_policy','exact')))
    # A single global rule: known things and otherwise-unreachable objects use
    # proposals; the three fixed fine/stuff categories use the U1 local route.
    proposal_names = (set(names)&THINGS) | (set(names)-reachable-set(FINE_PARENTS))
    proposal_ids = [mapping[n] for n in names if n in proposal_names]
    instance_ids = [mapping[n] for n in names if n in proposal_names or n=='building']
    light = c['segmentation']['lightweight']
    light['proposal_override_label_ids'] = proposal_ids
    light['local_prompt_overrides'] = {
        k:v for k,v in light.get('local_prompt_overrides',{}).items() if k in mapping
    }
    if light.get('local_support_policy')=='parent_taxonomy':
        missing = set(names)-reachable-proposal_names
        light['local_parent_taxonomy'] = {n:FINE_PARENTS[n] for n in sorted(missing)}
        if not missing:
            light.pop('recent_fine_support',None)
        for parents in light['local_parent_taxonomy'].values():
            if not set(parents)<=reachable: raise ValueError('missing structural parent in query taxonomy')
    gm = c['gmmap']
    gm['instance_appearance_label_ids'] = instance_ids
    gm['max_depth_m'] = scope['max_depth_m']
    if dataset_name=='tartanground':
        gm['geometry_source']='camera_projected_depth';gm.pop('organized_lidar',None)
    else:
        gm['organized_lidar']['max_range_m']=scope['max_depth_m']
    ev = c['evaluation']
    ev['instance_label_ids'] = instance_ids
    radii = {str(mapping[n]):RADII.get(n,1.) for n in names if mapping[n] in instance_ids}
    ev['instance_radius_by_label']=radii
    ev['hierarchical_ellipsoid']['core_radius_by_label']=radii
    ev['hierarchical_ellipsoid']['structure_labels']=[mapping['building']] if 'building' in mapping else []
    ev['alignment']=scope['evaluation']
    ev['instance_scale_rule']='Global named class radii, default1m; identical rule in all three datasets'
    c['dataset'] = dict(name=dataset_name, max_depth_m=scope['max_depth_m'],
                        depth_source='native_rgbd' if dataset_name=='tartanground' else 'lidar',
                        frame_range={k:scope[k] for k in ('start','end','step')})
    c['condition'] = f'{candidate} unified transfer; not identical to historical dataset-specific configurations'
    c['protocol'] = dict(scope=scope.get('report_scope','three registered FULL DEVELOPMENT scenes, seed0; not a held-out or multi-seed main table'),
        sensor_exceptions='LiDAR organized atlas vs native RGB-D; published calibration/resolution/range; native evaluation taxonomy',
        source_family=BASES[candidate], same_models_tracking_gaussian_and_decode_policy=True)
    c.pop('extends',None)
    # Old inherited development prose contains obsolete checkpoints and scores.
    # Keep its provenance in the source file/hash, never in the new resolved run.
    c.pop('transfer_disclosure',None)
    c.pop('development_record',None)
    c['input'].pop('prediction_cache_sha256',None)
    return c


class SensorOnlyDataset:
    def __init__(self, data, selected):
        self.data=data;self.selected=tuple(selected)
        self.image_size=getattr(data,'image_size',(480,640))
        self.geometry_image_size=getattr(data,'geometry_image_size',self.image_size)
        self.geometry_intrinsics=getattr(data,'geometry_intrinsics',data.intrinsics)
    def __getattr__(self,name):return getattr(self.data,name)
    def selected_indices(self):return self.selected
    def __iter__(self):
        if not hasattr(self.data,'_decode_semantics'):
            for f in self.data:
                if f.frame_id not in self.selected: continue
                if f.ground_truth_labels is not None: raise ValueError('unexpected GT in sensor dataset')
                yield f
                if f.frame_id==self.selected[-1]:break
            return
        # Tartan's original iterator loads GT; this sensor iterator never opens it.
        import cv2
        from .semantic_map import SemanticFrame
        d=self.data;h,w=self.image_size
        for fid in self.selected:
            path=d._image_path(fid,'image','.png')
            image=cv2.imread(str(path))
            if image is None:raise FileNotFoundError(path)
            rgb=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),(w,h),interpolation=cv2.INTER_LINEAR)
            depth=d._decode_depth(d._image_path(fid,'depth','_depth.png'))
            depth[(depth<=0)|(depth>d.config.max_depth_m)]=np.nan
            depth=cv2.resize(depth,(w,h),interpolation=cv2.INTER_NEAREST)
            yield SemanticFrame(fid,rgb,depth,d._poses[fid],d.intrinsics,ground_truth_labels=None)


class UnifiedCandidateAdapter:
    def __init__(self,dataset_name,candidate,output,gpu,smoke_frames=0):
        self.dataset_name=dataset_name;self.candidate=candidate;self.output=Path(output)
        self.scope=json.loads(SUITE.read_text())['scenes'][SCENES[dataset_name]]
        self.gpu=gpu;self.smoke_frames=smoke_frames
        if dataset_name=='semantickitti':self.class_names,self.label_ids=SK_NAMES,SK_IDS
        elif dataset_name=='kitti360':self.class_names,self.label_ids=CITY_NAMES,CITY_IDS
        else:
            from .tartanground import TartanGroundDataset,TartanGroundDatasetConfig
            self.tartan=TartanGroundDataset(TartanGroundDatasetConfig(Path('/data/datasets/tartanground'),
                scene='Downtown',start=0,end=1125,step=11,max_depth_m=100.))
            self.class_names=tuple(self.tartan.class_names[1:]);self.label_ids=tuple(range(1,len(self.class_names)+1))
        self.contract={}
    def resolve(self,base):
        self.contract=dict(candidate=self.candidate,base_resolved_sha=digest(base),
            policy_sha=digest(dict(things=sorted(THINGS),fine_parents=FINE_PARENTS,radii=RADII,default_radius=1.)),
            scope=self.scope,smoke_frames=self.smoke_frames, gt_in_mapping=False)
        return resolve_policy(base,self.class_names,self.label_ids,self.scope,self.dataset_name,self.candidate)
    def make_dataset(self,organized):
        common={k:self.scope[k] for k in ('start','end','step','max_depth_m')}
        if self.dataset_name=='semantickitti':
            from .semantic_kitti import SemanticKittiDataset,SemanticKittiDatasetConfig
            data=SemanticKittiDataset(SemanticKittiDatasetConfig(Path('/data/datasets/semantic_kitti'),sequence=8,organized_lidar=organized,**common))
        elif self.dataset_name=='kitti360':
            from .kitti360 import Kitti360Dataset,Kitti360DatasetConfig
            data=Kitti360Dataset(Kitti360DatasetConfig(Path('/data/datasets/kitti360'),sequence=0,organized_lidar=organized,**common))
        else:data=self.tartan
        selected=list(data.selected_indices())
        if len(selected)!=self.scope['expected_frames']:raise ValueError('full sensor frame count mismatch')
        if self.dataset_name=='kitti360':
            expected=json.loads(Path(self.scope['frame_reference']).read_text())['selected_frames']
            if selected!=expected:raise ValueError('KITTI exact frames differ')
        if self.smoke_frames:selected=selected[:self.smoke_frames]
        self.selected=selected
        return SensorOnlyDataset(data,selected)
    def evaluate(self,surface,selected):
        if selected!=self.selected:raise ValueError('mapping frame selection changed')
        with np.load(surface.parent/'gmmap_ellipsoids.npz') as z:
            free=np.asarray(z['is_free'],bool)
            if np.count_nonzero(z['semantic_labels'][free]):raise ValueError('free semantic leakage')
        source=self.output/'mapped_source.json'
        source.write_text(json.dumps(dict(status='complete',selected_frames=selected,unified_contract=self.contract),indent=2)+'\n')
        if self.smoke_frames:return dict(status='engineering_smoke_only',accuracy_evaluated=False)
        out=self.output/'evaluation'; env=os.environ.copy()
        if self.dataset_name=='kitti360':
            command=[sys.executable,str(ROOT/'scripts/evaluate-kitti360-fullscene-surface.py'),
                '--surface',str(surface),'--source-manifest',str(source),'--output',str(out)]
            result=out/'scene_metrics.json'
        elif self.dataset_name=='semantickitti':
            command=[sys.executable,str(ROOT/'scripts/evaluate-semantickitti-surface.py'),'--surface',str(surface),
                '--sequence','8','--start','0','--end','4071','--max-distance-m','0.5','--query-workers','8','--output',str(out)]
            result=out/'metrics.json'
        else:
            env['PYTHONPATH']='/data/external/RayFronts:/data/external/RayFronts/scripts'
            command=['/opt/conda/envs/ovo/bin/python',str(ROOT/'scripts/evaluate-rayfronts-surface.py'),
                '--ground-truth',self.scope['ground_truth'],'--prediction',str(surface),'--xyz-key','xyz','--label-key','labels',
                '--class-count',str(len(self.class_names)+1),'--voxel-m','1','--knn-k','5','--output',str(out)]
            result=out/'summary.json'
        with (self.output/'evaluation.log').open('w') as log:
            done=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        (self.output/'evaluation_command.json').write_text(json.dumps(dict(command=command,returncode=done.returncode),indent=2)+'\n')
        if done.returncode or not result.exists():raise RuntimeError('full native evaluator failed; see evaluation.log')
        return dict(status='complete',metrics=str(result),sha256=hashlib.sha256(result.read_bytes()).hexdigest())
