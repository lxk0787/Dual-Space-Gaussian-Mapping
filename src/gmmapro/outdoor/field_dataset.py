"""Sensor-only adapter for the registered v4 full-sequence input grids.

The scorer job contains GT paths; it must never be passed to a mapping worker.
The suite creates a separate strict allowlisted sensor manifest instead.
"""
from pathlib import Path

from .unified_candidate import UnifiedCandidateAdapter,SensorOnlyDataset

SENSOR_KEYS={'schema','dataset','sequence','root','start','end','step','selected_frames','seed','input_hash'}


def validate_sensor_job(job):
    if set(job)!=SENSOR_KEYS or job['schema']!='outdoor_field_sensor_v1':
        raise ValueError('sensor job schema; GT/evaluation fields forbidden')
    if job['dataset'] not in ('kitti360','semantickitti') or job['seed'] not in (0,1,2):
        raise ValueError('unregistered dataset/seed')
    frames=job['selected_frames']
    if not frames or frames!=sorted(set(frames)):raise ValueError('invalid registered sensor frames')
    return job


class FieldDatasetAdapter(UnifiedCandidateAdapter):
    def __init__(self,dataset,candidate,output,gpu,smoke_frames=0,sensor_job=None):
        super().__init__(dataset,candidate,output,gpu,smoke_frames)
        self.sensor_job=None if sensor_job is None else validate_sensor_job(sensor_job)
        if self.sensor_job:
            if self.sensor_job['dataset']!=dataset:raise ValueError('dataset mismatch')
            self.scope=dict(self.scope,**{k:self.sensor_job[k] for k in ('start','end','step')})
            self.scope['expected_frames']=len(self.sensor_job['selected_frames'])
            self.scope.pop('frame_reference',None)
            self.scope['report_scope']='registered v4 full public sequence; development or frozen transfer as declared by suite'

    def make_dataset(self,organized):
        if self.sensor_job is None:return super().make_dataset(organized)
        job=self.sensor_job;kw={k:job[k] for k in ('sequence','start','end','step')}
        kw.update(max_depth_m=80.,organized_lidar=organized)
        if job['dataset']=='kitti360':
            from .kitti360 import Kitti360Dataset,Kitti360DatasetConfig
            data=Kitti360Dataset(Kitti360DatasetConfig(Path(job['root']),**kw))
        else:
            from .semantic_kitti import SemanticKittiDataset,SemanticKittiDatasetConfig
            data=SemanticKittiDataset(SemanticKittiDatasetConfig(Path(job['root']),**kw))
        selected=list(map(int,data.selected_indices()))
        if selected!=job['selected_frames']:raise ValueError('registered full frame grid differs')
        self.selected=selected[:self.smoke_frames] if self.smoke_frames else selected
        return SensorOnlyDataset(data,self.selected)
