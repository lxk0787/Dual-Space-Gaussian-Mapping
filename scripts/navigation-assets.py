#!/usr/bin/env python3
"""Read-only adapters from frozen converged maps into navigation packets."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PLAN=Path('/runs/converged-full-evaluation-20261009/plan.json')


def record(path):
    path=Path(path);h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return dict(path=str(path),sha256=h.hexdigest(),bytes=path.stat().st_size)


def source(scene):
    task=next(t for t in json.loads(PLAN.read_text())['tasks'] if t['scene']==scene and t['seed']==0)
    return task,Path(task['reference']['source']).parent if task['domain']=='indoor' else Path(task['reference'])


def prepare(scene,output,config):
    from gmmapro.backends.gmmap_instance import GMMapInstanceBackend,AssociationConfig
    task,run=source(scene);out=output/scene;out.mkdir(parents=True,exist_ok=True)
    if task['domain']=='indoor':
        native=run/'serialized_map/map.gmmap'
        trajectory=np.loadtxt('/data/Replica/'+scene+'/traj.txt').reshape(-1,4,4)[:2000:10]
        lo=np.full(3,-1e5);hi=-lo;origin=np.zeros(3)
        sources=[record(native),record('/data/Replica/'+scene+'/traj.txt')]
    else:
        native=run/'maps/gmmap/map.gmmap'
        sensor=Path('/runs/outdoor-field-v1-full-20260929/sensors')/(scene+'-s0.json')
        job=json.loads(sensor.read_text())
        from gmmapro.outdoor.field_dataset import FieldDatasetAdapter
        adapter=FieldDatasetAdapter(job['dataset'],'U18',out,'0',0,sensor_job=job)
        data=adapter.make_dataset(None)
        # Only poses; no images/networks/GT accessed by this adapter.
        base=data._dataset if hasattr(data,'_dataset') else data
        if hasattr(base,'dataset'):base=base.dataset
        poses=getattr(base,'_world_from_camera',None)
        if poses is None:raise ValueError('sensor dataset pose interface unavailable')
        frames=job['selected_frames'][:config['outdoor_prefix_selected_frames']]
        trajectory=np.array([poses[i] for i in frames])
        origin=trajectory[0,:3,3].copy();radius=config['local_outdoor_radius_m']
        lo=origin-radius;hi=origin+radius
        trajectory=trajectory[np.all((trajectory[:,:3,3]>=lo)&(trajectory[:,:3,3]<=hi),axis=1)]
        sources=[record(native),record(sensor)]
    backend=GMMapInstanceBackend.from_saved_native_map(str(native),config=AssociationConfig())
    arrays={};rejected=0
    for name,occupied in [('occupied',True),('free',False)]:
        parts=[backend._component_from_native(item) for item in backend._map.query_components(lo.astype(np.float32),hi.astype(np.float32),occupied)]
        assert all(x.is_free!=occupied for x in parts)
        valid=[]
        for p in parts:
            if np.isfinite(p.covariance_xyz).all() and np.linalg.eigvalsh(p.covariance_xyz).min()>0:valid.append(p)
            else:rejected+=1
        parts=sorted(valid,key=lambda x:x.component_id)
        arrays[name+'_means']=np.asarray([p.mean_xyz-origin for p in parts]).reshape(-1,3)
        arrays[name+'_covariances']=np.asarray([p.covariance_xyz for p in parts]).reshape(-1,3,3)
        arrays[name+'_ids']=np.asarray([p.component_id for p in parts],np.uint64)
    trajectory=trajectory.copy();trajectory[:,:3,3]-=origin
    arrays.update(trajectory=trajectory,origin=origin)
    np.savez_compressed(out/'geometry.npz',**arrays)
    manifest=dict(scene=scene,domain=task['domain'],sources=sources,geometry=record(out/'geometry.npz'),
                  rejected_non_spd_components=rejected,original_run=str(run),bounds_world=[lo.tolist(),hi.tolist()],
                  coordinate_policy='translation only; original axis conventions retained',ground_truth_used=False)
    (out/'assets.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest
