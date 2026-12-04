#!/usr/bin/env python3
"""Rescore one native map using common export and unchanged frozen GT packets."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from gmmapro.evaluation.matched_export import common_grid_surface
from gmmapro.evaluation.outdoor_static import FiveNeighborProjector, score_packet, aggregate_packets
from gmmapro.evaluation.outdoor_common import COMMON_TAXONOMY, common_semantic_ids
from gmmapro.evaluation.semantic_kitti import remap_official
from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def verify(rec):
    if record(Path(rec['path']))['sha256'] != rec['sha256']:
        raise ValueError('source hash mismatch: '+rec['path'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['kitti360','semantickitti'],required=True)
    p.add_argument('--method',required=True)
    p.add_argument('--surface',type=Path,required=True)
    p.add_argument('--source-manifest',type=Path,required=True)
    p.add_argument('--native-instances',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cfg_path=ROOT/'configs/benchmark/outdoor_static_matched_export_v3_1.json'
    config=json.loads(cfg_path.read_text())
    frozen=ROOT/config['scoring_contract']
    if hashlib.sha256(frozen.read_bytes()).hexdigest()!=config['scoring_contract_sha256']:
        raise ValueError('scoring contract changed')
    lock=json.loads((ROOT/'configs/benchmark/outdoor_static_unified_v2.lock.json').read_text())
    # Use existing lock validator, which includes the scorer/GT adapter sources.
    import importlib.util
    spec=importlib.util.spec_from_file_location('export_static',ROOT/'scripts/export-outdoor-static-metrics.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    helper.validate_lock(ROOT,lock)
    old=json.loads((ROOT/config['query_manifest']).read_text())[a.dataset]
    if len(old['query_packets'])!=32 or old['failures']:
        raise ValueError('frozen queries incomplete')
    for rec in old['query_packets']:verify(rec)
    scoring=json.loads(frozen.read_text())
    if a.method not in config['required_methods']:
        raise ValueError('unregistered method')
    source=json.loads(a.source_manifest.read_text())
    if a.method in ['RayFronts','NACLIP-3D','Trident-3D','ConceptFusion']:
        if source.get('status')!='complete' or source.get('smoke') or source.get('selected_frames')!=json.loads(Path(old['mapping_manifest']['path']).read_text())['selected_frames']:
            raise ValueError('baseline not a complete same-input map')
        verify(source['config'])
        source_cfg=json.loads(Path(source['config']['path']).read_text())
        if source_cfg['rayfronts_family_adapter']!=config['rayfronts_family_adapter'] or source.get('voxel_m')!=.5:
            raise ValueError('baseline config or map resolution mismatch')
        verify(source['surface'])
        if a.surface.resolve()!=Path(source['surface']['path']).resolve():raise ValueError('wrong surface')
        if a.native_instances:raise ValueError('semantic-only baseline has no native instances')
    elif a.method == 'OVO-SLAM':
        verify(source['config'])
        if source.get('status')!='complete' or source.get('smoke'):
            raise ValueError('OVO not a complete compatible run')
        if source.get('selected_frames')!=json.loads(Path(old['mapping_manifest']['path']).read_text())['selected_frames']:
            raise ValueError('OVO input frames differ')
        verify(source['surface'])
        if a.surface.resolve()!=Path(source['surface']['path']).resolve() or not a.native_instances:
            raise ValueError('OVO native output contract mismatch')
    else:
        # Reuse ONLY audited frozen source maps; no arbitrary surface substitution.
        rec=old['sources'].get(a.method)
        if rec is None or a.surface.resolve()!=Path(rec['path']).resolve():
            raise ValueError('unregistered native-map source')
        verify(rec)
    manifest=dict(status='running',dataset=a.dataset,method=a.method,config=record(cfg_path),
        source=record(a.surface),source_manifest=record(a.source_manifest),query_packets=old['query_packets'],
        native_taxonomy=old['native_taxonomy'],native_thing_ids=old['native_thing_ids'],
        selected_frames=old['selected_frames'],native_instances=a.native_instances,
        code=[record(__file__),record(ROOT/'src/gmmapro/evaluation/matched_export.py')],
        integration_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        failures=[],scoring_lock=record(ROOT/'configs/benchmark/outdoor_static_unified_v2.lock.json'))
    write(a.output/'manifest.json',manifest);write(a.output/'resolved_config.json',config)
    started=time.perf_counter()
    try:
        with np.load(a.surface,allow_pickle=False) as z:
            if a.native_instances and 'instance_ids' not in z:raise ValueError('native IDs absent')
            surface=common_grid_surface(z['xyz'],z['labels'],z['instance_ids'] if a.native_instances else None,
                                        spacing_m=config['export']['grid_m'],vote_policy=config['export']['vote_policy'])
            manifest['input_surface_points']=len(z['xyz'])
        path=a.output/'surface_common_grid.npz';np.savez_compressed(path,**surface)
        manifest['common_surface']=record(path)
        manifest['common_surface_points']=len(surface['xyz'])
        manifest['export_wall_s']=time.perf_counter()-started
        write(a.output/'manifest.json',manifest)
        engine=FiveNeighborProjector(surface['xyz'],surface['labels'],surface['instance_ids'])
        del surface
        tax={int(k):v for k,v in old['native_taxonomy'].items()};things=old['native_thing_ids']
        native_map=(lambda x:x) if a.dataset=='kitti360' else remap_official
        collected={};predictions=[]
        for frame,qrec in zip(old['selected_frames'],old['query_packets']):
            with np.load(qrec['path'],allow_pickle=False) as z:packet={k:z[k] for k in z.files}
            neighbors=engine.neighbors(packet['query_xyz'])
            for radius in [scoring['primary_radius_m']]+scoring['sensitivity_radii_m']:
                ps,pi=engine.decode(neighbors,radius)
                target=a.output/'projected_predictions'/f'{frame:06d}-{radius}m.npz'
                target.parent.mkdir(exist_ok=True)
                np.savez_compressed(target,semantic=ps,instance=pi)
                predictions.append(record(target))
                for vocab,t,th,fn in [('native',tax,things,native_map),('common13',COMMON_TAXONOMY,[9,10,11,12,13],lambda x:common_semantic_ids(x,a.dataset))]:
                    current=dict(packet,gt_semantic=fn(packet['gt_semantic_raw']))
                    row=score_packet(current,fn(ps),pi,t,th,a.native_instances)
                    key=f'{vocab}/{radius}m'
                    collected.setdefault(key,[]).append(row)
                    write(a.output/'frame_metrics'/f'{frame:06d}-{vocab}-{radius}m.json',row)
            print(a.dataset,a.method,frame,'scored',flush=True)
        result={k:aggregate_packets(v,len(tax) if k.startswith('native/') else 13) for k,v in collected.items()}
        write(a.output/'aggregate.json',result)
        manifest.update(status='complete',aggregate=record(a.output/'aggregate.json'),evaluated_frames=32,
                        predictions=predictions,wall_s=time.perf_counter()-started)
    except BaseException as exc:
        manifest['status']='failed';manifest['failures'].append(dict(type=type(exc).__name__,message=str(exc)));raise
    finally:write(a.output/'manifest.json',manifest)


if __name__=='__main__':main()
