#!/usr/bin/env python3
"""Resume-safe all-observation scoring, using frozen v2 math and v3.1 export."""
import argparse
from collections import OrderedDict
import functools
import json
import importlib.util
from pathlib import Path
import sys
import numpy as np
from gmmapro.evaluation.outdoor_full import load_dataset,taxonomy,moving_ids,write_json,digest,cc26,confidence_table,ap_events,average_precision,panoptic_counts,panoptic_summary
from gmmapro.evaluation.outdoor_static import FiveNeighborProjector,score_packet,aggregate_packets,static_mask
from gmmapro.evaluation.matched_export import common_grid_surface
from gmmapro.evaluation.outdoor_common import COMMON_TAXONOMY,common_semantic_ids
from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,'/data/external/kitti360Scripts')
THRESHOLDS=[.25]+[round(v,2) for v in np.arange(.5,1,.05)]

def validate_scoring_lock():
    lock=json.loads((ROOT/'configs/benchmark/outdoor_static_unified_v2.lock.json').read_text())
    for path,expected in lock['files'].items():
        if digest(ROOT/path)!=expected:raise ValueError('frozen scorer changed: '+path)

def complete_frame(paths):
    """Interrupted writes are recomputed, mutated completed predictions fail."""
    if not all(p.is_file() for p in paths):return False
    seen=set()
    for path in paths:
        row=json.loads(path.read_text())
        if not all(k in row for k in ['quality','ap','prediction']):return False
        rec=row['prediction']
        if rec['path'] not in seen:
            if not Path(rec['path']).is_file():return False
            if digest(rec['path'])!=rec['sha256']:raise ValueError('changed saved prediction')
            seen.add(rec['path'])
    return True

def queries(job,output):
    import gmmapro.evaluation.outdoor_queries as query
    # Record hashes once for unchanged shared PLY/calibration inputs. GT math
    # and query selection remain unchanged; avoid terabytes of repeated hashes.
    original=query.record
    query.record=functools.lru_cache(maxsize=16384)(original)
    class OneWindow(dict):
        def __setitem__(self,k,v):self.clear();super().__setitem__(k,v)
    cache=OneWindow();data=load_dataset(job)
    xml=job.get('bbox_xml');moving=moving_ids(xml) if xml else []
    output.mkdir(parents=True,exist_ok=True);records=[];failures=[]
    for frame in job['query_frames']:
        path=output/f'{frame:06d}.npz';meta=path.with_suffix('.json')
        if meta.exists():
            old=json.loads(meta.read_text())
            if old.get('job_input_hash')==job['input_hash'] and path.exists() and digest(path)==old['packet']['sha256']:
                records.append(old['packet']);continue
            raise ValueError('changed/incompatible cached query '+str(path))
        packet,metadata=(query.kitti360_packet(data,frame,window_cache=cache) if job['dataset']=='kitti360' else query.semantickitti_packet(data,frame))
        raw,ids=packet['gt_semantic_raw'],packet['gt_instance']
        if job['dataset']=='kitti360':
            packet['static_mask']&=static_mask(raw,ids,[],moving)
            packet['gt_instance']=np.where(ids%1000>0,ids,0).astype(np.uint32)
        else:packet['gt_instance']=(ids.astype(np.uint32)<<16)|raw.astype(np.uint32)
        keep=packet['observed_mask']&(packet['ranges_m']<=80)
        packet={k:v[keep] for k,v in packet.items()}
        np.savez_compressed(path,**packet);rec=record(path);records.append(rec)
        write_json(meta,dict(metadata,job_input_hash=job['input_hash'],packet=rec))
        if len(records)%50==0:write_json(output/'progress.json',dict(completed=len(records),total=len(job['query_frames'])))
    write_json(output/'manifest.json',dict(status='complete',input_hash=job['input_hash'],frames=job['query_frames'],packets=records,
        excluded_queries=job['excluded_queries'],failures=failures,bbox=record(xml) if xml else None))

def export_surface(path,dataset,output):
    with np.load(path) as z:
        surface=common_grid_surface(z['xyz'],z['labels'],z['instance_ids'] if 'instance_ids' in z else None)
        if 'confidence' not in z:raise ValueError('semantic confidence missing: re-query saved features, do not invent AP confidence')
        # Match winning semantic cell to mean confidence, not GT surface.
        original=np.column_stack([np.rint(z['xyz']/.5).astype(np.int64),z['labels']])
        keys,inverse=np.unique(original,axis=0,return_inverse=True)
        means=np.bincount(inverse,weights=z['confidence'])/np.bincount(inverse)
        dtype=np.dtype([('x','i8'),('y','i8'),('z','i8'),('label','i8')])
        lookup=np.ascontiguousarray(keys).view(dtype).reshape(-1)
        selected=np.column_stack([np.rint(surface['xyz']/.5).astype(np.int64),surface['labels']])
        indices=np.searchsorted(lookup,np.ascontiguousarray(selected).view(dtype).reshape(-1))
        confidence=means[indices].astype(np.float32)
    tax,things,fn=taxonomy(dataset)
    ids=cc26(surface['xyz'],fn(surface['labels']),things)
    np.savez_compressed(output,**surface,cc26_ids=ids,confidence=confidence)
    return surface,ids,confidence

def add_ap(packet,ps,pi,tax,things,conf):
    support=packet['observed_mask']&packet['static_mask']&np.isin(packet['gt_semantic'],list(tax))
    output={}
    for scope,low,high in [('all',0,80),('0-10m',0,10),('10-20m',10,20),('20-40m',20,40),('40-80m',40,80)]:
        mask=support&(packet['ranges_m']>=low)&(packet['ranges_m']<=high if high==80 else packet['ranges_m']<high)
        g=packet['gt_semantic'][mask];p=ps[mask]
        gi=np.where(np.isin(g,things),packet['gt_instance'][mask],0)
        ip=np.where(np.isin(p,things),pi[mask],0)
        output[scope]={'agnostic':ap_events(gi,ip,p,conf,THRESHOLDS)}
        for c in things:
            output[scope][str(c)]=ap_events(np.where(g==c,gi,0),np.where(p==c,ip,0),p,conf,THRESHOLDS)
    return output

def summarize(root,frames):
    result={};ap_result={};availability={}
    # One condition at a time bounds resident memory; raw files are resumable.
    conditions=sorted(p.name for p in (root/'frame_metrics').iterdir() if p.is_dir())
    for condition in conditions:
        rows=[];event_groups={};pq_counts={}
        for frame in frames:
            row=json.loads((root/'frame_metrics'/condition/f'{frame:06d}.json').read_text());rows.append(row['quality'])
            for scope,cl in row['panoptic'].items():
                for c,counts in cl.items():
                    target=pq_counts.setdefault(scope,{}).setdefault(c,dict(tp=0,fp=0,fn=0,iou_sum=0.))
                    for k,v in counts.items():target[k]+=v
            for scope,groups in row['ap'].items():
                for group,thresholds in groups.items():
                    for threshold,events in thresholds.items():
                        key=(scope,group,threshold);target=event_groups.setdefault(key,dict(gt_count=0,events=[],unavailable_observations=0))
                        target['gt_count']+=events['gt_count'];target['events'].extend(events['events'])
                        target['unavailable_observations']+=int(events.get('unavailable',False))
        classes=len(rows[0]['all']['semantic']['class_iou'])
        result[condition]=aggregate_packets(rows,classes)
        # Include full per-class instance and fragmentation/merge diagnostics.
        import importlib.util
        spec=importlib.util.spec_from_file_location('extra',ROOT/'scripts/export-outdoor-static-metrics.py');extra=importlib.util.module_from_spec(spec);spec.loader.exec_module(extra)
        for scope in result[condition]:
            things=list(map(int,rows[0][scope]['instance_by_class']))
            result[condition][scope]['panoptic']=panoptic_summary(pq_counts[scope],things)
            result[condition][scope]['diagnostics']=extra.summarize_extra([r[scope] for r in rows])
            result[condition][scope]['instance_by_class']={c:extra.class_instance([r[scope]['instance_by_class'][c] for r in rows]) for c in rows[0][scope]['instance_by_class']}
        ap_result[condition]={}
        availability[condition]={}
        for (scope,group,threshold),v in event_groups.items():
            ap_result[condition].setdefault(scope,{}).setdefault(group,{})[threshold]=None if v['unavailable_observations'] else average_precision(v['events'],v['gt_count'])
            availability[condition].setdefault(scope,{}).setdefault(group,{})[threshold]=dict(gt_count=v['gt_count'],unavailable_observations=v['unavailable_observations'])
    write_json(root/'aggregate.json',result);write_json(root/'ap_aggregate.json',ap_result)
    write_json(root/'ap_availability.json',availability)

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True,type=Path);p.add_argument('--queries',required=True,type=Path)
    p.add_argument('--surface',type=Path);p.add_argument('--output',type=Path);p.add_argument('--queries-only',action='store_true')
    a=p.parse_args();validate_scoring_lock();job=json.loads(a.job.read_text())
    if a.queries_only:queries(job,a.queries);return
    qm=json.loads((a.queries/'manifest.json').read_text())
    if qm['status']!='complete' or qm['input_hash']!=job['input_hash']:raise ValueError('incompatible GT cache')
    out=a.output;out.mkdir(parents=True,exist_ok=True)
    source=record(a.surface);signature=digest(a.job)
    manifest_path=out/'manifest.json'
    if manifest_path.exists():
        previous=json.loads(manifest_path.read_text())
        if previous['job_sha256']!=signature or previous['source']!=source:raise ValueError('changed evaluation inputs')
    manifest=dict(status='running',job_sha256=signature,source=source,queries=record(a.queries/'manifest.json'),failures=[],
        evaluation_code=record(__file__),extension_code=record(ROOT/'src/gmmapro/evaluation/outdoor_full.py'))
    write_json(manifest_path,manifest)
    try:
        common=out/'surface_common_grid.npz'
        stamp=out/'surface_common_grid.json'
        if stamp.exists():
            saved=json.loads(stamp.read_text())
            if saved['source']!=source or not common.exists() or digest(common)!=saved['surface']['sha256']:raise ValueError('changed common export')
        else:
            export_surface(a.surface,job['dataset'],common)
            write_json(stamp,dict(source=source,surface=record(common)))
        with np.load(common) as z:surface={k:z[k] for k in z.files}
        invalid=~np.isfinite(surface['confidence'])
        write_json(out/'confidence_audit.json',dict(points=len(invalid),nonfinite_points=int(invalid.sum()),
            affected_raw_labels={str(k):int(v) for k,v in zip(*np.unique(surface['labels'][invalid],return_counts=True))},
            policy='preserve labels and regions; AP unavailable if any evaluated component has a nonfinite score; never replace scores or omit affected classes'))
        variants=['cc26']+(['native'] if job['method'] in ('OVI','OVO-SLAM') else [])
        tax,things,fn=taxonomy(job['dataset'])
        # Build one spatial index per identity condition, reused across radii.
        for variant in variants:
            ids=surface['cc26_ids'] if variant=='cc26' else surface['instance_ids']
            conf=confidence_table(ids,surface['confidence'])
            engine=FiveNeighborProjector(surface['xyz'],surface['labels'],ids)
            for frame,rec in zip(qm['frames'],qm['packets']):
                if digest(rec['path'])!=rec['sha256']:raise ValueError('changed GT query')
                expected=[out/'frame_metrics'/f'{variant}-{vocab}-{radius}m'/f'{frame:06d}.json' for radius in [.5,1.,2.] for vocab in ['native','common13']]
                if complete_frame(expected):continue
                with np.load(rec['path']) as z:packet={k:z[k] for k in z.files}
                neighbors=engine.neighbors(packet['query_xyz'])
                for radius in [.5,1.,2.]:
                    ps,pi=engine.decode(neighbors,radius)
                    predpath=out/'predictions'/variant/f'{frame:06d}-{radius}m.npz';predpath.parent.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(predpath,semantic=ps,instance=pi)
                    for vocab,t,th,f in [('native',tax,things,fn),('common13',COMMON_TAXONOMY,[9,10,11,12,13],lambda x:common_semantic_ids(x,job['dataset']))]:
                        current=dict(packet,gt_semantic=f(packet['gt_semantic_raw']));semantic=f(ps)
                        pq={};support=current['observed_mask']&current['static_mask']&np.isin(current['gt_semantic'],list(t))
                        for scope,low,high in [('all',0,80),('0-10m',0,10),('10-20m',10,20),('20-40m',20,40),('40-80m',40,80)]:
                            mask=support&(current['ranges_m']>=low)&(current['ranges_m']<=high if high==80 else current['ranges_m']<high)
                            pq[scope]=panoptic_counts(current['gt_semantic'][mask],current['gt_instance'][mask],semantic[mask],pi[mask],t,th)
                        row=dict(quality=score_packet(current,semantic,pi,t,th,True),ap=add_ap(current,semantic,pi,t,th,conf),panoptic=pq,prediction=record(predpath))
                        write_json(out/'frame_metrics'/f'{variant}-{vocab}-{radius}m'/f'{frame:06d}.json',row)
                write_json(out/'progress.json',dict(variant=variant,frame=frame,total=len(qm['frames'])))
        summarize(out,qm['frames'])
        manifest.update(status='complete',evaluated_frames=len(qm['frames']),aggregate=record(out/'aggregate.json'),ap=record(out/'ap_aggregate.json'),surface=record(common),
            ap_availability=record(out/'ap_availability.json'),confidence_audit=record(out/'confidence_audit.json'))
    except BaseException as e:manifest.update(status='failed',failures=[dict(type=type(e).__name__,message=str(e))]);raise
    finally:write_json(manifest_path,manifest)

if __name__=='__main__':main()
