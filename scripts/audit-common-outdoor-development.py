#!/usr/bin/env python3
"""Full Downtown crossed controls with input, geometry and resource checks."""
import argparse
import json
from pathlib import Path

import numpy as np

from gmmapro.outdoor.findanything_gt_input import record


def read(path):return json.loads(Path(path).read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs-root',type=Path,default=Path('/runs/outdoor-common-environments-v1'))
    p.add_argument('--output',type=Path,default=Path('reports/latest/outdoor_common_environments/development.json'))
    a=p.parse_args();base=Path('/runs/outdoor-taxonomy-u3-20260915/full-Downtown')
    b=read(base/'evaluation/summary.json');bm=read(base/'scene_metrics.json')['gmmap']
    frames=read(base/'manifest.json')['selected_frames'];rows=[]
    for candidate in ('U4','U5','U6','U7'):
        run=a.runs_root/f'full-{candidate}-Downtown'
        state=read(run/'unified_status.json') if (run/'unified_status.json').exists() else {}
        row=dict(candidate=candidate,status=state.get('status','not_run'),failures=state.get('failures',[]))
        rows.append(row)
        if state.get('status')!='complete':continue
        m=read(run/'evaluation/summary.json');stats=read(run/'scene_metrics.json')['gmmap']
        if read(run/'manifest.json')['selected_frames']!=frames:raise ValueError('full frame parity failed')
        if m['protocol']!=b['protocol'] or m['artifacts']['ground_truth']['sha256']!=b['artifacts']['ground_truth']['sha256']:raise ValueError('GT protocol changed')
        with np.load(base/'raw_predictions/gmmap_ellipsoids.npz') as x,np.load(run/'raw_predictions/gmmap_ellipsoids.npz') as y:
            geometry={k:bool(np.array_equal(x[k],y[k])) for k in ('means','covariances','component_ids','is_free')}
            if np.any(y['semantic_labels'][y['is_free'].astype(bool)]):raise ValueError('free semantic leakage')
        if candidate!='U6' and not all(geometry.values()):raise ValueError('unexpected native geometry change')
        exact=[]
        for fid in frames:
            with np.load(base/'frozen_predictions'/f'{fid:06d}.npz') as x,np.load(run/'frozen_predictions'/f'{fid:06d}.npz') as y:
                exact.append(all(np.array_equal(x[k],y[k]) for k in ('labels','confidence')))
        if candidate in ('U4','U6','U7') and not all(exact):raise ValueError(candidate+' frontend inputs changed')
        delta={k:m['metrics'][k]-b['metrics'][k] for k in ('miou','fmiou','accuracy')}
        row.update(status='validated_complete',semantic_metrics={k:m['metrics'][k] for k in ('miou','fmiou','accuracy')},
            per_class_iou=m['metrics']['per_class_iou'],delta=delta,geometry_bitwise_equal=geometry,
            frontend_bitwise_equal_frames=sum(exact),frames=len(frames),
            serialized=stats['serialized'],base_serialized=bm['serialized'],
            overrides=stats['statistics']['semantic_region_surface_overrides'],base_overrides=bm['statistics']['semantic_region_surface_overrides'],
            postprocess_s=stats['postprocess_s'],base_postprocess_s=bm['postprocess_s'],
            timing=record(run/'frame_timing.json'),sources=[record(run/f) for f in ('manifest.json','resolved_config.json','scene_metrics.json','evaluation/summary.json')])
        if candidate=='U4':
            row['decision']='No material accuracy gain: preserve as negative/inconclusive decoder ablation, do not promote on floating-point-scale improvement'
        elif candidate=='U5':
            row['accuracy_gate']=delta['miou']>=.005 and delta['fmiou']>=-.01
            row['decision']='Eligible for unified transfer validation, not yet promoted' if row['accuracy_gate'] else 'Stop U5 expansion; full Downtown accuracy gate failed'
        elif candidate=='U6':
            row['byte_ratio']=stats['serialized']['total_with_object_language_bank']/bm['serialized']['total_with_object_language_bank']
            row['integration_time_ratio']=stats['integration_s']['mean']/bm['integration_s']['mean']
            row['accuracy_gate']=delta['miou']>=-.005 and delta['fmiou']>=-.01
            row['resource_gate']=row['byte_ratio']<=.8 or row['integration_time_ratio']<=.7
            row['decision']='Eligible for unified transfer, not yet promoted' if row['accuracy_gate'] and row['resource_gate'] else 'Stop U6 expansion; registered accuracy/resource gate failed'
        else:
            with np.load(base/'raw_predictions/gmmap.npz') as x,np.load(run/'raw_predictions/gmmap.npz') as y:
                row['semantic_surface_bitwise_equal']={k:bool(np.array_equal(x[k],y[k])) for k in ('xyz','labels','confidence')}
                row['instance_labels_changed']=int(np.count_nonzero(x['instance_ids']!=y['instance_ids'])) if x['instance_ids'].shape==y['instance_ids'].shape else None
            row['correctness_gate']=all(row['semantic_surface_bitwise_equal'].values()) and delta['miou']==0 and delta['fmiou']==0
            row['entity_cache_statistics']={k:v for k,v in stats['statistics'].items() if k.startswith('entity_geometry_')}
            row['identity_graph']=stats['decoder']['identity_graph'];row['base_identity_graph']=bm['decoder']['identity_graph']
            row['decision']='Geometry-domain correctness gate passed; instance-quality improvement NOT established without full KITTI tests' if row['correctness_gate'] else 'Do not promote U7: unexpected semantic/geometry side effects'
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(dict(base=record(base/'evaluation/summary.json'),rows=rows,
        stochastic_significance='Not measured, one seed development only'),indent=2,allow_nan=False)+'\n')
    print(json.dumps([dict(candidate=r['candidate'],status=r['status'],delta=r.get('delta'),decision=r.get('decision')) for r in rows],indent=2))


if __name__=='__main__':main()
