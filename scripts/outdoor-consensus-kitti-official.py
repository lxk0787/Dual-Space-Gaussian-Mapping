"""Official output adapter for frozen consensus gates; no change to evaluators."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from gmmapro.outdoor.semantic_map import aggregate_rayfronts_voxel_labels
from gmmapro.outdoor.ellipsoid_instances import (
    HierarchicalEllipsoidInstanceConfig,cluster_surface_instances_hierarchical_ellipsoid,
    merge_instance_cores_by_entity_evidence)

ROOT=Path(__file__).resolve().parents[1]


def prepare(output,mapper,graph,frozen,xyz,labels,confidence,e):
    """Freeze predictions before any evaluator/GT call. Same v22 output rules."""
    for name,values in (('xyz',xyz),('confidence',confidence),('means',e['means']),('covariances',e['covariances'])):
        if not np.isfinite(values).all():raise ValueError(f'nonfinite prediction geometry: {name}')
    gm=frozen['gmmap'];ev=frozen['evaluation']
    weights=np.ones(len(labels),np.float64)
    if gm.get('official_surface_weighting','uniform')=='confidence':
        weights=np.maximum(confidence.astype(np.float64),1.e-6)**float(gm.get('official_surface_confidence_power',1.))
    if gm.get('official_surface_projection','raw_samples')=='protocol_voxel_centers':
        xyz,labels,confidence=aggregate_rayfronts_voxel_labels(xyz,labels,weights,float(ev.get('voxel_m',1.)))
    elif gm.get('official_surface_projection','raw_samples')!='raw_samples':
        raise ValueError('unsupported frozen projection')
    h=dict(ev['hierarchical_ellipsoid'])
    h['core_radius_by_label']=tuple(sorted((int(k),float(v)) for k,v in h['core_radius_by_label'].items()))
    h['structure_labels']=tuple(h.get('structure_labels',()))
    occ=~e['is_free'].astype(bool)
    ids,diagnostic=cluster_surface_instances_hierarchical_ellipsoid(xyz,labels,e['means'][occ],e['covariances'][occ],e['semantic_labels'][occ],
        e['appearance_mean'][occ],e['appearance_variance'][occ],e['appearance_weight'][occ],
        instance_label_ids=tuple(ev.get('instance_label_ids',(11,26))),config=HierarchicalEllipsoidInstanceConfig(**h),return_diagnostics=True)
    before=ids.copy()
    ids=merge_instance_cores_by_entity_evidence(ids,labels,graph.decode(mapper.assign_occupied_component_ids(xyz)))
    np.savez_compressed(output/'official_surface.npz',xyz=xyz,labels=labels,confidence=confidence,instance_ids=ids)
    return dict(points=len(xyz),hierarchical=diagnostic,graph_changed_ids=int(np.count_nonzero(before!=ids)),
        projection=gm.get('official_surface_projection','raw_samples'),weighting=gm.get('official_surface_weighting','uniform'))


def evaluate(output,reference):
    from gmmapro.evaluation.kitti360 import discover_windows,write_semantic_predictions,write_instance_predictions,write_ground_truth_list
    ref=json.loads((reference/'manifest.json').read_text())
    root=Path(ref['dataset_root'])
    expected=set(ref['official_eval_windows'])
    windows=[w for w in discover_windows(root,0,'train') if str(w.path.relative_to(root)) in expected]
    if {str(w.path.relative_to(root)) for w in windows}!=expected:raise ValueError('official window set mismatch')
    with np.load(output/'official_surface.npz') as z:
        xyz=z['xyz'];labels=z['labels'].astype(np.uint8);ids=z['instance_ids']
    records={}
    for kind in ('static','dynamic'):
        selected=[w for w in windows if w.kind==kind];records[kind]={}
        for task in ('semantic','instance'):
            directory=output/'official_predictions/gmmap'/task/kind
            if task=='semantic':
                projection=write_semantic_predictions(selected,xyz,labels,directory,k=ref['eval_k'],max_distance_m=ref['eval_max_distance_m'])
            else:
                projection=write_instance_predictions(selected,xyz,ids,labels,directory,k=ref['eval_k'],max_distance_m=ref['eval_max_distance_m'])
            gt=write_ground_truth_list(selected,directory/'ground_truth_windows.txt')
            command=[sys.executable,str(ROOT/'scripts'/f'run-kitti360-official-{task}-eval.py'),
                '--dataset-root',str(root),'--predictions-root',str(directory),'--ground-truth-list',str(gt),
                '--export-dir',str(directory/'eval'),'--quiet']
            result=subprocess.run(command,capture_output=True,text=True)
            (directory/'official_stdout.log').write_text(result.stdout)
            (directory/'official_stderr.log').write_text(result.stderr)
            if result.returncode:raise RuntimeError(f'official {kind}/{task} exit {result.returncode}')
            payload=json.loads(result.stdout)
            records[kind][task+'_eval']=payload
            records[kind][task+'_projection']=projection
    (output/'scene_metrics.json').write_text(json.dumps({'gmmap':{'official_eval_by_kind':records}},indent=2)+'\n')
    return dict(records=records,windows=ref['official_eval_windows'],empty_windows=ref['official_eval_empty_windows_skipped'],
        eval_k=ref['eval_k'],eval_max_distance_m=ref['eval_max_distance_m'])
