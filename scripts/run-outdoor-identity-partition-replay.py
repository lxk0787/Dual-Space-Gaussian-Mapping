#!/usr/bin/env python3
"""Full-trajectory decoder ablation; reuse frozen online evidence, not GT IDs."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback

import numpy as np
from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.identity_core_partition import decode_identity_cores
from gmmapro.outdoor.ellipsoid_instances import merge_instance_cores_by_entity_evidence

ROOT=Path(__file__).resolve().parents[1]
SCENES={'kitti360':955,'semantickitti':4071,'Downtown':103,'Gascola':112,'SeasonalForestAutumn':145}


def read(path):return json.loads(Path(path).read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate',choices=('U11','U12'),required=True)
    p.add_argument('--scene',choices=tuple(SCENES),required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--decode-only',action='store_true')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    policy_path=ROOT/'configs/benchmark/outdoor_identity_core_partition_v1.json'
    policy=read(policy_path);base=policy['conditions'][a.candidate]
    parent=Path('/runs/outdoor-common-environments-v1' if base=='U7' else '/runs/outdoor-deadline-20260919')/('full-'+base+'-'+a.scene)
    previous=read(parent/'manifest.json');state=read(parent/'unified_status.json')
    if state['status']!='complete' or previous['failures'] or len(previous['selected_frames'])!=SCENES[a.scene]:
        raise ValueError('require complete fixed full trajectory')
    if previous['unified_contract']['gt_in_mapping']:raise ValueError('GT evidence forbidden')
    source=parent/'raw_predictions/gmmap_instance_decode_inputs.npz'
    frozen=parent/'raw_predictions/gmmap.npz'
    original=read(parent/'resolved_config.json')
    graph=dict(original['evaluation'].get('online_instance_graph',{}))
    if graph.get('spatial_mode_partition',{}).get('enabled') or graph.get('track_surface_partition'):
        raise ValueError('cached input excludes a later partition; unsupported reference')
    a.output.mkdir(parents=True)
    manifest=dict(status='running',candidate=a.candidate,scene=a.scene,source_candidate=base,
        selected_frames=previous['selected_frames'],scope=policy['scope'],gt_in_decoder=False,
        replayed_mapping=False,seed=0,policy=record(policy_path),
        sources=[record(p) for p in (source,frozen,parent/'manifest.json',parent/'resolved_config.json')],
        code=[record(Path(__file__)),record(ROOT/'src/gmmapro/outdoor/identity_core_partition.py')],
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),failures=[])
    def publish():
        (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    publish()
    try:
        with np.load(source) as z,np.load(frozen) as f:
            values={k:z[k].copy() for k in z.files}
            if not all(np.array_equal(z[k],f[k]) for k in ('xyz','labels','confidence')):
                raise ValueError('cached surface changed after identity stage')
            opts={k:v for k,v in graph.items() if k in ('minimum_core_support_fraction','minimum_entity_purity','minimum_entity_margin','minimum_cores_per_merge','require_same_semantic_label')}
            legacy=merge_instance_cores_by_entity_evidence(z['core_ids'],z['labels'],z['entity_ids'],**opts)
            if not np.array_equal(legacy,f['instance_ids']):raise ValueError('legacy exact reconstruction failed')
            manifest['legacy_exact']=True
        with np.load(parent/'raw_predictions/gmmap_ellipsoids.npz') as e:
            free=e['is_free'].astype(bool)
            if np.any(e['semantic_labels'][free]) or np.any(np.isin(values['occupied_component_ids'],e['component_ids'][free])):
                raise ValueError('free component evidence leak')
        graph['core_partition']=policy['core_partition']
        radii={int(k):float(v) for k,v in original['evaluation']['hierarchical_ellipsoid']['core_radius_by_label'].items()}
        start=time.perf_counter()
        ids,diag=decode_identity_cores(values['xyz'],values['core_ids'],values['labels'],values['entity_ids'],values['occupied_component_ids'],
            graph_mapping=graph,radius_by_label=radii)
        manifest['decode_s']=time.perf_counter()-start
        manifest['decoder']=diag
        manifest['changed_id_points']=int(np.count_nonzero(ids!=legacy))
        original['evaluation']['online_instance_graph']=graph
        original['condition']=policy['scope']+'; '+a.candidate
        (a.output/'resolved_config.json').write_text(json.dumps(original,indent=2,allow_nan=False)+'\n')
        surface=a.output/'surface.npz'
        np.savez_compressed(surface,xyz=values['xyz'],labels=values['labels'],confidence=values['confidence'],instance_ids=ids)
        with np.load(surface) as out,np.load(frozen) as old:
            if not all(np.array_equal(out[k],old[k]) for k in ('xyz','labels','confidence')):raise ValueError('semantic reuse proof failed')
        manifest.update(semantic_prediction_exact=True,surface=record(surface),status='decoded',
            peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
            additional_persistent_map_state_bytes=0,
            caveat='Decoder-local IDs, not a new online tracker. Serialization above counts prediction output; retained source map/bank bytes are separate. No native Gaussian/semantic changes.')
        publish()
        if a.decode_only:return
        # Only now enter evaluators, which may read GT. Mapping was never rerun.
        evaluation=a.output/'evaluation'
        if a.scene=='kitti360':
            mapped=a.output/'mapped_source.json'
            mapped.write_text(json.dumps(dict(status='complete',selected_frames=previous['selected_frames']))+'\n')
            command=[sys.executable,str(ROOT/'scripts/evaluate-kitti360-fullscene-surface.py'),
                '--surface',str(surface),'--source-manifest',str(mapped),'--output',str(evaluation)]
        elif a.scene=='semantickitti':
            command=[sys.executable,str(ROOT/'scripts/evaluate-semantickitti-surface.py'),
                '--surface',str(surface),'--sequence','8','--start','0','--end','4071',
                '--max-distance-m','.5','--query-workers','4','--output',str(evaluation)]
        else:command=None
        if command:
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='';env['OPENBLAS_NUM_THREADS']='1';env['OMP_NUM_THREADS']='4'
            with (a.output/'evaluation.log').open('w') as log:
                status=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=env)
            manifest['evaluation_command']=dict(command=command,returncode=status.returncode)
            if status.returncode:raise RuntimeError('official evaluation failed; see evaluation.log')
        spec=importlib.util.spec_from_file_location('replay_metrics',ROOT/'scripts/report-outdoor-unified-candidate.py')
        helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
        dataset=a.scene if a.scene in ('kitti360','semantickitti') else 'tartanground'
        metrics=helper.finite(helper.evaluate_metrics(dataset,a.output if command else parent,scope=previous['unified_contract']['scope']))
        manifest['evaluation_reused']=command is None
        if command is None:
            manifest['reuse_reason']='exact xyz/semantic/confidence arrays on the same full trajectory; persistent 3D instance GT unavailable'
            manifest['evaluation_source']=record(parent/'evaluation/summary.json')
        manifest.update(status='complete',metrics=metrics)
    except BaseException as exc:
        manifest.update(status='failed',failures=[dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())]);raise
    finally:publish()
    print(json.dumps(dict(status=manifest['status'],scene=a.scene,decode_s=manifest['decode_s'],split_cores=manifest['decoder']['core_partition']['split_cores'])))


if __name__=='__main__':main()
