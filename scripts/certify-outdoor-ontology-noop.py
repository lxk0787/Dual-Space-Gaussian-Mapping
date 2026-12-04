#!/usr/bin/env python3
"""Prove U13 is a no-op on the two exact-vocabulary sensor adapters."""
import argparse
import copy
import json
from pathlib import Path

from gmmapro.outdoor import load_extended_benchmark_json
from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.segmentation import CityscapesSegFormerProvider as P
from gmmapro.outdoor.unified_candidate import ROOT,BASES,SCENES,UnifiedCandidateAdapter


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--candidate',choices=('U13','U14'),default='U13')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    registry=ROOT/'reports/latest/outdoor_common_environments/scene_wise.json'
    rows=json.loads(registry.read_text())['rows'];proofs=[]
    for dataset in ('kitti360','semantickitti'):
        root=Path('/runs/outdoor-common-environments-v1')/('full-U7-'+dataset)
        source=json.loads((root/'resolved_config.json').read_text())
        manifest=json.loads((root/'manifest.json').read_text())
        state=json.loads((root/'unified_status.json').read_text())
        if state['status']!='complete' or manifest['failures']:raise ValueError('incomplete source')
        adapter=UnifiedCandidateAdapter(dataset,a.candidate,a.output,6)
        resolved=adapter.resolve(load_extended_benchmark_json(ROOT/'configs/benchmark'/BASES[a.candidate]))
        before=P._source_target_names(adapter.class_names)
        after=P._source_target_names(adapter.class_names,'coarse_ontology_v1')
        if before!=after:raise ValueError('mapping has an active fallback, cannot reuse')
        check=copy.deepcopy(resolved)
        del check['segmentation']['lightweight']['structure_taxonomy_policy']
        for key in ('dataset','input','segmentation','gmmap','evaluation','runtime','object_language_bank'):
            if check[key]!=source[key]:raise ValueError('changed numerical configuration: '+key)
        reference=next(r for r in rows if r['scene']==SCENES[dataset] and r['method']=='GMMap-U7')
        proofs.append(dict(scene=SCENES[dataset],status='analytical_noop_reuse',metrics=reference['metrics'],
            source_run=str(root),frames=len(manifest['selected_frames']),source_head=manifest.get('git_head'),
            source_records=[record(root/f) for f in ('manifest.json','resolved_config.json','raw_predictions/gmmap.npz')],
            source_names=P.CITYSCAPES_NAMES,target_names=adapter.class_names,
            full_source_head_lookup_before=before,full_source_head_lookup_after=after,
            controlled_config_equal=True,resolved_config=resolved,
            limitation='Exact lookup/reachability/config proof for all possible source predictions; NOT a fresh run, not a semantic gain.'))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(dict(candidate=a.candidate,proofs=proofs,source_registry=record(registry),
        code=[record(Path(__file__)),record(ROOT/'src/gmmapro/outdoor/segmentation.py'),record(ROOT/'src/gmmapro/outdoor/unified_candidate.py')]),indent=2)+'\n')
    print('Both full-trajectory sources certified as no-op reuse')


if __name__=='__main__':main()
