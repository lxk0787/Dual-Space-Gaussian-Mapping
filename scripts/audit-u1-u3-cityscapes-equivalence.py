#!/usr/bin/env python3
"""Certify prediction-policy reuse, not a fabricated fresh KITTI inference run."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gmmapro.outdoor import load_extended_benchmark_json
from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.semantic_map import SemanticPrediction
from gmmapro.outdoor.segmentation import HybridLightweightSemanticProvider, LocalClassEvidence
from gmmapro.outdoor.unified_candidate import UnifiedCandidateAdapter, BASES, ROOT, CITY_NAMES, CITY_IDS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('/runs/outdoor-unified-20260915/full-kitti360'))
    p.add_argument('--output',type=Path,default=Path('reports/latest/outdoor_common_environments/kitti_reuse.json'))
    a=p.parse_args();resolved={};providers=[]
    for candidate in ('U1','U3'):
        adapter=UnifiedCandidateAdapter('kitti360',candidate,Path('/runs/not-created-equivalence'),3)
        c=adapter.resolve(load_extended_benchmark_json(ROOT/'configs/benchmark'/BASES[candidate]))
        resolved[candidate]=c;light=c['segmentation']['lightweight']
        s=SimpleNamespace(reachable_class_names=CITY_NAMES)
        q=SimpleNamespace(target_class_names=CITY_NAMES,target_label_ids=np.asarray(CITY_IDS),
            minimum_confidence=light['minimum_confidence'],retain_region_class_scores=True,dense_local_completion=True)
        h=HybridLightweightSemanticProvider(s,q,proposal_label_ids=light['proposal_override_label_ids'],
            override_margin=light['proposal_override_margin'],fusion_policy=light['fusion_policy'],
            local_support_policy=light['local_support_policy'],local_parent_taxonomy=light.get('local_parent_taxonomy'),
            recent_fine_support=light.get('recent_fine_support'),require_complete_taxonomy=True,
            minimum_log_likelihood_ratio=light['minimum_log_likelihood_ratio'])
        if h.taxonomy_candidate_class_names or h.recent_fine_support is not None:raise ValueError('not an empty local route')
        providers.append(h)
    for key in ('gmmap','evaluation','input','runtime','object_language_bank'):
        if resolved['U1'][key]!=resolved['U3'][key]:raise ValueError('non-frontend policy changed: '+key)
    l1=resolved['U1']['segmentation']['lightweight'];l3=resolved['U3']['segmentation']['lightweight']
    changes={k for k in set(l1)|set(l3) if l1.get(k)!=l3.get(k)}
    if not changes<= {'fusion_policy','local_support_policy','local_parent_taxonomy','recent_fine_support'}:raise ValueError('model/proposal settings changed')
    rng=np.random.default_rng(19);checks=0
    # Every class can be an arbitrarily confident local winner. Empty candidate
    # indices make eligible identically false, independent of the test samples.
    for index in range(len(CITY_IDS)):
        for gap in (0.,.1,1.,100.):
            shape=(19,19)
            b=SemanticPrediction(np.broadcast_to(np.array(CITY_IDS,np.uint16)[:,None],shape).copy(),rng.random(shape).astype(np.float32))
            q=SemanticPrediction(b.labels.T.copy(),rng.random(shape).astype(np.float32))
            e=LocalClassEvidence(np.full(shape,index),rng.random(shape),np.full(shape,gap),rng.random(shape))
            output=[]
            for h in providers:
                h.structure_provider.predict=lambda _:b
                h.proposal_provider.predict=lambda _:q
                h.proposal_provider.last_local_class_evidence=e
                output.append(h.predict(None))
            for key in ('labels','confidence'):
                np.testing.assert_array_equal(getattr(output[0],key),getattr(output[1],key))
            checks+=1
    status=json.loads((a.source/'unified_status.json').read_text())
    manifest=json.loads((a.source/'manifest.json').read_text())
    original=json.loads((a.source/'resolved_config.json').read_text())
    for key in ('gmmap','evaluation','input','runtime','object_language_bank','segmentation'):
        if original[key]!=resolved['U1'][key]:raise ValueError('saved U1 settings changed: '+key)
    if status['status']!='complete' or manifest['unified_contract']['candidate']!='U1' or len(manifest['selected_frames'])!=955:raise ValueError('source full run invalid')
    result=dict(status='analytical_policy_equivalent_reuse',source_candidate='U1',candidate='U3',dataset='kitti360',
        explanation='All 19 target names are closed-branch reachable: both local candidate sets are empty, the overlay is identically a no-op; identical proposal/encoder, geometry, identity, bank and evaluator config. Reuse original 955-frame predictions, not a new inference/timing experiment.',
        changed_inactive_fields=sorted(changes),synthetic_checks=checks,frames=955,
        output_labels_confidence_equal=True,independent_empirical_replication=False,
        sources=[record(a.source/f) for f in ('unified_status.json','manifest.json','resolved_config.json','raw_predictions/gmmap.npz','evaluation/scene_metrics.json')],
        code=[record(__file__),record(ROOT/'src/gmmapro/outdoor/segmentation.py'),record(ROOT/'src/gmmapro/outdoor/unified_candidate.py')],
        resolved_policies=resolved)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('resolved_policies','sources','code')},indent=2))


if __name__=='__main__':main()
