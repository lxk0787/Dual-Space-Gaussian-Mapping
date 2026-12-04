#!/usr/bin/env python3
"""Matched posterior-vs-cosine control, verifying the old output while decoding."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
from gmmapro.outdoor.field_replay import atomic_json,digest
from gmmapro.outdoor.field_snapshot import QuerySnapshot
from gmmapro.outdoor.object_language_bank import TrackLanguageBank
from gmmapro.outdoor.coverage_field_readout import coverage_probabilities
from gmmapro.outdoor.provisional_language_readout import query_provisional_language
from gmmapro.outdoor.object_posterior_readout import query_object_posteriors,LOGIT_SCALE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--provisional',type=Path,required=True);p.add_argument('--field-run',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=Path(__file__).resolve().parents[1]
    source=json.loads((a.provisional/'manifest.json').read_text())
    config=json.loads((a.provisional/'resolved_config.json').read_text())
    if source.get('status')!='complete' or config.get('condition')!='provisional_language_parent_prior_readout_v1':
        raise ValueError('complete provisional control required')
    if digest(a.provisional/'raw_predictions/gmmap.npz')!=source['prediction_sha256']:
        raise ValueError('mutated control prediction')
    for path,sha in source['sources'].items():
        if digest(path)!=sha:raise ValueError('mutated bound control source: '+path)
    required=[a.field_run/'manifest.json',a.field_run/'field_map/field_query.npz',
              a.field_run/'field_map/field_language_bank.npz',a.cache/'query_features.npz',a.cache/'manifest.json']
    for path in required:
        if source['sources'].get(str(path))!=digest(path):raise ValueError('not the bound field/cache: '+str(path))
    runtime=json.loads((root/'configs/benchmark/outdoor_field_v1.json').read_text())
    sys.path.insert(0,str(Path(runtime['native_build'])/'python'))
    import gmmap_cpp
    if source['sources'].get(str(Path(gmmap_cpp.__file__)))!=digest(gmmap_cpp.__file__):
        raise ValueError('native runtime differs from matched control')
    backend=QuerySnapshot.load(a.field_run/'field_map/field_query.npz')
    bank=TrackLanguageBank.load(a.field_run/'field_map/field_language_bank.npz')
    with np.load(a.cache/'query_features.npz',allow_pickle=False) as z:text=z['features'];vocabulary=z['label_ids']
    with np.load(a.provisional/'raw_predictions/gmmap.npz',allow_pickle=False) as z:control={k:z[k].copy() for k in z.files}
    a.output.mkdir(parents=True,exist_ok=False);raw=a.output/'raw_predictions';raw.mkdir()
    xyz=control['xyz'];labels=np.zeros(len(xyz),np.uint16);confidence=np.zeros(len(xyz),np.float32)
    tick=time.perf_counter();chunk=backend.config.query_chunk_points;class_mass_error=0.
    for start in range(0,len(xyz),chunk):
        selected=slice(start,start+chunk)
        ids,q,_=coverage_probabilities(backend,xyz[selected],backoff_active_unknown=config['backoff_active_unknown'])
        old_label,old_conf,_,_=query_provisional_language(q,ids,bank,text,vocabulary,top_k=backend.config.top_k)
        if not np.array_equal(old_label,control['labels'][selected]) or not np.array_equal(old_conf,control['confidence'][selected]):
            raise ValueError('same-stream weighted-cosine control did not reproduce exactly')
        labels[selected],confidence[selected],_,audit=query_object_posteriors(q,ids,bank,text,vocabulary,top_k=backend.config.top_k)
        class_mass_error=max(class_mass_error,float(np.max(np.abs(audit['class_scores'].sum(1)-audit['available_mass']))))
        atomic_json(a.output/'progress.json',dict(points=min(start+chunk,len(xyz)),total=len(xyz)))
    np.savez_compressed(raw/'gmmap.npz',xyz=xyz,labels=labels,confidence=confidence,instance_ids=control['instance_ids'])
    with np.load(raw/'gmmap.npz',allow_pickle=False) as z:
        assert np.array_equal(z['xyz'],xyz) and np.array_equal(z['instance_ids'],control['instance_ids'])
    sources=required+[a.provisional/'manifest.json',a.provisional/'resolved_config.json',
        a.provisional/'raw_predictions/gmmap.npz',Path(__file__).resolve(),
        root/'src/gmmapro/outdoor/object_posterior_readout.py',root/'src/gmmapro/outdoor/provisional_language_readout.py',
        root/'src/gmmapro/outdoor/coverage_field_readout.py',Path(gmmap_cpp.__file__)]
    atomic_json(a.output/'resolved_config.json',dict(condition='object_posterior_mixture_readout_v1',
        inherited=config,logit_scale=LOGIT_SCALE,logit_scale_origin='frozen segmentation.py region frontend',
        confidence='unconditional mixture winner mass, not conditional renormalized confidence',
        same_encoder_and_query_vocabulary=True))
    atomic_json(a.output/'manifest.json',dict(status='complete',frames=source['frames'],accuracy_evaluated=False,
        online_verified=False,same_surface_and_R_identity=True,weighted_cosine_control_bitwise_equal=True,
        decode_seconds=time.perf_counter()-tick,statistics=dict(points=len(xyz),known_semantics=int(np.count_nonzero(labels)),
            changed_labels=int(np.count_nonzero(labels!=control['labels'])),maximum_class_mass_error=class_mass_error),
        prediction_sha256=digest(raw/'gmmap.npz'),sources={str(path):digest(path) for path in sources},
        limitation='separate semantic aggregation control; confidence formula intentionally changes; no automatic transfer'))


if __name__=='__main__':main()
