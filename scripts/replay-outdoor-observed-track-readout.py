#!/usr/bin/env python3
"""U15-R diagnostic: frozen native surface/tracks, observed-support reattachment.

No frontend, native integration or tracking is rerun. Both identity and semantic
readout differ, so timing is reported as final-map decode, not online FPS.
"""
import argparse
import json
from pathlib import Path
import os
import sys
import time
import traceback
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=('kitti360','semantickitti','tartanground'),required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--supported-only',action='store_true',help='Publish language-supported occupied samples, as legacy surface(); keep all native geometry in the source map')
    p.add_argument('--gpu',type=int,help='Required for official RayFronts kNN; text encoding and reattachment stay on CPU')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if a.dataset=='tartanground' and a.gpu is None:p.error('RayFronts evaluator requires explicit --gpu')
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES']='' if a.gpu is None else str(a.gpu)
    import torch
    torch.set_num_threads(4)
    from gmmapro.outdoor.findanything_gt_input import record
    from gmmapro.outdoor.object_language_bank import TrackLanguageBank
    from gmmapro.outdoor.language_query import encode_queries
    from gmmapro.outdoor.parallel_entities import reattach_observed_tracks,query_track_labels
    from gmmapro.outdoor.unified_candidate import UnifiedCandidateAdapter
    m=json.loads((a.source/'manifest.json').read_text())
    cfg=json.loads((a.source/'config.resolved.json').read_text())
    summary=json.loads((a.source/'summary.json').read_text())
    recovery=a.source/'evaluation_recovery.json'
    recovered=recovery.exists() and json.loads(recovery.read_text()).get('status')=='complete'
    if (not recovered and (m['status'] not in {'evaluating','complete'} or m['failures'])) or summary['frames']!=cfg['scope']['expected_frames']:
        raise ValueError('full validated source required')
    mapped=a.source/'mapped_source.json'
    frozen=json.loads(mapped.read_text())
    if frozen['status']!='complete' or frozen['selected_frames']!=cfg['selected_frames']:
        raise ValueError('immutable complete mapping frame manifest required')
    a.output.mkdir(parents=True)
    status=dict(status='running',condition=('U15-RS' if a.supported_only else 'U15-R')+' observed-track readout diagnostic, NOT a new online mapping run',
        mapping_source=record(mapped),source_files=[record(__file__),record(ROOT/'src/gmmapro/outdoor/parallel_entities.py')],
        selected_frames=cfg['selected_frames'],gt_in_mapping=False,failures=[],
        policy=dict(support_radius_m=cfg['config']['parallel_entity']['support_radius_m'],
            stable_track_observations=cfg['config']['parallel_entity']['minimum_track_views'],
            publication='language_supported_only' if a.supported_only else 'all_native_including_unknown',
            language='one valid vector permitted for already stable identity; no new birth/merge'),
        inherited_cached_mapping_timing=summary['timing'])
    def save(): (a.output/'manifest.json').write_text(json.dumps(status,indent=2,allow_nan=False)+'\n')
    save()
    try:
        with np.load(a.source/'raw_predictions/identity_surface.npz') as z:xyz=z['xyz']
        with np.load(a.source/'maps/track_support.npz') as z:support=z['xyz'];support_ids=z['track_ids']
        start=time.perf_counter()
        ids,score=reattach_observed_tracks(xyz,support,support_ids,status['policy']['support_radius_m'])
        status['spatial_decode_s']=time.perf_counter()-start
        bank=TrackLanguageBank.load(a.source/'maps/object_language_bank.npz')
        names=list(cfg['query_vocabulary']);label_ids=list(cfg['query_vocabulary'].values())
        text,_,provenance=encode_queries(bank.feature_provenance,names,device='cpu')
        table=query_track_labels(bank,text,label_ids,stable_language_only=False)
        stable_table=query_track_labels(bank,text,label_ids,stable_language_only=True)
        keys=np.asarray(sorted(table),np.int64)
        labels=np.zeros(len(ids),np.uint16);confidence=np.zeros(len(ids),np.float32)
        if len(keys):
            idx=np.searchsorted(keys,ids);valid=(idx<len(keys))&(keys[np.minimum(idx,len(keys)-1)]==ids)
            values=np.asarray([table[int(k)][0] for k in keys],np.uint16)
            cos=np.asarray([table[int(k)][1] for k in keys],np.float32)
            labels[valid]=values[idx[valid]];confidence[valid]=np.clip((cos[idx[valid]]+1)/2,0,1)
        status['coverage']=dict(identity_unlabeled=float(np.mean(ids==0)),semantic_unlabeled=float(np.mean(labels==0)),
            reattached_but_two_language_observations_required_unlabeled=float(np.mean(~np.isin(ids,list(stable_table)))),
            original_identity_unlabeled=summary['instance_unlabeled_fraction'],original_semantic_unlabeled=summary['semantic_unlabeled_fraction'],
            scope='Native exported surface, NOT GT recall')
        raw=a.output/'raw_predictions';raw.mkdir()
        publish=labels>0 if a.supported_only else np.ones(len(labels),bool)
        if not np.any(publish):raise ValueError('no published semantic support; do not run a vacuous evaluator')
        np.savez_compressed(raw/'publication_mask.npz',published=publish)
        status['publication']=dict(native_samples=len(labels),published_samples=int(publish.sum()),
            gt_queries_filtered=False,geometry_deleted=False,
            warning='GT query scope/radius unchanged. RayFronts kNN has no cutoff; nonzero predictions do not prove observed coverage.')
        np.savez_compressed(raw/'gmmap.npz',xyz=xyz[publish],labels=labels[publish],confidence=confidence[publish],instance_ids=ids[publish])
        (raw/'gmmap_ellipsoids.npz').symlink_to((a.source/'raw_predictions/gmmap_ellipsoids.npz').resolve())
        status['source_artifacts']=[record(a.source/f) for f in ('raw_predictions/identity_surface.npz','maps/track_support.npz','maps/object_language_bank.npz')]
        status['text_query']=provenance
        adapter=UnifiedCandidateAdapter(a.dataset,'U7',a.output,-1 if a.gpu is None else a.gpu,0)
        adapter.selected=cfg['selected_frames']
        adapter.contract=dict(candidate='U15-R',scope=cfg['scope'],gt_in_mapping=False,vocabulary_in_identity=False)
        status['status']='evaluating';save()
        status['evaluation']=adapter.evaluate(raw/'gmmap.npz',cfg['selected_frames'])
        status['status']='complete'
    except BaseException as e:
        status.update(status='failed',failures=[dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc())]);raise
    finally:save()


if __name__=='__main__':main()
