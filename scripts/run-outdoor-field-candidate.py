#!/usr/bin/env python3
"""Capture once, replay bounded field ablations, or verify the online path."""
import argparse
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]


def module(name):
    spec=importlib.util.spec_from_file_location(name.replace('-','_'),ROOT/'scripts'/name)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


def replay(args):
    import numpy as np
    from gmmapro.outdoor.field_replay import ReplayReader, atomic_json, digest
    from gmmapro.outdoor.field_evidence import FieldConfig
    from gmmapro.outdoor.field_backend import FieldBackend
    from gmmapro.outdoor.field_observer import decode_surface
    from gmmapro.outdoor.ellipsoid_instances import OnlineEllipsoidInstanceGraphConfig
    from gmmapro.outdoor.field_readout import sample_observed_support_grid
    cfg=json.loads(args.config.read_text());settings=dict(cfg['field'],stage=args.stage)
    sys.path.insert(0,str(Path(cfg['native_build'])/'python'))
    if args.diffusion_lambda is not None:settings['diffusion_lambda']=args.diffusion_lambda
    if args.device:settings['device']=args.device
    config=FieldConfig.from_mapping(settings)
    reader=ReplayReader(args.replay)
    binding=reader.manifest.get('publication_binding')
    if not binding:
        raise ValueError('unbound capture: regenerate with publication hashes; never borrow another final map')
    for name,sha in binding['reference_files'].items():
        if digest(args.reference/name)!=sha:raise ValueError('reference publication hash mismatch: '+name)
    if digest(args.replay/'query_features.npz')!=binding['query_features_sha256']:
        raise ValueError('query embedding hash mismatch')
    if args.stage in ('O','S') and not reader.manifest['provenance']['capture_regions']:
        raise ValueError('O/S needs causally captured residual regions/features')
    args.output.mkdir(parents=True,exist_ok=False)
    backend=FieldBackend(config,OnlineEllipsoidInstanceGraphConfig(**reader.manifest['provenance']['graph_config']),
                         reader.manifest['provenance']['feature_provenance'])
    status=dict(status='running',mode='replay',stage=args.stage,source_replay_sha256=digest(args.replay/'manifest.json'),
                accuracy_evaluated=False,failures=[],resolved_field=asdict(config),timing_scope='cached observation update and decode, not end-to-end')
    atomic_json(args.output/'manifest.json',status)
    signatures=[]
    try:
        for obs,snapshot,lineage in reader:
            decoded,row=backend.update(obs,snapshot,lineage)
            import hashlib
            signatures.append(dict(index=obs.index,labels_sha256=hashlib.sha256(decoded.tobytes()).hexdigest()))
            if (obs.index+1)%50==0:
                atomic_json(args.output/'progress.json',dict(frames=obs.index+1,total=len(reader.manifest['records'])))
                print('replayed',obs.index+1,flush=True)
        backend.save(args.output/'field_map')
        reference=args.reference
        with np.load(reference/'raw_predictions/gmmap_instance_decode_inputs.npz',allow_pickle=False) as z:
            surface={k:z[k].copy() for k in z.files}
        resolved=json.loads((reference/'startup_resolved_config.json').read_text())
        text=None;ids=None
        if args.stage in ('O','S'):
            query=args.replay/'query_features.npz'
            if not query.is_file():raise ValueError('capture did not publish same-encoder query features')
            with np.load(query,allow_pickle=False) as z:text=z['features'];ids=z['label_ids']
        ev=resolved['evaluation'];radii={int(k):v for k,v in ev['hierarchical_ellipsoid']['core_radius_by_label'].items()}
        xyz,labels,confidence,identity=decode_surface(backend,surface['xyz'],surface['labels'],surface['confidence'],
            surface['core_ids'],ev.get('online_instance_graph',{}),radii,text_features=text,label_ids=ids)
        raw=args.output/'raw_predictions';raw.mkdir()
        np.savez_compressed(raw/'gmmap.npz',xyz=xyz,labels=labels,confidence=confidence,instance_ids=identity)
        atomic_json(args.output/'resolved_config.json',dict(reference=resolved,field=asdict(config),mode='replay'))
        atomic_json(args.output/'frame_timing.json',backend.timings)
        atomic_json(args.output/'decoded_label_signatures.json',signatures)
        status.update(status='complete',frames=len(signatures),surface_sha256=digest(raw/'gmmap.npz'),statistics=backend.ledger.statistics())
    except BaseException as error:
        status.update(status='failed',failures=[dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc())]);raise
    finally:atomic_json(args.output/'manifest.json',status)


def online(args):
    from gmmapro.outdoor.unified_candidate import validate_proposals
    from gmmapro.outdoor.field_dataset import FieldDatasetAdapter
    from gmmapro.outdoor.field_observer import OutdoorFieldObserver
    from gmmapro.outdoor.field_replay import atomic_json,digest
    from gmmapro.outdoor.config import load_extended_benchmark_json
    from gmmapro.outdoor import organized_lidar_config_from_mapping
    config=json.loads(args.config.read_text())
    settings=dict(config['field'],stage=args.stage)
    if args.diffusion_lambda is not None:settings['diffusion_lambda']=args.diffusion_lambda
    if args.device:settings['device']=args.device
    class Adapter(FieldDatasetAdapter):
        def make_observer(self, resolved, provider, graph):
            if graph is None:raise ValueError('field requires causal proposal tracker')
            self.observer=OutdoorFieldObserver(settings,args.output,args.proposals,graph.config,
                replay_dir=args.replay,capture_only=args.mode=='capture',capture_regions=args.capture_regions,
                disk_budget_bytes=int(config['replay_disk_budget_gib'])*(1<<30))
            return self.observer
        def evaluate(self,surface,selected):
            if selected!=self.selected:raise ValueError('changed frame selection')
            return dict(status='mapping_only_ready_for_v4_scorer',accuracy_evaluated=False)
    sensor=None if args.sensor_job is None else json.loads(args.sensor_job.read_text())
    adapter=Adapter(args.dataset,'U18',args.output,args.gpu,args.smoke_frames,sensor_job=sensor)
    runner=module('run-semantickitti-outdoor-benchmark.py')
    runtime=runner.arguments(['--config',str(ROOT/config['reference_config']),
        '--runs-root',str(args.output),'--gpu',str(args.gpu),'--methods','gmmap',
        '--instance-proposal-cache',str(args.proposals),'--gmmap-cuda',
        '--gmmap-native-build-dir',str(config['native_build']), '--num-threads','4',
        '--sequence',str(sensor['sequence']) if sensor else ('0' if args.dataset=='kitti360' else '8'),
        '--seed',str(sensor['seed']) if sensor else '0'])
    base=adapter.resolve(load_extended_benchmark_json(runtime.config))
    organized=organized_lidar_config_from_mapping(base['gmmap'],default_max_range_m=80.)
    data=adapter.make_dataset(organized)
    validate_proposals(json.loads((args.proposals/'manifest.json').read_text()),adapter.scope,data,args.proposals,args.dataset)
    args.output.mkdir(parents=True,exist_ok=False)
    atomic_json(args.output/'startup_resolved_config.json',base)
    atomic_json(args.output/'field_resolved_config.json',dict(settings=settings,capture_only=args.mode=='capture',capture_regions=args.capture_regions))
    runner.main(runtime,adapter)
    # Query features are not mapping inputs; cached for vocabulary-only replay.
    if args.replay:
        import numpy as np
        provider=adapter.observer.provider
        while not hasattr(provider,'text'):
            provider=getattr(provider,'proposal_provider',getattr(provider,'provider',None))
            if provider is None:raise ValueError('missing same-encoder query features')
        np.savez_compressed(args.replay/'query_features.npz',features=provider.text.detach().float().cpu().numpy(),label_ids=provider.target_label_ids)
        manifest=json.loads((args.replay/'manifest.json').read_text())
        manifest['publication_binding']=dict(reference_root=str(args.output.resolve()),
            reference_files={name:digest(args.output/name) for name in ('raw_predictions/gmmap_instance_decode_inputs.npz','startup_resolved_config.json')},
            query_features_sha256=digest(args.replay/'query_features.npz'))
        atomic_json(args.replay/'manifest.json',manifest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('capture','replay','online'),required=True)
    p.add_argument('--dataset',choices=('kitti360','semantickitti'),required=True)
    p.add_argument('--stage',choices=('Q','R','F','D','O','S'),default='F')
    p.add_argument('--config',type=Path,default=ROOT/'configs/benchmark/outdoor_field_v1.json')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--replay',type=Path)
    p.add_argument('--reference',type=Path)
    p.add_argument('--proposals',type=Path)
    p.add_argument('--gpu',type=int)
    p.add_argument('--sensor-job',type=Path,help='Strict sensor-only manifest; never an evaluator job')
    p.add_argument('--device',choices=('cpu','cuda:0'))
    p.add_argument('--smoke-frames',type=int,choices=(0,2),default=0)
    p.add_argument('--capture-regions',action='store_true')
    p.add_argument('--diffusion-lambda',type=float,choices=(0.,.1,.3))
    args=p.parse_args()
    if args.mode=='replay':
        if not args.replay or not args.reference:p.error('replay requires --replay and --reference')
        replay(args)
    else:
        if args.gpu is None or not args.proposals:p.error('online/capture requires explicit --gpu and --proposals')
        online(args)


if __name__=='__main__':main()
