#!/usr/bin/env python3
"""Frozen U1 transfer: identical mapping implementation on three sensor adapters.

No per-scene algorithm/threshold flags. Two-frame runs are engineering checks,
never evidence for selecting a candidate or replacing a full trajectory.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]


def main():
    from gmmapro.outdoor.unified_candidate import UnifiedCandidateAdapter, BASES
    from gmmapro.outdoor.findanything_gt_input import record
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=('kitti360','semantickitti','tartanground'),required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--proposals',type=Path,required=True)
    p.add_argument('--candidate',choices=tuple(BASES),default='U1')
    p.add_argument('--smoke-frames',type=int,choices=(0,2),default=0)
    p.add_argument('--proposal-frontend-config',type=Path,
                   help='Explicit frozen SAM3 frontend ablation; default remains original FastSAM contract')
    a = p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    adapter = UnifiedCandidateAdapter(a.dataset,a.candidate,a.output,a.gpu,a.smoke_frames)
    spec = importlib.util.spec_from_file_location('unified_mapping_runner',ROOT/'scripts/run-semantickitti-outdoor-benchmark.py')
    runner = importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    args = runner.arguments([
        '--config',str(ROOT/'configs/benchmark'/BASES[a.candidate]),
        '--runs-root',str(a.output),'--gpu',str(a.gpu),'--methods','gmmap',
        '--instance-proposal-cache',str(a.proposals),
        '--gmmap-cuda','--gmmap-native-build-dir','/runs/gmmap-build-covariance-audit-cuda',
        '--num-threads','4','--sequence','0' if a.dataset=='kitti360' else '8',
    ])
    proposal_manifest = json.loads((a.proposals/'manifest.json').read_text())
    from gmmapro.outdoor import load_extended_benchmark_json, organized_lidar_config_from_mapping
    resolved = adapter.resolve(load_extended_benchmark_json(args.config))
    organized = organized_lidar_config_from_mapping(resolved['gmmap'],default_max_range_m=adapter.scope['max_depth_m'])
    data = adapter.make_dataset(organized)
    from gmmapro.outdoor.unified_candidate import validate_proposals
    frontend_config = None
    if a.proposal_frontend_config:
        if a.candidate != 'U7': raise ValueError('SAM3 ablation is registered only for unchanged U7')
        from gmmapro.outdoor.sam3_frontend import validate_sam3_proposals
        frontend_config=json.loads(a.proposal_frontend_config.read_text())
        validate_sam3_proposals(proposal_manifest,frontend_config,adapter.scope,data,a.proposals,a.dataset,
                               smoke=bool(a.smoke_frames))
    else:
        validate_proposals(proposal_manifest,adapter.scope,data,a.proposals,a.dataset)
    a.output.mkdir(parents=True)
    status = dict(status='running',candidate=a.candidate,dataset=a.dataset,argv=sys.argv,
        contract=adapter.contract,source_files=[record(__file__),record(ROOT/'src/gmmapro/outdoor/unified_candidate.py'),
        record(ROOT/'scripts/run-semantickitti-outdoor-benchmark.py')],
        proposal_manifest=record(a.proposals/'manifest.json'),failures=[])
    if frontend_config:
        status['frontend_ablation']=dict(config=record(a.proposal_frontend_config),resolved=frontend_config,
            mapping_candidate='U7',display_name=frontend_config['candidate'],
            unchanged='All U7 mapping/semantic/association/evaluation config values; proposal masks only replaced')
    path=a.output/'unified_status.json'
    def publish():path.write_text(json.dumps(status,indent=2,allow_nan=False)+'\n')
    (a.output/'startup_resolved_config.json').write_text(json.dumps(resolved,indent=2,allow_nan=False)+'\n')
    publish()
    try:
        runner.main(args,adapter)
        status['status']='smoke_complete' if a.smoke_frames else 'complete'
    except BaseException as e:
        status.update(status='failed',failures=[dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc())])
        raise
    finally:publish()


if __name__=='__main__':main()
