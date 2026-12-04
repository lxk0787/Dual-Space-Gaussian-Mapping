#!/usr/bin/env python3
"""Two registered extra sensor adapters; inherit frozen U1 algorithm unchanged."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import traceback

from gmmapro.outdoor.unified_candidate import (
    UnifiedCandidateAdapter, ROOT, BASES, validate_proposals,
)
from gmmapro.outdoor.tartanground import TartanGroundDataset,TartanGroundDatasetConfig
from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor import load_extended_benchmark_json, organized_lidar_config_from_mapping

CONFIG=ROOT/'configs/benchmark/tartanground_unified_u1_three_v1.json'
RUNS=Path('/runs/outdoor-unified-20260915')


class ExtraTartanAdapter(UnifiedCandidateAdapter):
    """Reuse resolve/make_dataset/evaluate methods verbatim, not new mapping."""
    def __init__(self,scene,output,gpu,smoke_frames,candidate='U1',config_path=CONFIG):
        self.suite_path=Path(config_path)
        cfg=json.loads(self.suite_path.read_text());entry=cfg['scenes'][scene]
        if scene=='Downtown':raise ValueError('reuse existing complete Downtown U1')
        self.dataset_name='tartanground';self.candidate=candidate;self.output=output
        self.gpu=gpu;self.smoke_frames=smoke_frames;self.contract={}
        self.tartan=TartanGroundDataset(TartanGroundDatasetConfig(Path(cfg.get('prepared_root','/data/datasets/tartanground')),
            scene=scene,start=cfg['start'],end=entry['end'],step=cfg['step'],max_depth_m=cfg['max_depth_m']))
        self.class_names=tuple(self.tartan.class_names[1:]);self.label_ids=tuple(range(1,len(self.class_names)+1))
        gt=Path(cfg.get('runs_root',str(RUNS)))/f'rayfronts-{scene}'/'TartanAirDataset'/scene/'semseg_gt.pt'
        self.scope=dict(dataset='TartanGround',scene=scene,sequence='Data_omni/P0000',
            start=cfg['start'],end=entry['end'],step=cfg['step'],max_depth_m=cfg['max_depth_m'],
            expected_frames=entry['expected_frames'],ground_truth=str(gt),ground_truth_sha256=record(gt)['sha256'],
            persistent_instance_gt=False,evaluation='RayFronts exact 1m round-grid, k5, full registered step11 trajectory')
        self.scope['suite']=record(self.suite_path)
        self.scope['split']=('heldout transfer' if candidate==cfg.get('candidate','U1') else 'repeated transfer after initial scene inspection') if scene in cfg.get('new_heldout',[]) else 'registered validation'
        self.scope['report_scope']=self.scope['split']+'; full scene, seed0, no scene-specific tuning'
        self.scope['label_mapping']={k:record(v) for k,v in self.tartan.label_mapping_paths.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',required=True)
    p.add_argument('--suite',type=Path,default=CONFIG)
    p.add_argument('--candidate',choices=tuple(BASES),default='U1')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--proposals',type=Path,required=True);p.add_argument('--smoke-frames',type=int,choices=(0,2),default=0)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    adapter=ExtraTartanAdapter(a.scene,a.output,a.gpu,a.smoke_frames,a.candidate,a.suite)
    spec=importlib.util.spec_from_file_location('mapping_runner',ROOT/'scripts/run-semantickitti-outdoor-benchmark.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    args=runner.arguments(['--config',str(ROOT/'configs/benchmark'/BASES[a.candidate]),
        '--runs-root',str(a.output),'--gpu',str(a.gpu),'--methods','gmmap',
        '--instance-proposal-cache',str(a.proposals),'--gmmap-cuda',
        '--gmmap-native-build-dir','/runs/gmmap-build-covariance-audit-cuda','--num-threads','4'])
    resolved=adapter.resolve(load_extended_benchmark_json(args.config))
    organized=organized_lidar_config_from_mapping(resolved['gmmap'],default_max_range_m=100.)
    data=adapter.make_dataset(organized)
    validate_proposals(json.loads((a.proposals/'manifest.json').read_text()),adapter.scope,data,a.proposals,'tartanground')
    a.output.mkdir(parents=True)
    status=dict(status='running',candidate=a.candidate,scene=a.scene,argv=sys.argv,contract=adapter.contract,
        adapter_source=record(__file__),proposal_manifest=record(a.proposals/'manifest.json'),failures=[])
    path=a.output/'unified_status.json'
    def save():path.write_text(json.dumps(status,indent=2)+'\n')
    (a.output/'startup_resolved_config.json').write_text(json.dumps(resolved,indent=2)+'\n');save()
    try:
        runner.main(args,adapter);status['status']='smoke_complete' if a.smoke_frames else 'complete'
    except BaseException as e:
        status.update(status='failed',failures=[dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc())]);raise
    finally:save()


if __name__=='__main__':main()
