#!/usr/bin/env python3
"""Auditable, resumable real-capture stage entry point. No robot control."""
import argparse
from pathlib import Path
from gmmapro.real_capture.io import audit, export


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['audit','export','quality','rectification-candidate','pose','rtabmap','recover-prefix','localize','fragment-graph','structural-up','profiles','repose-profiles','proposals','outdoor-map','motion-audit'],required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--processed',type=Path)
    parser.add_argument('--last-time-s',type=float)
    parser.add_argument('--first-time-s',type=float,default=0.)
    parser.add_argument('--wide-search',action='store_true')
    parser.add_argument('--depth-icp',action='store_true')
    parser.add_argument('--recorded-poses',action='store_true')
    parser.add_argument('--pose-dynamic-only',action='store_true')
    parser.add_argument('--restart-after',type=int,default=0)
    parser.add_argument('--seed-database',type=Path)
    parser.add_argument('--allow-missing-start',action='store_true',help='Do not invent frame zero; publish first verified frame and explicit offset')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--contamination',action='store_true')
    parser.add_argument('--dynamic-checkpoint',type=Path,default=Path('/checkpoints/real_capture/yolo11n-seg.pt'))
    parser.add_argument('--trajectory',type=Path)
    parser.add_argument('--profiles',type=Path)
    parser.add_argument('--proposals',type=Path)
    parser.add_argument('--gpu',type=int)
    parser.add_argument('--reference-processed',type=Path)
    parser.add_argument('--reference-trajectory',type=Path)
    parser.add_argument('--localization-dir',type=Path)
    parser.add_argument('--native-optimizer',type=Path,default=Path('/runs/go2w_full_pipeline_20261106/tools/go2w_graph_optimize-v1'))
    parser.add_argument('--native-run',type=Path)
    args=parser.parse_args()
    if args.stage=='repose-profiles':
        from gmmapro.real_capture.mapping import repose_profiles
        result=repose_profiles(args.profiles,args.trajectory,args.output)
    elif args.stage=='structural-up':
        from gmmapro.real_capture.structural_up import refine
        result=refine(args.processed,args.trajectory,args.native_run,args.output,args.native_optimizer)
    elif args.stage=='fragment-graph':
        from gmmapro.real_capture.fragment_graph import assemble
        result=assemble(args.processed,args.trajectory,args.localization_dir,args.output,args.native_optimizer)
    elif args.stage=='motion-audit':
        from gmmapro.real_capture.motion import audit as motion_audit
        result=motion_audit(args.profiles,args.output)
    elif args.stage=='localize':
        from gmmapro.real_capture.relocalization import localize
        result=localize(args.processed,args.reference_processed,args.reference_trajectory,args.output)
    elif args.stage=='recover-prefix':
        from gmmapro.real_capture.rtabmap import recover_prefix
        result=recover_prefix(args.processed,args.trajectory,args.output,allow_missing_start=args.allow_missing_start)
    elif args.stage=='rectification-candidate':
        from gmmapro.real_capture.rectification import build
        result=build(args.processed,args.output)
    elif args.stage=='rtabmap':
        from gmmapro.real_capture.rtabmap import run
        result=run(args.processed,args.output,last_time_s=args.last_time_s,first_time_s=args.first_time_s,
                   limit=args.limit,wide_search=args.wide_search,depth_icp=args.depth_icp,recorded_poses=args.recorded_poses,
                   pose_dynamic_only=args.pose_dynamic_only,restart_after=args.restart_after,seed_database=args.seed_database)
    elif args.stage=='profiles':
        from gmmapro.real_capture.mapping import prepare_domain_inputs
        result=prepare_domain_inputs(args.processed,args.trajectory,args.output)
    elif args.stage=='proposals':
        from gmmapro.real_capture.mapping import proposals
        result=proposals(args.profiles,args.output)
    elif args.stage=='outdoor-map':
        from gmmapro.real_capture.mapping import outdoor_mapping
        if args.gpu is None:parser.error('Explicit physical GPU required')
        result=outdoor_mapping(args.profiles,args.proposals,args.output,args.gpu)
    elif args.stage=='quality':
        from gmmapro.real_capture.quality import prepare_quality
        result=prepare_quality(args.processed,args.dynamic_checkpoint,contamination=args.contamination,
                               last_time_s=args.last_time_s,limit=args.limit)
    elif args.stage=='pose':
        from gmmapro.real_capture.odometry import reconstruct
        result=reconstruct(args.processed,args.output,last_time_s=args.last_time_s,limit=args.limit)
    else:result=audit(args.source,args.output) if args.stage=='audit' else export(args.source,args.output)
    if args.stage=='audit' and not result['valid']:raise SystemExit(2)


if __name__=='__main__':main()
