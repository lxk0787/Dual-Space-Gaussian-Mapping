#!/usr/bin/env python3
"""Path adapter for the exact archived-domain DGMM ablation scripts.

Generate the matched campaign first; this adapter does not generate geometry,
change optimization or verifier behavior, or download archived runs. Only use
trusted locally generated atlas pickle files.
"""
import argparse
import importlib.util
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('solve', 'evaluate', 'report'), required=True)
    parser.add_argument('--root', type=Path, required=True, help='Ablation output root')
    parser.add_argument('--inputs', type=Path, required=True, help='Matched map/task input root')
    parser.add_argument('--archive', type=Path, required=True, help='Completed matched campaign root')
    parser.add_argument('--atlas', type=Path, required=True, help='Conic atlas root containing scene subdirectories')
    parser.add_argument('--assets', type=Path, help='Procedural scene input root (report stage)')
    parser.add_argument('--output', type=Path, help='Report output directory (report stage)')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--scenes', default='all')
    args = parser.parse_args()
    if args.stage == 'report' and (args.assets is None or args.output is None):
        parser.error('report requires --assets and --output')
    repo = Path(__file__).resolve().parents[1]
    filename = ('report-dgmm-free-socp-ablation.py' if args.stage == 'report'
                else 'run-dgmm-free-socp-ablation.py')
    spec = importlib.util.spec_from_file_location('dgmm_archived_ablation', repo / 'scripts' / filename)
    module = importlib.util.module_from_spec(spec)
    # Linux worker processes inherit this import for ProcessPoolExecutor.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.INPUTS = args.inputs.resolve()
    module.ARCHIVE = args.archive.resolve()
    module.ATLAS = args.atlas.resolve()
    if args.stage == 'report':
        module.ASSETS = args.assets.resolve()
        forwarded = ['--root', str(args.root), '--output', str(args.output)]
    else:
        forwarded = ['--root', str(args.root), '--stage', args.stage,
                     '--workers', str(args.workers), '--scenes', args.scenes]
    sys.argv = [str(repo / 'scripts' / filename), *forwarded]
    module.main()


if __name__ == '__main__':
    main()
