#!/usr/bin/env python3
"""Publish only validated query-reuse receipts and a reproducible timing plot."""
import argparse
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from gmmapro.outdoor.field_replay import atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    paths = {'benchmark': args.runs/'benchmark-audit/benchmark.json',
             'validation': args.runs/'parity-audit/validation.json',
             'replay': args.runs/'causal-replay/replay.json'}
    receipts = {key: json.loads(path.read_text()) for key,path in paths.items()}
    for key, receipt in receipts.items():
        if receipt['status'] != 'complete' or receipt['failures']:
            raise ValueError('incomplete validation: '+key)
        for name, sha in receipt.get('sources', {}).items():
            if digest(ROOT/name) != sha:
                raise ValueError('validated source changed: '+name)
    args.output.mkdir(parents=True, exist_ok=False)
    for key, receipt in receipts.items():
        atomic_json(args.output/(key+'.json'), receipt)
    logs = ('pytest-final.log','ctest-cpu.log','ctest-cuda-build.log','pytest-cuda-binding.log')
    for log in logs:
        shutil.copyfile(args.runs/log, args.output/log)
    cases = receipts['benchmark']['cases']
    names = list(cases)
    fig, axes = plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    x = np.arange(len(names)); width = .34
    for j,(key,label,color) in enumerate((('old','Reference','#999999'),('optimized','Support reuse','#287c9c'))):
        values = [cases[n][key]['mean_s'] for n in names]
        pos = x+(j-.5)*width
        axes[0].bar(pos,values,width,label=label,color=color)
        axes[0].scatter(pos,[cases[n][key]['p95_s'] for n in names],color='black',s=14,zorder=3)
        for a,b in zip(pos,values): axes[0].text(a,b-.16,f'{b:.2f}',ha='center',fontsize=9,color='white')
    axes[0].set(ylabel='Seconds / 300k query points',title='CPU readout mean; black dot = P95')
    for j,(key,label,color) in enumerate((('full_support_array_bytes','With gradients','#999999'),
                                          ('values_support_array_bytes','Values only','#287c9c'))):
        vals=[cases[n][key]/1e6 for n in names]
        axes[1].bar(x+(j-.5)*width,vals,width,label=label,color=color)
        for a,b in zip(x+(j-.5)*width,vals): axes[1].text(a,b+1,f'{b:.1f}',ha='center',fontsize=9)
    axes[1].set(ylabel='MB (decimal)',title='Returned support arrays; not map size')
    for ax in axes:
        ax.set_xticks(x);ax.set_xticklabels(['KITTI-360 0000','SemanticKITTI 08'])
        ax.legend(frameon=False);ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
    fig.savefig(args.output/'query_performance.png',dpi=170);plt.close(fig)
    atomic_json(args.output/'manifest.json',dict(schema='query_reuse_report_v1',status='complete',
        sources={str(path):digest(path) for path in paths.values()},
        plot_scope='paired CPU microbenchmark; unchanged frozen outputs; not online FPS',
        files={path.name:digest(path) for path in sorted(args.output.iterdir()) if path.is_file()}))


if __name__ == '__main__':
    main()
