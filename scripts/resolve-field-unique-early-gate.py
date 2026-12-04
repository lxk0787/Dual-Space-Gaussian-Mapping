#!/usr/bin/env python3
"""Avoid GPU idle time only when remaining dev scores cannot affect selection.

All pending negative controls still run. No thresholds, predictions or plan are
changed. Online/replay parity remains mandatory before any transfer.
"""
import argparse
import os
from pathlib import Path
import signal
import time
import numpy as np
from gmmapro.evaluation.field_suite import DEV, VARIANTS, ROOT, read, states, output, primary, check_sources
from gmmapro.evaluation.field_early_selection import unique_partial_candidate
from gmmapro.outdoor.field_replay import atomic_json, digest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--controller-pid',type=int,required=True);a=p.parse_args();a.root=a.root.resolve()
    check_sources(a.root);tasks=states(a.root)
    if tasks['select']['status']!='pending':raise ValueError('selection already started/resolved')
    base={scene:primary(output(a.root,'score-B18-'+scene)) for scene in DEV}
    candidates={};proof=[]
    for variant in VARIANTS:
        candidates[variant]={}
        for scene in DEV:
            key='score-'+variant+'-'+scene
            if tasks[key]['status']=='complete':
                directory=output(a.root,key);manifest=read(directory/'evaluation/manifest.json')
                for name in ('aggregate','ap'):
                    if digest(manifest[name]['path'])!=manifest[name]['sha256']:raise ValueError('mutated gate metrics')
                candidates[variant][scene]=primary(directory)
                proof.append(dict(task=key,manifest_sha256=digest(directory/'evaluation/manifest.json')))
    chosen=unique_partial_candidate(base,candidates)
    if chosen is None:raise ValueError('not provably unique; continue normal full development gate')
    for scene in DEV:
        if tasks['score-B18-'+scene]['status']!='complete':raise ValueError('incomplete reference')
    argv=(Path('/proc')/str(a.controller_pid)/'cmdline').read_bytes().decode().strip('\0').split('\0')
    if (len(argv)<5 or Path(argv[1]).name!='resume-field-resource-scheduler.py'
        or argv[2:4]!=['--root',str(a.root)]):raise ValueError('not the expected controller')
    # Only pause our controller, never a mapping/scoring process or group.
    os.kill(a.controller_pid,signal.SIGSTOP)
    try:
        current=states(a.root)
        if current['select']['status']!='pending':raise ValueError('selection changed; refuse overwrite')
        if all(current[k]['status']=='complete' for k in current['select']['needs']):
            raise ValueError('all scores ready; use normal selector instead')
        stage,strength=VARIANTS[chosen]
        timings=[r['update_s'] for scene in DEV for r in read(output(a.root,'replay-'+chosen+'-'+scene)/'frame_timing.json')]
        sizes=[(output(a.root,'replay-'+chosen+'-'+scene)/'field_map/field_query.npz').stat().st_size for scene in DEV]
        selection=dict(variant=chosen,stage=stage,diffusion_lambda=strength,accepted=True,
            worst_normalized_coprimary_delta=min((candidates[chosen][s][m]-base[s][m])/.03
                for s in DEV for m in ('semantic_miou','ap50')),query_bytes=sum(sizes),p95_s=float(np.percentile(timings,95)),
            scores=candidates[chosen],status='frozen',configuration_sha256=digest(ROOT/'configs/benchmark/outdoor_field_v1.json'),
            limitation='unique noninferior development candidate, not an accuracy improvement or realtime claim',
            selection_proof='all other candidates already fail at least one complete development scene; no tie/ranking uncertainty')
        destination=a.root/'attempts/select/early-unique-v1';destination.mkdir(parents=True,exist_ok=False)
        atomic_json(destination/'selection.json',selection)
        atomic_json(destination/'development_gate.json',dict(base=base,partial_scores=candidates,proof=proof,
            remaining_scores_still_required=True,source=str(Path(__file__).resolve()),source_sha256=digest(__file__)))
        task=current['select'];task.update(status='complete',output=str(destination),finished=time.time(),
            early_unique_proof=True,scientific_settings_changed=False)
        atomic_json(a.root/'tasks/select.json',task)
        atomic_json(a.root/'early_unique_gate_receipt.json',dict(controller_pid=a.controller_pid,controller_argv=argv,
            chosen=chosen,proof=str(destination/'development_gate.json'),plan_sha256=digest(a.root/'plan.json'),
            source_lock_sha256=digest(a.root/'source_lock.json'),pending_controls_preserved=True,
            full_online_replay_gate_preserved=True,time=time.time()))
        print(chosen)
    finally:os.kill(a.controller_pid,signal.SIGCONT)


if __name__=='__main__':main()
