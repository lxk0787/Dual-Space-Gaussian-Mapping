#!/usr/bin/env python3
"""Verify every optimized causal geometry snapshot against its frozen SHA256."""
import argparse
import json
from pathlib import Path
import time
from gmmapro.outdoor.field_replay import ReplayReader,atomic_json,digest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();result=dict(schema='snapshot_delta_full_validation_v1',scenes={},status='running')
    root=Path('/runs/outdoor-field-v1-full-20260929')
    for scene in ('kitti360-0000','semantickitti-0008'):
        source=Path(json.loads((root/'tasks'/f'capture-{scene}.json').read_text())['output'])/'replay'
        reader=ReplayReader(source,snapshot_engine='arrays');started=time.perf_counter();count=0
        # Reader validates every file, revision, observation order, and complete
        # snapshot digest. No final map substitution or skipped hash checks.
        for obs,snapshot,lineage in reader:
            count+=1
            if count%250==0:print(scene,count,flush=True)
        if count!=len(reader.manifest['records']):raise ValueError('incomplete replay')
        result['scenes'][scene]=dict(frames=count,wall_s=time.perf_counter()-started,
            final_occupied=len(snapshot.ids),final_geometry_sha256=snapshot.digest(),
            source_sha256=digest(source/'manifest.json'),all_snapshot_hashes_equal=True)
        atomic_json(args.output,result)
    result['status']='complete';atomic_json(args.output,result)


if __name__=='__main__':main()
