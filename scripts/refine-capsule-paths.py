#!/usr/bin/env python3
"""Reuse fixed verified paths; contract corridor width, never robot/threshold.

Write separate immutable artifacts, do not overwrite any preceding experiment.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from gmmapro.navigation.native_geometry import load_geometry_map
from gmmapro.navigation.native_evidence import NativeEvidenceField
from gmmapro.navigation.official_corridor import OfficialBezierRefiner


def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    packet=json.loads(a.source.read_text())
    if not packet.get('complete'):raise ValueError('source must be complete')
    source_hash=hashlib.sha256(a.source.read_bytes()).hexdigest()
    if (a.out/'complete.json').exists():
        if json.loads((a.out/'complete.json').read_text())['source_sha256']!=source_hash:raise ValueError('source mismatch')
        return
    prior=json.loads((Path('/runs/native-field-navigation-20261014-v3')/a.scene/'complete.json').read_text())
    native=load_geometry_map(prior['assets']['sources'][0]['path'])
    field=NativeEvidenceField.from_native(native,revision=prior['assets']['sources'][0]['sha256'],tight_bounds=True);del native
    refiner=OfficialBezierRefiner(field,upstream='/data/external/navigation_references/splatnav',adaptive_widths=(.01,.003))
    rows=[]
    for i,task in enumerate(packet['tasks']):
        result=dict(success=False,status='source_path_failed',seconds=0.)
        if task['success']:
            tick=time.perf_counter()
            try:result=refiner.refine(task['path'])
            except Exception as e:result=dict(success=False,status='exception',exception_type=type(e).__name__,error=str(e),seconds=time.perf_counter()-tick)
        rows.append(dict(index=i,refinement=result))
        out=dict(source=str(a.source),source_sha256=source_hash,scene=a.scene,widths=[.03,.01,.003],body_radius=.1,
            source_hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in
                [Path(__file__),Path('src/gmmapro/navigation/official_corridor.py')]},
            rows=rows,complete=len(rows)==len(packet['tasks']))
        (a.out/'progress.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
        print(a.scene,i,result['status'],round(result.get('seconds',0),3),flush=True)
    (a.out/'complete.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
