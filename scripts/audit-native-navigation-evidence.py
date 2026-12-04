#!/usr/bin/env python3
"""Read-only frozen-map audit. CPU, no mapping/VLM/data reruns."""
import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path
import numpy as np
from gmmapro.navigation.native_geometry import load_geometry_map
from gmmapro.navigation.native_evidence import NativeEvidenceField


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs-root',type=Path,required=True)
    p.add_argument('--scenes',default='office0,room0,kitti360-0000,semantickitti-0008')
    args=p.parse_args();args.runs_root.mkdir(parents=True,exist_ok=True)
    sources=['src/gmmapro/navigation/native_evidence.py','scripts/audit-native-navigation-evidence.py']
    source_hashes={s:hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in sources}
    manifest=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source_hashes=source_hashes,python=platform.python_version(),
        scope='frozen native MODEL readout/bounds, not physical collision validation',
        sample_count=128,radii_m=[0,.05,.1,.2],occupancy_limit=.2,min_evidence=1.)
    for scene in args.scenes.split(','):
        output=args.runs_root/(scene+'.json')
        if output.exists():
            old=json.loads(output.read_text())
            if old['manifest']!=manifest:raise ValueError('immutable audit mismatch; use new runs root')
            print(scene,'cached',flush=True);continue
        root=Path('/runs/global-ellipsoid-navigation-20261013' if '-' in scene else '/runs/navigation-v3-20261010')/scene
        assets=json.loads((root/'assets.json').read_text());geometry=np.load(root/'geometry.npz')
        mapfile=assets['sources'][0]['path'];tick=time.perf_counter()
        native=load_geometry_map(mapfile)
        field=NativeEvidenceField.from_native(native,revision=assets['sources'][0]['sha256'])
        build_s=time.perf_counter()-tick
        trajectory=geometry['trajectory']
        poses=(trajectory[:,:3,3] if trajectory.ndim==3 else trajectory)+geometry['origin']
        points=poses[np.linspace(0,len(poses)-1,manifest['sample_count']).astype(int)]
        points=points.astype(np.float32).astype(float)
        reference=np.asarray(native.query_occupancy_batch(points.astype(np.float32))).T
        if reference.shape!=(len(points),2):raise ValueError('native query schema mismatch')
        rows=[];error=[];accepted={str(r):0 for r in manifest['radii_m']}
        for point,ref in zip(points,reference):
            tick=time.perf_counter();value=field.point(point)
            bounds={str(r):vars(field.bound_ball(point,r,max_occupancy=.2,min_evidence=1.)) for r in manifest['radii_m']}
            if value['valid']:error.append([abs(value['mean']-float(ref[0])),abs(value['variance']-float(ref[1]))])
            for r,out in bounds.items():accepted[r]+=int(out['accepted'])
            rows.append(dict(point=point.tolist(),native=np.asarray(ref).tolist(),adapter=value,bounds=bounds,
                             query_all_radii_s=time.perf_counter()-tick))
        result=dict(manifest=manifest,scene=scene,assets=assets,build_s=build_s,components=len(field.ids),
            invalid_components=int((~field.valid).sum()),valid_point_count=len(error),
            max_absolute_readout_error=np.max(error,axis=0).tolist() if error else None,
            accepted_ball_counts=accepted,rows=rows)
        output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k not in ('rows','assets','manifest')}),flush=True)


if __name__=='__main__':main()
