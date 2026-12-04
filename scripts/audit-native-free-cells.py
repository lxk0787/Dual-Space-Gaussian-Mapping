#!/usr/bin/env python3
"""Native anisotropic free-cell proof + matched candidate-edge microbenchmark."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from gmmapro.navigation.native_geometry import load_geometry_map
from gmmapro.navigation.native_evidence import NativeEvidenceField
from gmmapro.navigation.native_roadmap import native_verified_cells,certify_field_segment


def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True);args=p.parse_args()
    source=Path('/runs/native-field-navigation-20261014-v2')/args.scene
    out=Path('/runs/native-free-cells-20261014');out.mkdir(exist_ok=True)
    marker=out/(args.scene+'.json')
    if marker.exists():raise ValueError('refuse overwrite existing cell audit')
    assets_root=Path('/runs/global-ellipsoid-navigation-20261013' if '-' in args.scene else '/runs/navigation-v3-20261010')/args.scene
    assets=json.loads((assets_root/'assets.json').read_text())
    native=load_geometry_map(assets['sources'][0]['path'])
    field=NativeEvidenceField.from_native(native,revision=assets['sources'][0]['sha256'])
    nodes=np.load(source/'nodes.npz')['nodes'];tick=time.perf_counter()
    cells,records=native_verified_cells(field,nodes,cap=32)
    build_s=time.perf_counter()-tick
    raw=json.loads((source/'native_field_direct.json').read_text())['stats']['edge_rows']
    rng=np.random.RandomState(20261014);chosen=sorted(rng.choice(len(raw),min(64,len(raw)),replace=False))
    rows=[]
    for index in chosen:
        edge=raw[index];a,b=nodes[edge['i']],nodes[edge['j']]
        tick=time.perf_counter();direct=certify_field_segment(field,a,b,.1);direct_s=time.perf_counter()-tick
        tick=time.perf_counter();accelerated=certify_field_segment(field,a,b,.1,cells=cells);cached_s=time.perf_counter()-tick
        rows.append(dict(i=edge['i'],j=edge['j'],direct=direct,with_native_free_cells=accelerated,
                         direct_s=direct_s,with_native_free_cells_s=cached_s))
    np.savez_compressed(out/(args.scene+'-cells.npz'),means=cells.means,shapes=cells.shapes,component_ids=cells.component_ids)
    files=['src/gmmapro/navigation/native_evidence.py','src/gmmapro/navigation/native_roadmap.py','scripts/audit-native-free-cells.py']
    packet=dict(scene=args.scene,contract='native posterior mean field; NOT physical safety',
        source=str(source),field_revision=field.revision,sources={s:hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in files},
        selected_cells=len(records),verified_cells=len(cells.means),build_s=build_s,cell_records=records,edges=rows)
    marker.write_text(json.dumps(packet,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(scene=args.scene,selected=len(records),verified=len(cells.means),build_s=build_s,
        direct_success=sum(r['direct']['certified'] for r in rows),cell_success=sum(r['with_native_free_cells']['certified'] for r in rows),
        cell_hits=sum(r['with_native_free_cells']['cell_hits'] for r in rows))),flush=True)


if __name__=='__main__':main()
