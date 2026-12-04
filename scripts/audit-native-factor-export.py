#!/usr/bin/env python3
"""Distinguish export rounding from actual failed LLT on saved map load."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import gmmap_cpp
from gmmapro.navigation.native_geometry import load_geometry_map

p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--out',type=Path,required=True)
a=p.parse_args();record=json.loads((Path('/runs/native-field-navigation-20261014-v3')/a.scene/'complete.json').read_text())['assets']['sources'][0]
native=load_geometry_map(record['path'],native_module=gmmap_cpp);counts={};examples=[]
for occupied in (False,True):
    rows=native.query_components(np.full(3,-1e6,np.float32),np.full(3,1e6,np.float32),occupied)
    data=dict(total=len(rows),failed_native_factor=0,rounded_non_spd=0,recoverable_export_rounding=0)
    for r in rows:
        eig=np.linalg.eigvalsh(np.asarray(r['covariance'],float));valid=r['covariance_factor_valid']
        data['failed_native_factor']+=int(not valid);data['rounded_non_spd']+=int(eig[0]<=0)
        data['recoverable_export_rounding']+=int(valid and eig[0]<=0)
        if not valid and len(examples)<20:examples.append(dict(id=int(r['component_id']),occupied=occupied,eigenvalues=eig.tolist()))
    counts['occupied' if occupied else 'free']=data
a.out.parent.mkdir(parents=True,exist_ok=True)
result=dict(scene=a.scene,map=record,binding=gmmap_cpp.__file__,binding_sha256=hashlib.sha256(Path(gmmap_cpp.__file__).read_bytes()).hexdigest(),counts=counts,failed_examples=examples)
a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(counts),flush=True)
