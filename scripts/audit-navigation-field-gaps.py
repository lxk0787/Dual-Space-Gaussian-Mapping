#!/usr/bin/env python3
"""Frozen field witnesses along observed trajectory, not global no-path proof."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from gmmapro.navigation.native_geometry import load_geometry_map
from gmmapro.navigation.native_evidence import NativeEvidenceField


def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();old=Path('/runs/native-field-navigation-20261014-v3')/a.scene
    source=json.loads((old/'complete.json').read_text());record=source['assets']['sources'][0]
    field=NativeEvidenceField.from_native(load_geometry_map(record['path']),revision=record['sha256'])
    geo=np.load(source['assets']['geometry']['path']);trajectory=geo['trajectory']+geo['origin']
    points=[];indices=[]
    for i,(start,end) in enumerate(zip(trajectory[:-1],trajectory[1:])):
        n=max(1,int(np.ceil(np.linalg.norm(end-start))))
        points.extend(np.linspace(start,end,n+1)[:-1]);indices.extend([i]*n)
    counts=Counter();witnesses=[];means=[]
    for p,i in zip(points,indices):
        ids=field.candidates(p,0.)
        if np.any(~field.valid[ids]):status='invalid_native';mu=None;evidence=None
        else:
            delta=p-field.means[ids]
            weights=field.scale[ids]*np.exp(-.5*np.einsum('ni,nij,nj->n',delta,field.inverse[ids],delta))
            evidence=float(weights.sum());occupied=float(weights[~field.free[ids]].sum())
            mu=(.5*field.prior+occupied)/(field.prior+evidence)
            status=('empty_unknown' if not len(ids) else 'weak_evidence' if evidence<1 else
                    'posterior_above_threshold' if mu>=.2 else 'center_passes')
        counts[status]+=1;means.append(np.nan if mu is None else mu)
        if status!='center_passes' and len(witnesses)<1000:
            witnesses.append(dict(xyz=np.asarray(p).tolist(),trajectory_segment=int(i),status=status,mean=mu,evidence=evidence))
    a.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.out/(a.scene+'.npz'),points=points,mean=means,trajectory=trajectory,origin=geo['origin'])
    result=dict(scene=a.scene,source=record,samples=len(points),counts=dict(counts),witnesses=witnesses,
        scope='point readout along selected-pose interpolation, <=1m spacing; not whole robot or proof that every possible route is disconnected')
    (a.out/(a.scene+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(a.scene,dict(counts),flush=True)


if __name__=='__main__':main()
