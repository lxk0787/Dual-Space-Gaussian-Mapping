#!/usr/bin/env python3
"""OVI official mesh scorer for a semantic-only map + declared CC26 adapter.

Connected components are built on the predicted 5cm map BEFORE accessing GT.
No GT-derived connectivity, ground-truth geometry completion, or tuning.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from plyfile import PlyData,PlyElement
from scipy.spatial import cKDTree
from gmmapro.evaluation.outdoor_full import cc26,write_json
from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]


def project(xyz, labels, ids, targets, radius=.05):
    """Exact OVI 1NN strict-distance projection; ties fixed by input order."""
    if len(xyz)==0:return np.zeros(len(targets),np.uint16),np.zeros(len(targets),np.uint32)
    distance,index=cKDTree(xyz).query(targets,k=1)
    valid=distance<radius
    semantic=np.zeros(len(targets),np.uint16);instance=np.zeros(len(targets),np.uint32)
    semantic[valid]=labels[index[valid]];instance[valid]=ids[index[valid]]
    return semantic,instance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',required=True,type=Path);parser.add_argument('--mapping',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();job=json.loads(args.job.read_text());args.output.mkdir(parents=True,exist_ok=False)
    source=args.mapping/'surface_all.npz'
    with np.load(source) as z:xyz=z['xyz'];labels=z['labels']
    ids=cc26(xyz,labels,sorted(int(x) for x in np.unique(labels) if x),grid=.05)
    np.savez_compressed(args.output/'predicted_cc26.npz',xyz=xyz,labels=labels,instance_ids=ids)
    gt=Path(job['gt_semantic']);vertex=PlyData.read(gt)['vertex'].data
    targets=np.column_stack([vertex[k] for k in ('x','y','z')])
    sem,inst=project(xyz,labels,ids,targets)
    paths={}
    for name,values in [('semantic',sem),('instance',inst)]:
        out=np.empty(len(vertex),dtype=[('x','f4'),('y','f4'),('z','f4'),('label','u4')])
        for k in ('x','y','z'):out[k]=vertex[k]
        out['label']=values
        path=args.output/(name+'_map_gt.ply');PlyData([PlyElement.describe(out,'vertex')]).write(path);paths[name]=path
    cmd=[sys.executable,str(ROOT/'scripts/evaluate-ovi-scene.py'),'--scene',job['scene'],'--seed',str(job['seed']),
         '--task',job['task'],'--gt-instance',job['gt_instance'],'--gt-semantic',job['gt_semantic'],
         '--pred-instance',str(paths['instance']),'--pred-semantic',str(paths['semantic']),
         '--work-dir',str(args.output/'official'),'--output',str(args.output/'scene_metrics.json')]
    subprocess.run(cmd,cwd=ROOT,check=True)
    metrics=json.loads((args.output/'scene_metrics.json').read_text())
    metrics.update(method=job['method']+' +CC26',protocol=job['protocol'],instance_identity='GT-free semantic-map 5cm CC26; not native instances')
    write_json(args.output/'scene_metrics.json',metrics)
    write_json(args.output/'manifest.json',dict(status='complete',job=record(args.job),source=record(source),evaluation_code=record(ROOT/'scripts/evaluate-ovi-scene.py'),projection='1-NN strict <0.05m',instance_adapter='same-semantic CC26 on raw predicted grid; all nonzero OVI protocol classes',metrics=record(args.output/'scene_metrics.json')))


if __name__=='__main__':main()
