#!/usr/bin/env python3
"""GT-free OVI native mesh/object export for the frozen full baseline suite."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import pickle
import sys
import numpy as np
from plyfile import PlyData

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',required=True)
    a=p.parse_args();os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID';os.environ['CUDA_VISIBLE_DEVICES']=a.gpu
    sys.path[:0]=[str(ROOT/'src'),str(ROOT/'third_party/OVI-MAP/scripts')]
    import torch
    from utils.text_embedding import TextEmbedder
    from gmmapro.outdoor.ovi_adapter import decode_ovi_colors
    from gmmapro.outdoor.findanything_gt_input import record
    from gmmapro.evaluation.outdoor_full import write_json
    job=json.loads(a.job.read_text());a.output.mkdir(parents=True,exist_ok=False)
    adapter=ROOT/'scripts'/('run-kitti360-rayfronts-baseline.py' if job['dataset']=='kitti360' else 'run-semantickitti-rayfronts-baseline.py')
    spec=importlib.util.spec_from_file_location('tax',adapter);tax=importlib.util.module_from_spec(spec);spec.loader.exec_module(tax)
    classes=getattr(tax,'CLASS_NAMES',getattr(tax,'CLASSES',None));raw=getattr(tax,'LABEL_IDS',getattr(tax,'RAW_IDS',None))
    crop=a.run/'cropformer_inst';meshes=list(crop.glob('instance_mesh_*.ply'));tables=list(crop.glob('inst_sem_siglip-l-16-384_*_incre_combine.pkl'))
    if len(meshes)!=1 or len(tables)!=1:raise ValueError('one final OVI mesh and object table required')
    if int(meshes[0].stem.split('_')[-1])!=len(job['selected_frames']):raise ValueError('incomplete mesh')
    with tables[0].open('rb') as f:objects=pickle.load(f)
    model=TextEmbedder('siglip-l-16-384',device=torch.device('cuda'))
    text=torch.nn.functional.normalize(model.get_text_embed(classes),dim=-1)
    canonical=torch.nn.functional.normalize(model.get_canonical_text_embed(),dim=-1)
    palette={};scores={};native={}
    for iid,row in sorted(objects.items()):
        color=tuple(int(v) for v in row['color']);native[color]=(int(iid),0)
        if len(row.get('frame_id',[]))<2:continue
        feats=torch.as_tensor(row['feat'],device='cuda',dtype=torch.float32)[-8:]
        vis=torch.as_tensor(row['vis_area'],device='cuda',dtype=torch.float32)[-8:]
        if not len(feats) or not torch.isfinite(feats).all() or vis.sum()<=0:continue
        feature=torch.nn.functional.normalize((feats*(vis/vis.sum())[:,None]).sum(0),dim=0)
        # Algebraically identical to OVI adapter's exp ratio / worst canonical.
        relative=torch.sigmoid((text@feature)[None,:]-(canonical@feature)[:,None]).min(0).values
        ci=int(relative.argmax());palette[color]=(int(iid),int(raw[ci]));scores[int(iid)]=float(relative[ci])
    vertices=PlyData.read(meshes[0])['vertex'].data
    xyz=np.column_stack([vertices[n] for n in ['x','y','z']]).astype(np.float32)
    colors=np.column_stack([vertices[n] for n in ['red','green','blue']]).astype(np.uint8)
    labels,_=decode_ovi_colors(colors,palette);_,ids=decode_ovi_colors(colors,native)
    unique,inverse=np.unique(ids,return_inverse=True)
    confidence=np.array([scores.get(int(i),0.) for i in unique],np.float32)[inverse]
    np.savez_compressed(a.output/'surface.npz',xyz=xyz,labels=labels,instance_ids=ids,confidence=confidence)
    write_json(a.output/'manifest.json',dict(status='complete',job=record(a.job),source_mesh=record(meshes[0]),source_objects=record(tables[0]),
        selected_frames=job['selected_frames'],seed=job['seed'],objects=len(objects),classified_objects=len(scores),
        surface=record(a.output/'surface.npz'),confidence='OVI canonical-relative semantic score; not a calibrated detection probability',
        minimum_views=2,maximum_feature_views=8,native_identity_retained_without_semantic=True))

if __name__=='__main__':main()
