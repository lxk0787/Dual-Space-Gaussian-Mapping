#!/usr/bin/env python3
"""Export native OVI objects to a SemanticKITTI surface and evaluate it.

Only the container is adapted: OVI's CropFormer association, object IDs,
object-level SigLIP features, view coverage and coloured instance mesh are
unchanged.  No SemanticKITTI label is read until the evaluator subprocess.
"""
from __future__ import annotations

import argparse, hashlib, json, os, pickle, subprocess, sys
from pathlib import Path
import numpy as np
from plyfile import PlyData
import torch

ROOT=Path(__file__).resolve().parents[1]; OVI=ROOT/'third_party/OVI-MAP'
sys.path[:0]=[str(ROOT/'src'),str(OVI/'scripts')]
from gmmapro.evaluation.semantic_kitti import OFFICIAL_CLASS_NAMES, OFFICIAL_LEARNING_INV
from utils.text_embedding import TextEmbedder
from gmmapro.outdoor.ovi_adapter import decode_ovi_colors

RAW_IDS=np.asarray([OFFICIAL_LEARNING_INV[i] for i in range(1,20)],np.uint16)
CLASS_NAMES=tuple(OFFICIAL_CLASS_NAMES[1:])
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def cosine(a,b):
 return (a/torch.clamp(torch.linalg.vector_norm(a),min=1e-12)) @ (b/torch.clamp(torch.linalg.vector_norm(b,dim=-1,keepdim=True),min=1e-12)).T
def classify(feature,classes,canonical):
 scores=cosine(feature,classes); base=cosine(feature,canonical)
 relative=torch.exp(scores[None,:])/(torch.exp(scores[None,:])+torch.exp(base[:,None]))
 return int(torch.argmax(torch.min(relative,dim=0).values))
def main():
 p=argparse.ArgumentParser(); p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',type=int);p.add_argument('--minimum-views',type=int,default=2);p.add_argument('--maximum-feature-views',type=int,default=8)
 p.add_argument('--device', choices=('cuda','cpu'), default='cuda')
 p.add_argument('--source-manifest',type=Path)
 p.add_argument('--end',type=int,choices=(100,4071),default=100)
 p.add_argument('--query-workers',type=int,default=None,help='CPU nearest-neighbour workers; full4071 default8, legacy100 default1')
 a=p.parse_args()
 query_workers=a.query_workers if a.query_workers is not None else (8 if a.end==4071 else 1)
 if query_workers<1: raise ValueError('query-workers must be positive')
 frames=list(range(a.end))
 if a.end==4071:
  if a.source_manifest is None: raise ValueError('full-scene export needs verified source manifest')
  source=json.loads(a.source_manifest.read_text())
  if source['source_frame_ids']!=frames or source['semantic_or_instance_ground_truth_exported']: raise ValueError('full source mismatch')
 if a.minimum_views<1 or a.maximum_feature_views<1: raise ValueError('positive view limits required')
 if a.device=='cuda' and (a.gpu is None or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(a.gpu)): raise RuntimeError('CUDA_VISIBLE_DEVICES must name requested physical GPU')
 c=a.run/'cropformer_inst'; meshes=sorted(c.glob('instance_mesh_*.ply')); tables=sorted(c.glob('inst_sem_siglip-l-16-384_*_incre_combine.pkl'))
 if len(meshes)!=1 or len(tables)!=1: raise FileNotFoundError('expected one native OVI mesh/table')
 with tables[0].open('rb') as f: objects=pickle.load(f)
 if len(meshes)!=1 or int(meshes[0].stem.rsplit('_',1)[1])!=a.end: raise ValueError('final OVI mesh/frame count mismatch')
 device=torch.device(a.device); emb=TextEmbedder('siglip-l-16-384',device=device); classes=emb.get_text_embed(CLASS_NAMES); canonical=emb.get_canonical_text_embed()
 by_color={}; rows=[]
 for iid in sorted(objects):
  row=objects[iid]; views=len(row.get('frame_id',()))
  item={'instance_id':int(iid),'views':views,'color':[int(v) for v in row['color']]}
  if views<a.minimum_views: item['status']='insufficient_views';rows.append(item);continue
  feats=torch.as_tensor(row['feat'],dtype=torch.float32,device=device)[-a.maximum_feature_views:]; vis=torch.as_tensor(row['vis_area'],dtype=torch.float32,device=device)[-a.maximum_feature_views:]
  if len(feats)==0 or not torch.isfinite(feats).all() or float(vis.sum())<=0: item['status']='invalid_feature_or_visibility';rows.append(item);continue
  index=classify((feats*(vis/vis.sum())[:,None]).sum(0),classes,canonical); raw=int(RAW_IDS[index]); item.update(status='classified',class_name=CLASS_NAMES[index],raw_label=raw)
  by_color[tuple(item['color'])]=(int(iid),raw); rows.append(item)
 vertices=PlyData.read(meshes[0])['vertex'].data; xyz=np.column_stack((vertices['x'],vertices['y'],vertices['z'])).astype(np.float32); colors=np.column_stack((vertices['red'],vertices['green'],vertices['blue'])).astype(np.uint8); labels=np.zeros(len(xyz),np.uint16); instances=np.zeros(len(xyz),np.uint32)
 labels,instances=decode_ovi_colors(colors,by_color)
 # Full adapter retains native identity independently of whether SigLIP could
 # classify it. The old 100-frame export stays byte/semantics compatible.
 if a.end==4071:
  identity_palette={tuple(int(v) for v in row['color']):(int(iid),0) for iid,row in objects.items()}
  _,instances=decode_ovi_colors(colors,identity_palette)
 a.output.mkdir(parents=True,exist_ok=True); surface=a.output/'ovi_native_semantickitti_surface.npz';np.savez_compressed(surface,xyz=xyz,labels=labels,instance_ids=instances)
 manifest={'schema_version':1,'condition':'OVI sparse-depth adapted; native OVI instance IDs and object SigLIP features','semantic_ground_truth_used_for_mapping':False,'sequence':8,'frames':list(range(100)),'class_names':list(CLASS_NAMES),'raw_ids':RAW_IDS.tolist(),'minimum_views':a.minimum_views,'maximum_feature_views':a.maximum_feature_views,'objects_total':len(objects),'objects_classified':len(by_color),'objects_unclassified':len(objects)-len(by_color),'surface_points':len(xyz),'surface_labeled':int((labels>0).sum()),'surface_labeled_fraction':float((labels>0).mean()),'surface_native_instance_points':int((instances>0).sum()),'objects':rows,'artifacts':{'mesh':{'path':str(meshes[0]),'sha256':sha(meshes[0])},'object_table':{'path':str(tables[0]),'sha256':sha(tables[0])},'surface':{'path':str(surface),'sha256':sha(surface)}},'ovi_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=OVI,text=True).strip()}
 manifest.update(frames=frames, query_workers=query_workers, unclassified_native_identity_retained=(a.end==4071), source_manifest_sha256=sha(a.source_manifest) if a.source_manifest else None)
 (a.output/'export_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
 command=[sys.executable,str(ROOT/'scripts/evaluate-semantickitti-surface.py'),'--surface',str(surface),'--sequence','8','--start','0','--end',str(a.end),'--max-distance-m','0.5','--query-workers',str(query_workers),'--output',str(a.output/'fullscan')]
 done=subprocess.run(command,text=True,capture_output=True); (a.output/'evaluation_command.json').write_text(json.dumps({'command':command,'returncode':done.returncode,'stdout':done.stdout,'stderr':done.stderr},indent=2));
 if done.returncode: raise RuntimeError(done.stderr[-2000:])
 subset_source=a.output/'subset_source'; subset_source.mkdir(exist_ok=True)
 (subset_source/'manifest.json').write_text(json.dumps({'status':'complete','failures':[],'sequence':8,'selected_frames':frames,'adapter':'OVI-native-surface-export'}))
 api_out=a.output/'official_api_subset'
 if a.end==100 and not api_out.exists():
  api=[sys.executable,str(ROOT/'scripts/evaluate-semantickitti-prediction-subset.py'),'--source-run',str(subset_source),'--prediction-root',str(a.output/'fullscan/predictions'),'--output',str(api_out)]
  completed=subprocess.run(api,text=True,capture_output=True)
  (a.output/'official_api_command.json').write_text(json.dumps({'command':api,'returncode':completed.returncode,'stdout':completed.stdout,'stderr':completed.stderr},indent=2))
  if completed.returncode: raise RuntimeError(completed.stderr[-2000:])
 print(json.dumps({'objects_total':len(objects),'objects_classified':len(by_color),'surface_points':len(xyz),'surface_labeled_fraction':manifest['surface_labeled_fraction'],'metrics':str(a.output/'fullscan/metrics.json')},indent=2))
if __name__=='__main__': main()
