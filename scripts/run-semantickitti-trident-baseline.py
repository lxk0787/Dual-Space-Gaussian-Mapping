#!/usr/bin/env python3
"""Pinned official Trident encoder with RayFronts SemanticVoxelMap on SemanticKITTI.

Only the SemanticKITTI RGB-D/GT-pose adapter and output container live here.
The Trident encoder and 3-D voxel mapper are imported from the pinned
RayFronts checkout; no semantic or instance GT is read during mapping.
"""
from __future__ import annotations
import argparse, hashlib, json, os, resource, subprocess, sys, time, types
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CLASSES=("car","bicycle","motorcycle","truck","other vehicle","person","bicyclist","motorcyclist","road","parking","sidewalk","other ground","building","fence","vegetation","trunk","terrain","pole","traffic sign")
RAW_IDS=np.asarray((10,11,15,18,20,30,31,32,40,44,48,49,50,51,70,71,72,80,81),np.uint16)

def sha(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def write(path,value): Path(path).write_text(json.dumps(value,indent=2,sort_keys=True)+"\n")
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--output",type=Path,required=True);p.add_argument("--dataset-root",type=Path,default=Path("/data/datasets/semantic_kitti"));p.add_argument("--rayfronts-root",type=Path,default=Path("/data/external/RayFronts"));p.add_argument("--sequence",type=int,default=8);p.add_argument("--start",type=int,default=0);p.add_argument("--end",type=int,required=True);p.add_argument("--max-depth-m",type=float,default=80.);p.add_argument("--voxel-m",type=float,default=.5);p.add_argument("--gpu",type=int,required=True);p.add_argument("--seed",type=int,default=0);p.add_argument("--evaluate",action="store_true");a=p.parse_args()
 if a.output.exists() or min(a.max_depth_m,a.voxel_m)<=0:raise ValueError("new output, positive depth/voxel required")
 a.output.mkdir(parents=True)
 os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID";os.environ["CUDA_VISIBLE_DEVICES"]=str(a.gpu)
 sys.path[:0]=[str(ROOT/"src"),str(a.rayfronts_root)];sys.modules["rerun"]=types.ModuleType("rerun")
 import torch
 from gmmapro.outdoor import SemanticKittiDataset,SemanticKittiDatasetConfig
 from rayfronts.image_encoders.trident.trident import TridentEncoder
 from rayfronts.mapping.semantic_voxel_map import SemanticVoxelMap
 torch.manual_seed(a.seed);np.random.seed(a.seed);torch.cuda.manual_seed_all(a.seed)
 # Trident hard-codes a remote torch.hub repository although the exact DINO
 # source and checkpoint are already cached locally.  Resolve only that call
 # locally to avoid a network/fork-validation request; model construction and
 # its pretrained state remain upstream's dino_vitb16 path.
 upstream_hub_load=torch.hub.load
 def cached_dino_hub(repo_or_dir,model,*args,**kwargs):
  if repo_or_dir=="facebookresearch/dino:main" and model=="dino_vitb16":
   return upstream_hub_load("/root/.cache/torch/hub/facebookresearch_dino_main",model,*args,source="local",**kwargs)
  return upstream_hub_load(repo_or_dir,model,*args,**kwargs)
 torch.hub.load=cached_dino_hub
 data=SemanticKittiDataset(SemanticKittiDatasetConfig(root=a.dataset_root,sequence=a.sequence,start=a.start,end=a.end,max_depth_m=a.max_depth_m))
 checkpoints=[Path("/root/.cache/clip/ViT-L-14.pt"),Path("/root/.cache/torch/hub/checkpoints/dino_vitbase16_pretrain.pth"),Path("/checkpoints/RayFronts/SAM/sam_vit_l_0b3195.pth")]
 if not all(x.is_file() for x in checkpoints):raise FileNotFoundError("required local Trident checkpoint absent")
 enc=TridentEncoder(device="cuda",clip_type="openai",model_type="ViT-L/14",vfm_model="dino",sam_model_type="vit_l",sam_ckpt=str(checkpoints[2]))
 mapper=SemanticVoxelMap(torch.as_tensor(data.intrinsics,dtype=torch.float32,device="cuda"),device="cuda",visualizer=None,encoder=enc,interp_mode="bilinear",max_pts_per_frame=-1,vox_size=a.voxel_m,vox_accum_period=1,windowing=False)
 frames=[];timings=[];started=time.perf_counter()
 with torch.inference_mode():
  for f in data:
   rgb=torch.from_numpy(cv2.resize(f.rgb,(512,512),interpolation=cv2.INTER_LINEAR)).to("cuda",torch.float32).permute(2,0,1)[None]/255
   depth=torch.from_numpy(f.depth_m).to("cuda",torch.float32)[None,None];pose=torch.from_numpy(f.world_from_camera).to("cuda",torch.float32)[None]
   t=time.perf_counter();mapper.process_posed_rgbd(rgb,depth,pose);torch.cuda.synchronize();timings.append(time.perf_counter()-t);frames.append(int(f.frame_id))
  mapper.accum_semantic_voxels();text=enc.encode_labels(list(CLASSES));text=text/text.norm(dim=-1,keepdim=True);feature=mapper.global_vox_feat;feature=feature/feature.norm(dim=-1,keepdim=True);index=torch.softmax(100*(feature@text.T),dim=-1).argmax(dim=-1).cpu().numpy();xyz=mapper.global_vox_xyz.cpu().numpy().astype(np.float32)
 labels=RAW_IDS[index];np.savez_compressed(a.output/"rayfronts_surface.npz",xyz=xyz,labels=labels);mapper.save(a.output/"rayfronts_map.pt")
 manifest={"condition":"pinned official TridentEncoder + RayFronts SemanticVoxelMap; SemanticKITTI adapter only","semantic_ground_truth_used_for_mapping":False,"upstream_commit":subprocess.check_output(["git","-C",str(a.rayfronts_root),"rev-parse","HEAD"],text=True).strip(),"sequence":a.sequence,"selected_frames":frames,"depth_source":"lidar_camera_z","max_depth_m":a.max_depth_m,"voxel_m":a.voxel_m,"seed":a.seed,"gpu":a.gpu,"surface_points":len(xyz),"mapping_s_mean":float(np.mean(timings)),"mapping_s_p95":float(np.percentile(timings,95)),"wall_s":time.perf_counter()-started,"peak_vram_bytes":int(torch.cuda.max_memory_allocated()),"peak_rss_bytes":int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),"checkpoints":{str(x):sha(x) for x in checkpoints},"script_sha256":sha(__file__),"failures":[]}
 write(a.output/"manifest.json",manifest)
 if a.evaluate:subprocess.run([sys.executable,str(ROOT/"scripts/evaluate-semantickitti-surface.py"),"--surface",str(a.output/"rayfronts_surface.npz"),"--sequence",str(a.sequence),"--start",str(a.start),"--end",str(a.end),"--output",str(a.output/"evaluation"),"--skip-official-scripts"],cwd=ROOT,check=True)
 print(json.dumps(manifest,indent=2))
if __name__=="__main__":main()
