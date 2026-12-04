#!/usr/bin/env python3
"""Same-frame RGB, sensor-projected instance GT and unmodified proposal masks."""
import argparse
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig
from gmmapro.evaluation.outdoor_queries import _pixels
from gmmapro.outdoor.proposals import load_proposal_frame

def main():
    p=argparse.ArgumentParser();p.add_argument("--frame",type=int,default=0);p.add_argument("--output",type=Path,required=True)
    p.add_argument('--proposal-cache',action='append',help='name=/runs/path; all masks, no GT selection')
    a=p.parse_args()
    sources=[value.split('=',1) for value in a.proposal_cache] if a.proposal_cache else [
        ('Verified eSAM-fast','/runs/deadline-20260912-outdoor-dev/esam-verified-global/seq08'),
        ('FastSAM-s','/runs/deadline-20260912-outdoor-dev/fastsam-s/seq08')]
    dataset=SemanticKittiDataset(SemanticKittiDatasetConfig(Path('/data/datasets/semantic_kitti'),sequence=8,end=100,max_depth_m=80.))
    rgb=cv2.cvtColor(cv2.imread(str(dataset.image_path(a.frame))),cv2.COLOR_BGR2RGB)
    with np.load(Path('/runs/outdoor-common-canonical-dev100-r2/queries')/f'{a.frame:06d}.npz') as q:
        inst=q['gt_instance'];valid=q['observed_mask'] & q['static_mask'] & (q['ranges_m']<=80) & (inst>0)
    pixels,inside=_pixels(dataset.scan_camera_points(dataset.read_scan(a.frame)),dataset.intrinsics,dataset.image_size)
    fig,axes=plt.subplots(len(sources)+1,1,figsize=(15,4*(len(sources)+1)))
    for ax in axes:ax.imshow(rgb);ax.set_xlim(0,rgb.shape[1]);ax.set_ylim(rgb.shape[0],0);ax.axis('off')
    axes[0].scatter(pixels[valid]%rgb.shape[1],pixels[valid]//rgb.shape[1],c=inst[valid]%20,cmap='tab20',s=2,vmin=0,vmax=19)
    axes[0].set_title(f'Frame {a.frame}: RGB + native visible static instance GT returns')
    for ax,(name,path) in zip(axes[1:],sources):
        proposal=load_proposal_frame(Path(path)/f'{a.frame:06d}.npz')
        overlay=np.zeros((*rgb.shape[:2],4));colors=plt.get_cmap('tab20')(np.arange(20))
        for i,mask in enumerate(proposal.masks):
            overlay[mask]=colors[i%20];overlay[mask,3]=.5
            ax.contour(mask.astype(float),levels=[.5],colors=[colors[i%20]],linewidths=.5)
        ax.imshow(overlay);ax.set_title(f'{name}: {len(proposal.masks)} full masks; no GT selection')
    fig.tight_layout();a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=120);plt.close(fig)

if __name__=='__main__':main()
