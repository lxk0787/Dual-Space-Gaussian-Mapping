#!/usr/bin/env python3
"""Inspect released trace constants and compare box coordinates to mask support."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from gmmapro.outdoor.esam_input_contract import FAST_SHA
from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.proposals import load_proposal_frame


def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",action="append",default=[])
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    path=Path('/checkpoints/FindAnything/esam-model-fast.pt')
    assert record(path)['sha256']==FAST_SHA
    model=torch.jit.load(str(path),map_location='cpu');code,constants=model.code_with_constants
    assert 'False, [0.5, 0.5]' in code and '[2., 2.]' in code
    x=constants.c159.detach().cpu().numpy().ravel()/512.
    y=constants.c162.detach().cpu().numpy().ravel()/512.
    inputs={}
    for name,(h,w) in [('legacy_external320',(240,320)),('verified_external640',(480,640)),('native1226',(370,1226))]:
        ih,iw=h//2,w//2
        inputs[name]=dict(external_hw=[h,w],internal_hw=[ih,iw],prompts=len(x),
            prompts_inside_image=int(((x>=0)&(x<iw)&(y>=0)&(y<ih)).sum()),
            internal_prompt_xy_min=[float(x.min()),float(y.min())],
            internal_prompt_xy_max=[float(x.max()),float(y.max())])
    caches={}
    for argument in a.cache:
        name,root=argument.split('=',1);root=Path(root);errors=[];count=0
        for path in sorted(root.glob('*.npz')):
            frame=load_proposal_frame(path)
            for mask,box in zip(frame.masks,frame.boxes_xyxy):
                yy,xx=np.nonzero(mask)
                if not len(xx):continue
                observed=np.asarray([xx.min(),yy.min(),xx.max(),yy.max()])
                errors.append(float(np.abs(observed-box).max()));count+=1
        caches[name]=dict(masks=count,max_box_mask_pixel_error=max(errors,default=None),
            mean_box_mask_pixel_error=float(np.mean(errors)) if errors else None,
            source=record(root/'manifest.json'))
    result=dict(schema='esam_fast_actual_trace_coordinate_audit_v1',source=record('/checkpoints/FindAnything/esam-model-fast.pt'),
        input_contracts=inputs,box_contract='box computed on internal half grid; masks alone upsampled x2',
        caches=caches,generator=record(__file__))
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
