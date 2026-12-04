"""Object-region SigLIP probe using the existing indoor checkpoint.

This is a single masked-crop adapter, not OVI's six crops or a dense segmenter.
"""
from pathlib import Path
import hashlib
import numpy as np


def region_crops(rgb, masks, background=0.45):
    from PIL import Image
    rgb=np.asarray(rgb);masks=np.asarray(masks)
    if rgb.ndim!=3 or rgb.shape[-1]!=3 or rgb.dtype!=np.uint8:
        raise ValueError('uint8 HWC RGB required')
    if masks.ndim!=3 or masks.shape[1:]!=rgb.shape[:2] or masks.dtype!=np.bool_:
        raise ValueError('aligned boolean masks required')
    crops=[];indices=[]
    for i,mask in enumerate(masks):
        y,x=np.nonzero(mask)
        if not len(y):continue
        y0,y1,x0,x1=y.min(),y.max()+1,x.min(),x.max()+1
        crop=rgb[y0:y1,x0:x1].copy()
        crop[~mask[y0:y1,x0:x1]]=int(255*background)
        crops.append(Image.fromarray(crop));indices.append(i)
    return crops,np.asarray(indices,np.int64)


class SigLIPRegionEncoder:
    def __init__(self, names, checkpoint='/checkpoints/huggingface/google/siglip-large-patch16-384',device='cuda',batch_size=8):
        import torch
        import transformers
        from transformers import AutoModel,AutoProcessor
        self.device=device;self.batch_size=int(batch_size)
        if self.batch_size<1:raise ValueError('positive batch size required')
        root=Path(checkpoint)
        self.model=AutoModel.from_pretrained(root,local_files_only=True,torch_dtype=torch.float16 if device.startswith('cuda') else torch.float32).to(device).eval()
        self.processor=AutoProcessor.from_pretrained(root,local_files_only=True)
        self.prompts=[f'a photo of a {name}' for name in names]
        inputs=self.processor(text=self.prompts,padding='max_length',return_tensors='pt').to(device)
        with torch.inference_mode():
            self.text=torch.nn.functional.normalize(self.model.get_text_features(**inputs).float(),dim=-1)
        sources={}
        for path in sorted(root.iterdir()):
            if not path.is_file() or path.name=='README.md':continue
            h=hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda:f.read(1<<20),b''):h.update(block)
            sources[path.name]=h.hexdigest()
        self.provenance=dict(provider='siglip_single_mask_crop_probe',checkpoint=str(root),sources=sources,
            transformers=transformers.__version__,prompts=self.prompts,feature_dimension=int(self.text.shape[1]),
            logit_scale=float(self.model.logit_scale.exp().item()),logit_bias=float(self.model.logit_bias.item()),
            policy='Same existing indoor model, NOT full OVI six-crop or multiview pipeline',batch_size=self.batch_size)

    def encode_regions(self,rgb,masks):
        import torch
        crops,retained=region_crops(rgb,masks)
        features=[]
        with torch.inference_mode():
            for start in range(0,len(crops),self.batch_size):
                inputs=self.processor(images=crops[start:start+self.batch_size],return_tensors='pt').to(self.device)
                inputs['pixel_values']=inputs['pixel_values'].to(dtype=self.model.dtype)
                features.append(torch.nn.functional.normalize(self.model.get_image_features(**inputs).float(),dim=-1))
        return (torch.cat(features) if features else torch.empty((0,self.text.shape[1]),device=self.device)),retained
