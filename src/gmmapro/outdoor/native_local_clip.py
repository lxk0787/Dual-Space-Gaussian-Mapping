"""Pinned NACLIP encoder used only for temporary local semantic completion.

Not a reproduction of the full NACLIP or RayFronts system: the surrounding
proposal gates and GMMap are ours. Neither features nor GT enter free space.
"""
from pathlib import Path
import hashlib
import subprocess
import sys
import types
import numpy as np


def sliding_boxes(height, width, crop=224, stride=112):
    if min(height,width,crop,stride)<=0 or stride>crop: raise ValueError('invalid sliding-window geometry')
    boxes=[]
    for y in range(max(height-crop+stride-1,0)//stride+1):
        for x in range(max(width-crop+stride-1,0)//stride+1):
            y2=min(y*stride+crop,height);x2=min(x*stride+crop,width)
            boxes.append((max(y2-crop,0),y2,max(x2-crop,0),x2))
    return boxes


def scalar_local_prediction(patch_features, text, image_shape):
    """Interpolate class logits, not a full-resolution language feature tensor."""
    import torch
    import torch.nn.functional as F
    if patch_features.ndim != 4 or patch_features.shape[0] != 1:
        raise ValueError('one BCHW feature map is required')
    if text.ndim != 2 or text.shape[1] != patch_features.shape[1] or text.shape[0] < 2:
        raise ValueError('text and patch feature dimensions must align')
    features = F.normalize(patch_features.float(), dim=1)
    text = F.normalize(text.float(), dim=-1)
    logits = 100 * torch.einsum('cd,bdhw->bchw', text, features)
    logits = F.interpolate(logits, size=tuple(image_shape), mode='bilinear', align_corners=False)[0]
    values, indices = logits.topk(2,dim=0)
    probability = torch.exp(values[0]-torch.logsumexp(logits,dim=0))
    return tuple(x.detach().cpu().numpy() for x in (indices[0],probability,values[0]-values[1]))


class NativeNACLIPLocalEncoder:
    def __init__(self, class_names, *, checkpoint, upstream_root='/data/external/RayFronts',
                 device='cuda', gaussian_sigma=5.0, input_resolution=(224,224)):
        import torch
        checkpoint=Path(checkpoint)
        if not checkpoint.is_file(): raise FileNotFoundError(checkpoint)
        self.input_resolution=tuple(int(x) for x in input_resolution)
        self.sliding = False
        if len(self.input_resolution)!=2 or min(self.input_resolution)<=0:
            raise ValueError('invalid local input resolution')
        root=Path(upstream_root).resolve()
        sys.path.insert(0,str(root))
        sys.modules.setdefault('rerun',types.ModuleType('rerun'))
        from rayfronts.image_encoders.naclip.naclip import NACLIPEncoder
        self.encoder=NACLIPEncoder(model_version=str(checkpoint),gauss_std=gaussian_sigma,device=device)
        self.device=device
        with torch.inference_mode():
            self.text=None if class_names is None else self.encoder.encode_labels(list(class_names))
        digest=hashlib.sha256()
        with checkpoint.open('rb') as stream:
            for block in iter(lambda:stream.read(1<<20),b''):digest.update(block)
        files=['rayfronts/image_encoders/naclip/naclip.py','rayfronts/image_encoders/naclip/clip_utils/model.py',
               'rayfronts/image_encoders/prompt_templates.py']
        self._provenance=dict(provider='pinned_naclip_encoder_local_completion',
            checkpoint=str(checkpoint.resolve()),checkpoint_sha256=digest.hexdigest(),
            upstream_commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
            source_sha256={f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files},
            input_resolution=list(self.input_resolution),class_names=None if class_names is None else list(class_names),
            prompt_templates=len(self.encoder.prompt_templates),gaussian_sigma=gaussian_sigma,
            interpolation='normalized patch cosine logits bilinear, not dense full-resolution feature interpolation',
            text_sha256=None if self.text is None else hashlib.sha256(self.text.cpu().numpy().tobytes()).hexdigest(),persistent_features=False)

    def predict_local_classes(self,rgb,unused_text=None):
        return self._forward(rgb)

    def encode_joint(self, rgb, masks):
        """One image forward for scalar pixels AND mask-pooled object vectors."""
        return self._forward(rgb, masks)

    def encode_regions(self, rgb, masks):
        """Text-free region descriptors; vocabulary is not an input to mapping."""
        if self.text is not None:
            raise ValueError('text-free encoding requires class_names=None')
        _, features, indices = self._forward(rgb, masks)
        return features.detach().cpu().numpy(), indices

    def _forward(self, rgb, masks=None):
        import torch
        import torch.nn.functional as F
        rgb=np.asarray(rgb)
        if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:
            raise ValueError('RGB must be uint8 HWC')
        if self.text is None and masks is None:
            raise ValueError('text-free encoding requires region masks')
        if masks is not None:
            masks=np.asarray(masks)
            if masks.ndim!=3 or masks.shape[1:]!=rgb.shape[:2] or masks.dtype!=np.bool_:
                raise ValueError('joint masks must be aligned boolean NxHxW')
            if not self.sliding:
                raise ValueError('joint encoding requires explicit sliding geometry')
        with torch.inference_mode():
            image=torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device,torch.float32).permute(2,0,1)[None]/255
            if self.sliding:
                boxes=sliding_boxes(*rgb.shape[:2])
                logits=None if self.text is None else torch.zeros((len(self.text),*rgb.shape[:2]),device=self.device)
                count=torch.zeros(rgb.shape[:2],device=self.device)
                text=None if self.text is None else F.normalize(self.text.float(),dim=-1)
                pooled=None
                if masks is not None:
                    for y1,y2,x1,x2 in boxes: count[y1:y2,x1:x2]+=1
                    mask_weights=torch.from_numpy(np.ascontiguousarray(masks)).to(self.device,torch.float32)/count
                    if text is not None:
                        pooled=torch.zeros((len(masks),text.shape[1]),device=self.device)
                    count.zero_()
                for start in range(0,len(boxes),8):
                    batch_boxes=boxes[start:start+8]
                    crops=torch.cat([F.interpolate(image[:,:,y1:y2,x1:x2],size=(224,224),mode='bilinear',align_corners=False)
                                     for y1,y2,x1,x2 in batch_boxes])
                    feature=F.normalize(self.encoder.encode_image_to_feat_map(crops).float(),dim=1)
                    local=None if text is None else 100*torch.einsum('cd,bdhw->bchw',text,feature)
                    if masks is not None and pooled is None:
                        pooled=torch.zeros((len(masks),feature.shape[1]),device=self.device)
                    for i,(y1,y2,x1,x2) in enumerate(batch_boxes):
                        if local is not None:
                            logits[:,y1:y2,x1:x2]+=F.interpolate(local[i:i+1],size=(y2-y1,x2-x1),mode='bilinear',align_corners=False)[0]
                        count[y1:y2,x1:x2]+=1
                        if pooled is not None and len(masks):
                            # Inverse overlap coverage prevents counting central
                            # pixels more often than edge pixels. Area pooling
                            # retains fractional support from thin masks.
                            weight=F.interpolate(mask_weights[:,None,y1:y2,x1:x2],size=feature.shape[-2:],mode='area')[:,0]
                            weight*=((y2-y1)*(x2-x1))/(feature.shape[-2]*feature.shape[-1])
                            pooled+=torch.einsum('nhw,dhw->nd',weight,feature[i])
                if not bool(torch.all(count>0)):raise RuntimeError('uncovered sliding-window pixels')
                scalar=None
                if logits is not None:
                    logits/=count
                    values,indices=logits.topk(2,dim=0)
                    scalar=tuple(x.cpu().numpy() for x in (indices[0],torch.exp(values[0]-torch.logsumexp(logits,dim=0)),values[0]-values[1]))
                if pooled is not None:
                    keep=torch.linalg.vector_norm(pooled,dim=-1)>1e-8
                    return scalar,F.normalize(pooled[keep],dim=-1),np.flatnonzero(keep.cpu().numpy())
                return scalar
            image=F.interpolate(image,size=self.input_resolution,mode='bilinear',align_corners=False)
            features=self.encoder.encode_image_to_feat_map(image)
            return scalar_local_prediction(features,self.text,rgb.shape[:2])

    def provenance(self):
        return dict(self._provenance, spatial_policy='crop224_stride112_batch8' if self.sliding else 'resize224',
                    local_adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
