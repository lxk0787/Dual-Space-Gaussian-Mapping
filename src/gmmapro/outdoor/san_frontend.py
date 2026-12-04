"""Pinned official SAN semantic inference plus object-only language readout.

No B0/NACLIP/RADIO ensemble. FastSAM proposal identities remain the controlled
association input; SAN's queries are NOT treated as persistent object IDs.
"""
from pathlib import Path
import hashlib
import subprocess
import sys

import numpy as np

SAN_COMMIT = "e19262d1a23992fc2cef934d6756b89ff50fe5c3"
SAN_CHECKPOINT_SHA = "d616d2767b206d66b70a7742398c9b818beaf9742e134894449196af11bf19da"


def semantic_scores_to_prediction(scores, output_ids):
    """Preserve official argmax; normalize nonnegative scores for map weights.

    SAN sums query probabilities times soft masks. These scores are not a
    calibrated pixel posterior, and can exceed one before normalization.
    """
    import torch
    from .semantic_map import SemanticPrediction
    ids=np.asarray(output_ids,np.uint16)
    if scores.ndim!=3 or len(ids)!=len(scores) or len(np.unique(ids))!=len(ids) or np.any(ids==0):
        raise ValueError("one-to-one positive semantic taxonomy required")
    if not bool(torch.isfinite(scores).all()) or bool((scores<0).any()):
        raise ValueError("finite nonnegative SAN scores required")
    value,index=scores.max(dim=0);total=scores.sum(dim=0)
    labels=ids[index.cpu().numpy()];confidence=(value/total.clamp_min(1e-12)).cpu().numpy().astype(np.float32)
    labels[total.cpu().numpy()<=0]=0
    return SemanticPrediction(labels,confidence)


def pool_query_features(mask_logits, embeddings, foreground, proposals, image_size, padded_size):
    """Area-overlap readout of temporary SAN queries onto existing 2D entities.

    No extra visual forward, per-pixel embedding map, or cross-space vectors.
    Normalize query responsibility at each low-resolution position so duplicate
    overlapping masks cannot amplify a pixel's language contribution.
    """
    import torch
    import torch.nn.functional as F
    if mask_logits.ndim!=3 or embeddings.ndim!=2 or len(mask_logits)!=len(embeddings):
        raise ValueError("aligned query masks and embeddings required")
    if foreground.shape!=(len(embeddings),) or proposals.ndim!=3:
        raise ValueError("aligned foreground and entity masks required")
    if not all(bool(torch.isfinite(x).all()) for x in (mask_logits,embeddings,foreground,proposals)):
        raise ValueError("finite query evidence required")
    if bool(((foreground<0)|(foreground>1)).any()) or bool(((proposals<0)|(proposals>1)).any()):
        raise ValueError("mask/foreground weights must lie in [0,1]")
    ih,iw=map(int,image_size);ph,pw=map(int,padded_size)
    if min(ih,iw)<=0 or ph<ih or pw<iw:raise ValueError("invalid image padding")
    if not len(proposals):return embeddings.new_empty((0,embeddings.shape[1])),np.empty(0,np.int64)
    masks=F.interpolate(proposals[:,None].float(),size=(ih,iw),mode='area')
    masks=F.pad(masks,(0,pw-iw,0,ph-ih))
    masks=F.interpolate(masks,size=mask_logits.shape[-2:],mode='area')[:,0]
    responsibility=mask_logits.float().sigmoid()*foreground[:,None,None]
    responsibility/=responsibility.sum(dim=0,keepdim=True).clamp_min(1e-12)
    overlap=torch.einsum('nhw,qhw->nq',masks,responsibility)
    vectors=overlap@F.normalize(embeddings.float(),dim=-1)
    valid=torch.linalg.vector_norm(vectors,dim=-1)>1e-8
    return F.normalize(vectors[valid],dim=-1),np.flatnonzero(valid.cpu().numpy())


class SANSemanticProvider:
    name = "official_san_b16_single_frontend"

    def __init__(self,class_names,output_label_ids,proposal_cache,*,device='cuda',
                 upstream_root='/data/external/SAN',checkpoint='/checkpoints/SAN/san_vit_b_16.pth',
                 maximum_regions=48,persist_region_features=True):
        import torch
        import open_clip
        import timm
        from .findanything_gt_input import record
        root=Path(upstream_root).resolve();checkpoint=Path(checkpoint).resolve()
        commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
        if commit!=SAN_COMMIT:raise ValueError('SAN upstream commit differs')
        if subprocess.check_output(['git','-C',str(root),'status','--porcelain'],text=True).strip():
            raise ValueError('SAN upstream must remain unmodified')
        ckpt=record(checkpoint)
        if ckpt['sha256']!=SAN_CHECKPOINT_SHA:raise ValueError('SAN weight checksum differs')
        # Legacy upstream Transformer assumes LND. Do not silently execute with
        # the current main-environment OpenCLIP API; use an isolated overlay.
        import importlib.metadata
        if importlib.metadata.version('open_clip_torch')!='2.16.0' or timm.__version__!='0.6.13':
            raise RuntimeError('SAN requires isolated open_clip 2.16.0/timm 0.6.13 overlay')
        sys.path.insert(0,str(root))
        import san
        from detectron2.config import get_cfg
        from detectron2.projects.deeplab import add_deeplab_config
        from detectron2.modeling import build_model
        from detectron2.data.transforms import ResizeShortestEdge
        cfg=get_cfg();add_deeplab_config(cfg);san.add_san_config(cfg)
        cfg.merge_from_file(str(root/'configs/san_clip_vit_res4_coco.yaml'))
        # Every parameter is present in the strict loaded official checkpoint.
        # Avoid downloading a redundant CLIP initial weight before overriding it.
        cfg.MODEL.SAN.CLIP_PRETRAINED_NAME='';cfg.MODEL.DEVICE='cpu'
        self.model=build_model(cfg).eval()
        self.model.load_state_dict(torch.load(checkpoint,map_location='cpu')['model'],strict=True)
        self.model.to(device);self.device=device
        self.resize=ResizeShortestEdge([cfg.INPUT.MIN_SIZE_TEST]*2,cfg.INPUT.MAX_SIZE_TEST)
        self.target_class_names=tuple(str(n) for n in class_names)
        self.target_label_ids=np.asarray(output_label_ids,np.uint16)
        if not self.target_class_names or len(self.target_class_names)!=len(self.target_label_ids):
            raise ValueError('SAN query taxonomy must align')
        if len(set(self.target_class_names))!=len(self.target_class_names) or len(np.unique(self.target_label_ids))!=len(self.target_label_ids) or np.any(self.target_label_ids==0):
            raise ValueError('unique positive SAN taxonomy required')
        if maximum_regions<1:raise ValueError('positive region bound required')
        self.maximum_regions=int(maximum_regions);self.proposal_cache=Path(proposal_cache)
        self.persist_region_features=bool(persist_region_features)
        self.last_region_features=();self.last_region_class_evidence=();self.last_local_class_evidence=None
        self._query_masks=None;self._query_vectors=None;self._padded_size=None
        self.model.side_adapter_network.register_forward_hook(self._capture_masks)
        self.model.clip_rec_head.register_forward_hook(self._capture_vectors)
        # Official dynamic vocabulary includes the learned no-object embedding.
        with torch.inference_mode():
            self.classifier=self.model.ov_classifier.get_classifier_by_vocabulary(list(self.target_class_names))
        self.feature_provenance=dict(provider=self.name,upstream_commit=commit,checkpoint=ckpt,
            source_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted((root/'san').rglob('*.py'))},
            adapter=record(__file__),feature_dimension=512,parameter_count=sum(p.numel() for p in self.model.parameters()),
            class_names=list(self.target_class_names),output_label_ids=self.target_label_ids.tolist(),
            training='Official COCO-Stuff171 SAN B16, no benchmark fine tuning',
            torch=torch.__version__,open_clip='2.16.0',timm=timm.__version__,
            official_preprocess=dict(short_edge=cfg.INPUT.MIN_SIZE_TEST,max_edge=cfg.INPUT.MAX_SIZE_TEST,format='RGB'),
            official_semantic_argmax=True,confidence='query-summed native scores normalized per pixel; not calibrated',
            object_readout='normalized query-mask responsibility area-pooled onto unchanged FastSAM regions',
            visual_encoders=1,persistent_dense_features=False,bank_compatibility='SAN CLIP B16; do not append old NACLIP object bank')

    def _capture_masks(self,module,inputs,output):
        self._query_masks=output[0][-1].detach()[0]
        self._padded_size=tuple(inputs[0].shape[-2:])

    def _capture_vectors(self,module,inputs,output):
        self._query_vectors=output.detach()[0]

    def predict(self,frame):
        import torch
        from .proposals import load_proposal_frame
        from .segmentation import RegionLanguageFeature
        self.last_region_features=();self.last_region_class_evidence=();self.last_local_class_evidence=None
        rgb=np.asarray(frame.rgb)
        if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3:raise ValueError('uint8 RGB required')
        transformed=self.resize.get_transform(rgb).apply_image(rgb)
        image=torch.as_tensor(np.ascontiguousarray(transformed.transpose(2,0,1)),dtype=torch.float32)
        try:
            with torch.inference_mode():
                output=self.model([dict(image=image,height=rgb.shape[0],width=rgb.shape[1],vocabulary=list(self.target_class_names))])[0]['sem_seg']
                prediction=semantic_scores_to_prediction(output,self.target_label_ids)
                if self.persist_region_features:
                    proposals=load_proposal_frame(self.proposal_cache/f'{frame.frame_id:06d}.npz',image_shape=frame.depth_m.shape)
                    area=proposals.masks.reshape(len(proposals.masks),-1).sum(1) if len(proposals.masks) else np.empty(0)
                    order=np.asarray(sorted(np.flatnonzero(area>0),key=lambda i:(-float(proposals.scores[i]),int(area[i]),int(i)))[:self.maximum_regions],np.int64)
                    logits=self.model.ov_classifier.logit_scale.exp()*self._query_vectors@self.classifier.T
                    foreground=1.-logits.softmax(dim=-1)[:,-1]
                    vectors,keep=pool_query_features(self._query_masks,self._query_vectors,foreground,
                        torch.as_tensor(np.ascontiguousarray(proposals.masks[order]),device=self.device,dtype=torch.float32),
                        transformed.shape[:2],self._padded_size)
                    vectors=vectors.cpu().numpy().astype(np.float32)
                    self.last_region_features=tuple(RegionLanguageFeature(entity_id=int(order[k])+1,feature=vectors[i].copy(),weight=float(proposals.scores[order[k]])) for i,k in enumerate(keep))
            return prediction
        finally:
            self._query_masks=None;self._query_vectors=None;self._padded_size=None
