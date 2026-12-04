"""Complete only unknown pixels; preserve every existing visual decision."""
import numpy as np
from .semantic_map import SemanticPrediction


def complete_unknown(base, fallback):
    if base.labels.shape != fallback.labels.shape:
        raise ValueError('unaligned coarse fallback')
    keep=(base.labels==0)&(fallback.labels>0)
    if base.semantic_abstain is not None:keep &= ~base.semantic_abstain
    labels=base.labels.copy();confidence=base.confidence.copy()
    labels[keep]=fallback.labels[keep];confidence[keep]=fallback.confidence[keep]
    kl=kc=None
    if base.topk_labels is not None:
        kl=base.topk_labels.copy();kc=base.topk_confidence.copy()
        kl[keep]=0;kc[keep]=0
        kl[...,0][keep]=labels[keep];kc[...,0][keep]=confidence[keep]
    return SemanticPrediction(labels,confidence,kl,kc,base.semantic_abstain),int(keep.sum())


class CoarseUnknownCompletion:
    def __init__(self, provider, structure):
        self.provider=provider;self.structure=structure;self.filled_pixels=0

    def __getattr__(self,name):return getattr(self.provider,name)

    def predict(self,frame):
        result=self.provider.predict(frame)
        if self.structure.last_fallback_frame_id != frame.frame_id:
            raise ValueError('stale structure fallback')
        result,count=complete_unknown(result,self.structure.last_fallback_prediction)
        self.filled_pixels+=count
        return result

    def statistics(self):
        value=self.provider.statistics() if hasattr(self.provider,'statistics') else {}
        return dict(value,coarse_unknown_filled_pixels=self.filled_pixels)
