"""Boundary-constrained same-encoder semantic agreement, without GT or tracking."""
import numpy as np

from .semantic_map import SemanticPrediction


def region_local_consensus(base, local, regions, target_ids, allowed_ids,
                           minimum_log_ratio=float(np.log(2.0)), minimum_quality=.1):
    """Overlay only region/local agreeing winners inside that region's mask.

    No comparison of independently calibrated B0 and CLIP softmax scores.
    Region/local logits MUST share one encoder/text space. Their confidence
    minimum is a conservative heuristic, NOT independent Bayesian evidence.
    Each pixel contributes once; overlap ties resolve by stable entity ID.
    """
    if not np.isfinite(minimum_log_ratio) or minimum_log_ratio < 0 or not 0 <= minimum_quality <= 1:
        raise ValueError('invalid consensus thresholds')
    if local is None:
        return base, dict(changed_pixels=0, eligible_pixels=0)
    target_ids = np.asarray(target_ids, np.uint16)
    allowed = set(int(i) for i in allowed_ids)
    if len(target_ids)<2 or len(np.unique(target_ids)) != len(target_ids) or not allowed.issubset(set(map(int,target_ids))):
        raise ValueError('invalid consensus taxonomy')
    indices = np.asarray(local.class_indices)
    confidence = np.asarray(local.confidence)
    gaps = np.asarray(local.top2_logit_gap)
    if any(a.shape != base.labels.shape for a in (indices,confidence,gaps)):
        raise ValueError('consensus arrays must align')
    if (not np.issubdtype(indices.dtype,np.integer) or np.any(indices<0) or np.any(indices>=len(target_ids))
        or not np.isfinite(confidence).all() or not np.isfinite(gaps).all()
        or np.any(confidence<0) or np.any(confidence>1) or np.any(gaps<0)):
        raise ValueError('invalid local consensus evidence')
    labels = base.labels.copy(); quality = base.confidence.copy()
    best = np.full(labels.shape,-np.inf,np.float64)
    owner = np.full(labels.shape,np.iinfo(np.int64).max,np.int64)
    candidate_labels = target_ids[indices]
    eligible_local = gaps >= minimum_log_ratio
    for region in sorted(regions,key=lambda r:int(r.entity_id)):
        logits=np.asarray(region.class_logits,np.float64)
        mask=np.asarray(region.mask,bool)
        if logits.shape != (len(target_ids),) or mask.shape != labels.shape or not np.isfinite(logits).all():
            raise ValueError('region consensus evidence must align')
        q=float(region.proposal_quality)
        if not 0 <= q <= 1:raise ValueError('invalid proposal quality')
        order=np.argsort(-logits,kind='stable'); winner=int(order[0])
        if int(target_ids[winner]) not in allowed or logits[winner]-logits[order[1]] < minimum_log_ratio:
            continue
        probability=1./np.exp(logits-logits[winner]).sum()
        score=q*np.minimum(confidence,probability)
        selected=(mask & eligible_local & (candidate_labels == target_ids[winner]) & (score>=minimum_quality))
        better=selected & ((score>best) | ((score==best)&(int(region.entity_id)<owner)))
        labels[better]=target_ids[winner];quality[better]=score[better]
        best[better]=score[better];owner[better]=int(region.entity_id)
    changed=labels != base.labels
    # Agreement does not boost/rewrite an already identical class observation.
    quality[~changed]=base.confidence[~changed]
    top_ids=None if base.topk_labels is None else base.topk_labels.copy()
    top_conf=None if base.topk_confidence is None else base.topk_confidence.copy()
    if top_ids is not None:
        top_ids[changed]=0;top_conf[changed]=0
        top_ids[...,0][changed]=labels[changed];top_conf[...,0][changed]=quality[changed]
    abstain=None if base.semantic_abstain is None else base.semantic_abstain.copy()
    if abstain is not None:abstain[changed]=False
    result=SemanticPrediction(labels,quality,top_ids,top_conf,abstain)
    return result,dict(changed_pixels=int(changed.sum()),eligible_pixels=int(np.isfinite(best).sum()),
        by_label={str(int(k)):int(v) for k,v in zip(*np.unique(labels[changed],return_counts=True))})
