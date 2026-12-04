"""Vectorized occupied snapshot deltas, retaining exact serialized geometry.

No fitting, fusion, filtering, or covariance arithmetic occurs here. Inputs are
the already-recorded causal native deltas. Removed IDs are applied before
replacement rows, matching the reference replay dictionary's order.
"""
import numpy as np
from .field_support import GeometrySnapshot


def apply_snapshot_delta(previous, revision, removed, ids, means, covariances):
    raw=np.asarray(ids)
    if raw.size and (raw.dtype.kind not in 'iu' or np.any(raw<=0)):
        raise ValueError('positive occupied component IDs required')
    ids=raw.astype(np.uint64).reshape(-1)
    means=np.asarray(means,np.float64).reshape(-1,3)
    covariances=np.asarray(covariances,np.float64).reshape(-1,3,3)
    if len(ids)!=len(means) or len(ids)!=len(covariances):
        raise ValueError('aligned geometry delta arrays required')
    if len(ids):
        # Last row wins for duplicate updates, exactly as dict assignment.
        order=np.argsort(ids,kind='stable');sorted_ids=ids[order]
        last=np.r_[sorted_ids[1:]!=sorted_ids[:-1],True]
        selected=order[last];ids,means,covariances=ids[selected],means[selected],covariances[selected]
    if previous is None:
        return GeometrySnapshot(revision,ids,means,covariances)
    keep=np.ones(len(previous.ids),bool)
    removed=np.asarray(removed,np.uint64).reshape(-1)
    positions=np.searchsorted(previous.ids,removed)
    valid=positions<len(previous.ids)
    valid[valid]&=previous.ids[positions[valid]]==removed[valid]
    keep[positions[valid]]=False
    base_ids=previous.ids[keep];base_means=previous.means[keep];base_cov=previous.covariances[keep]
    positions=np.searchsorted(base_ids,ids)
    existing=positions<len(base_ids)
    existing[existing]&=base_ids[positions[existing]]==ids[existing]
    base_means[positions[existing]]=means[existing]
    base_cov[positions[existing]]=covariances[existing]
    new_ids=ids[~existing]
    combined=np.concatenate((base_ids,new_ids))
    out_means=np.concatenate((base_means,means[~existing]))
    out_cov=np.concatenate((base_cov,covariances[~existing]))
    # Native births usually append monotonic IDs. Only interleaved insertions
    # need a full reorder; no repeated Python list-of-dicts reconstruction.
    if len(base_ids) and len(new_ids) and new_ids[0]<base_ids[-1]:
        order=np.argsort(combined,kind='stable')
        combined,out_means,out_cov=combined[order],out_means[order],out_cov[order]
    return GeometrySnapshot(revision,combined,out_means,out_cov)
