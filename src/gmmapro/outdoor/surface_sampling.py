"""Centered, anisotropic tangent sampling with a fixed per-mode point budget."""
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=16)
def _odd_count_pairs(budget):
    pairs=np.asarray([(i,j) for i in range(1,budget+1,2)
                      for j in range(1,budget//i+1,2)],np.int64)
    pairs.flags.writeable=False
    return pairs


def centered_tangent_offsets(radii, spacing, budget):
    """Choose centered odd counts; optimize rectangular half-cell error proxy.

    For an axis with one sample the worst 1-D distance is r; with n>=3 it
    is r/(n-1). Minimize their squared sum over odd count pairs whose product
    is <= budget. This proxy is NOT a guarantee after elliptical clipping.
    Clipping preserves center and both principal-axis poles of sampled axes,
    unlike an even short axis which can erase every long-axis sample.
    """
    radii=np.asarray(radii,np.float64)
    if radii.shape!=(2,) or not np.isfinite(radii).all() or np.any(radii<0) or not np.isfinite(spacing) or spacing<=0 or int(budget)!=budget or budget<1:
        raise ValueError('finite nonnegative radii, positive spacing/integer budget required')
    budget=int(budget)
    desired=np.where(radii<=spacing/2,1,2*np.ceil(radii/spacing)+1)
    pairs=_odd_count_pairs(budget)
    feasible=pairs[np.all(pairs<=desired,axis=1)]
    half_gaps=radii/np.maximum(feasible-1,1)
    scores=np.sum(half_gaps*half_gaps,axis=1)
    counts=feasible[int(np.argmin(scores))]
    coords=[]
    for r,n in zip(radii,counts):
        c=np.zeros(1) if n==1 else np.linspace(-r,r,int(n))
        c[len(c)//2]=0.;coords.append(c)
    u,v=np.meshgrid(*coords,indexing='ij');offsets=np.stack((u.ravel(),v.ravel()),axis=1)
    normalized=np.divide(offsets,radii,out=np.zeros_like(offsets),where=radii>0)
    result=offsets[np.sum(normalized*normalized,axis=1)<=1.+1e-12]
    assert len(result)<=budget
    return result
