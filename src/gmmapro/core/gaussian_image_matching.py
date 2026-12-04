"""Batch image Gaussian matching without semantic or 3-D distance gates."""
import numpy as np
from scipy.spatial import cKDTree


def image_gaussian_matches(means, covariances, entities, past_means, past_covariances,
                           past_entities, past_ids, *, tree=None):
    means, cov = np.asarray(means,float), np.asarray(covariances,float)
    other, old_cov = np.asarray(past_means,float), np.asarray(past_covariances,float)
    entities, old_entities = np.asarray(entities,np.int64), np.asarray(past_entities,np.int64)
    ids = np.asarray(past_ids,np.uint64)
    n,m=len(means),len(other)
    if (means.shape!=(n,2) or cov.shape!=(n,2,2) or other.shape!=(m,2) or old_cov.shape!=(m,2,2)
            or entities.shape!=(n,) or old_entities.shape!=(m,) or ids.shape!=(m,)):
        raise ValueError('aligned image Gaussian arrays required')
    best=np.full(n,-1,np.int64);coefficient=np.zeros(n);counts=np.zeros(n,np.int64)
    for c in (cov,old_cov):
        if (not np.isfinite(c).all() or not np.allclose(c,c.transpose(0,2,1))
                or np.any(np.linalg.eigvalsh(c)<=0)):
            raise ValueError('SPD image covariance required')
    if not np.isfinite(means).all() or not np.isfinite(other).all():
        raise ValueError('finite image means required')
    if not n or not m:return best,coefficient,counts
    tree=cKDTree(other) if tree is None else tree
    # Bound temporary candidate matrices. The online history has <=512 past
    # patches, so a block has at most 64*512 edges even for giant projections.
    if n>64:
        for start in range(0,n,64):
            stop=min(n,start+64)
            b,v,c=image_gaussian_matches(means[start:stop],cov[start:stop],entities[start:stop],
                other,old_cov,old_entities,ids,tree=tree)
            best[start:stop],coefficient[start:stop],counts[start:stop]=b,v,c
        return best,coefficient,counts
    radii=3*np.sqrt(np.linalg.eigvalsh(cov)[:,-1])+3*np.sqrt(np.linalg.eigvalsh(old_cov)[:,-1]).max()
    candidates=tree.query_ball_point(means,radii)
    owner=[];target=[]
    for row,c in enumerate(candidates):
        selected=np.asarray(sorted(c),np.int64)
        selected=selected[old_entities[selected]==entities[row]]
        counts[row]=len(selected)
        owner.extend([row]*len(selected));target.extend(selected)
    if not target:return best,coefficient,counts
    owner,target=np.asarray(owner,np.int64),np.asarray(target,np.int64)
    a,b=cov[owner],old_cov[target];average=(a+b)*.5;delta=other[target]-means[owner]
    # Same operation order as the scalar reference, across all candidate edges.
    _,da=np.linalg.slogdet(a);_,db=np.linalg.slogdet(b);_,dm=np.linalg.slogdet(average)
    distance=np.einsum('ni,nij,nj->n',delta,np.linalg.inv(average),delta)
    bc=np.exp(np.minimum(0.,-.125*distance+.25*(da+db)-.5*dm))
    order=np.lexsort((target,ids[target],-bc,owner))
    first=np.r_[True,owner[order][1:]!=owner[order][:-1]]
    winners=order[first]
    best[owner[winners]]=target[winners];coefficient[owner[winners]]=bc[winners]
    return best,coefficient,counts
