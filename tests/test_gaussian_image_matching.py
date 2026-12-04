import numpy as np
import pytest
from scipy.spatial import cKDTree
from gmmapro.core.gaussian_projection import bhattacharyya_2d
from gmmapro.core.gaussian_image_matching import image_gaussian_matches


@pytest.mark.parametrize('n',[40,140])
def test_batched_matches_scalar_random_anisotropy_and_ties(n):
    rng=np.random.default_rng(7)
    means=rng.normal(size=(n,2));other=rng.normal(size=(120,2))
    a=rng.normal(size=(n,2,2));cov=a@a.transpose(0,2,1)+np.eye(2)*.05
    a=rng.normal(size=(120,2,2));old=a@a.transpose(0,2,1)+np.eye(2)*.05
    # Duplicate distributions: the smaller stable uint64 ID, not row order,
    # breaks ties even when IDs cannot be represented exactly as float64.
    other[1]=other[0];old[1]=old[0]
    e=rng.integers(1,4,n);oe=rng.integers(1,4,120);oe[1]=oe[0]
    ids=np.arange(120,dtype=np.uint64)+np.uint64(2**63);ids[0],ids[1]=ids[1],ids[0]
    best,bc,counts=image_gaussian_matches(means,cov,e,other,old,oe,ids)
    tree=cKDTree(other)
    for i in range(len(means)):
        radius=3*np.sqrt(np.linalg.eigvalsh(cov[i])[-1])+3*np.sqrt(np.linalg.eigvalsh(old)[:,-1]).max()
        candidate=[j for j in sorted(tree.query_ball_point(means[i],radius)) if oe[j]==e[i]]
        assert counts[i]==len(candidate)
        scores=bhattacharyya_2d(means[i],cov[i],other[candidate],old[candidate])
        k=min(range(len(candidate)),key=lambda j:(-scores[j],ids[candidate[j]],candidate[j]))
        assert best[i]==candidate[k]
        assert bc[i]==scores[k]


def test_empty_disjoint_entities_and_invalid_covariance():
    args=(np.zeros((1,2)),np.eye(2)[None],[1],np.zeros((1,2)),np.eye(2)[None],[2],[99])
    best,bc,n=image_gaussian_matches(*args)
    assert best.tolist()==[-1] and bc.tolist()==[0] and n.tolist()==[0]
    args=list(args);args[1]=-np.eye(2)[None]
    with pytest.raises(ValueError,match='SPD'):image_gaussian_matches(*args)
    out=image_gaussian_matches(np.empty((0,2)),np.empty((0,2,2)),[],np.empty((0,2)),np.empty((0,2,2)),[],[])
    assert all(len(a)==0 for a in out)
