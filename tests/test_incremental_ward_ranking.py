"""Exact legacy candidate/order/mutation equivalence, not metric tuning."""
import copy
import numpy as np
import pytest
from gmmapro.representation.incremental_instance_gmm import IncrementalObjectMixture,WeightedSurfaceCell


def legacy_pairs(mixture):
    pairs=[]
    for i,left in enumerate(mixture._components):
        for right in mixture._components[i+1:]:
            d=float(np.sum((left.mean-right.mean)**2))
            w=(left.mass*right.mass/max(left.mass+right.mass,1e-12))*d
            pairs.append((w,min(left.component_id,right.component_id),max(left.component_id,right.component_id)))
    return sorted(pairs)


def mixture(n,seed,*,ties=False):
    rng=np.random.default_rng(seed);m=IncrementalObjectMixture(minimum_cells=2)
    for i in range(n):
        c=m._new_component()
        for j in range(2):
            p=rng.normal(size=3)*10**rng.uniform(-3,6) if not ties else np.array([i%4,j,0.],float)
            w=float(10**rng.uniform(-8,8)) if not ties else 1.
            cell=WeightedSurfaceCell(p,np.eye(3)*.001,w);key=(i,j);c.add(key,cell);m._membership[key]=c.component_id
        m._components.append(c)
    # Test order independent of component IDs or insertion positions.
    rng.shuffle(m._components);return m


@pytest.mark.parametrize('seed',range(8))
@pytest.mark.parametrize('ties',[False,True])
def test_every_candidate_cost_and_tie_are_bit_identical(seed,ties):
    m=mixture(50,seed,ties=ties)
    assert m._ordered_ward_pairs()==legacy_pairs(m)


@pytest.mark.parametrize('shape_weight',[0.,.2])
@pytest.mark.parametrize('boundary_penalty',[0.,2.])
def test_complete_merge_sequence_preserves_members_moments_and_bytes(shape_weight,boundary_penalty):
    fast=mixture(28,4,ties=True);fast.shape_merge_weight=shape_weight
    fast._boundary_crossing_penalty=boundary_penalty
    fast.set_boundary_barriers(np.array([[.5,0.,0.]]),normals_xyz=np.array([[1.,0,0.]]))
    slow=copy.deepcopy(fast)
    slow._ordered_ward_pairs=lambda:legacy_pairs(slow)
    for i in range(20):
        assert fast._merge_once()==slow._merge_once()
        assert fast._membership==slow._membership
        assert fast.records(1,.01).tobytes()==slow.records(1,.01).tobytes()
