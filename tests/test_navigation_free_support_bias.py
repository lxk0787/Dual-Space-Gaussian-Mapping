import numpy as np
import pytest
from gmmapro.navigation.free_support_bias import FreeSupportBias


def test_proposal_cost_admissible_and_anisotropic():
    s=FreeSupportBias([[0,0,0]],[np.diag([4,.01,.01])])
    assert s.contains([1,0,0]) and not s.contains([0,1,0])
    assert s.cost([-1,0,0],[1,0,0])==1
    assert s.cost([-1,1,0],[1,1,0])==2
    assert s.contains([1,0,0])


def test_invalid_support_rejected():
    with pytest.raises(ValueError):FreeSupportBias([[0,0,0]],[np.diag([1,-1,1])])
