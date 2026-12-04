import numpy as np
import pytest
from gmmapro.navigation.pose_seed_cache import PairedPoseSeedCache


class Seed:
    def __init__(self,fail=False):self.calls=0;self.fail=fail
    def create_path(self,a,b):
        self.calls+=1
        if self.fail:raise TimeoutError('budget')
        return np.array([a,b])


@pytest.mark.parametrize('failure',[False,True])
def test_paired_replay_preserves_failure_and_charges_original_time(tmp_path,failure):
    raw=Seed(failure);c=PairedPoseSeedCache(raw,tmp_path,{'geometry':'a','budget':15})
    a=np.zeros(7);b=np.ones(7)
    for hit in [False,True]:
        if failure:
            with pytest.raises(TimeoutError,match='budget'):c.create_path(a,b)
        else:assert np.array_equal(c.create_path(a,b),[a,b])
        assert c.accounting['cache_hit']==hit and c.accounting['charged_compute_s']>=0
    assert raw.calls==1
    changed=PairedPoseSeedCache(raw,tmp_path,{'geometry':'b','budget':15})
    if failure:
        with pytest.raises(TimeoutError):changed.create_path(a,b)
    else:changed.create_path(a,b)
    assert raw.calls==2 and not changed.accounting['cache_hit']
