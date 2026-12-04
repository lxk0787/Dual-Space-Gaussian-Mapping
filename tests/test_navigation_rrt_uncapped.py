import numpy as np
import pytest
from gmmapro.navigation import se3_planner as mod
from gmmapro.navigation.ground_benchmark import FlatGroundDomain
from gmmapro.navigation.se3_body import EllipsoidBody


class WallCollision:
    body = EllipsoidBody([.1]*3)

    def __call__(self,a,b):
        if min(a[0],b[0]) <= 0 <= max(a[0],b[0]):
            t = -a[0]/(b[0]-a[0]) if a[0]!=b[0] else 0.
            if abs(a[1]+t*(b[1]-a[1])) <= .6:
                return False
        return True


def inputs():
    return (np.array([-1.,0.,.55,0,0,0,1]), np.array([1.,0.,.55,0,0,0,1]),
            WallCollision(), FlatGroundDomain(WallCollision.body,[-2,-2,0],[2,2,2]))


def test_uncapped_deterministic_and_first_solution_preserved(monkeypatch):
    a,b,c,d = inputs(); calls=[]
    # Arbitrarily large elapsed wall clock must not impose a hidden deadline.
    clock=iter(range(0,100000000,1000))
    monkeypatch.setattr(mod.time,'perf_counter',lambda: next(clock))
    p,info=mod.plan_se3(a,b,c,d,seed=3,timeout=None,max_iterations=None,rotate=False,
                       on_first_solution=lambda path,meta:calls.append((path,meta)))
    assert len(calls)==1 and info['first_solution_s']>=1000
    assert not info['shortcut_timed_out']
    assert all(c(x,y) for x,y in zip(p[:-1],p[1:]))
    np.testing.assert_array_equal(p[0],a);np.testing.assert_array_equal(p[-1],b)
    assert len(calls[0][0])>=len(p)
    np.testing.assert_array_equal(p,mod.plan_se3(a,b,c,d,seed=3,timeout=None,max_iterations=None,rotate=False)[0])


def test_shortcut_expiry_never_discards_certified_path(monkeypatch):
    a,b,c,d=inputs(); clock=[0.]; captured=[]
    monkeypatch.setattr(mod.time,'perf_counter',lambda: clock[0])
    def first(path,meta):
        captured.append(path);clock[0]=2.
    path,info=mod.plan_se3(a,b,c,d,seed=3,timeout=1.,rotate=False,on_first_solution=first)
    assert info['shortcut_timed_out'] and info['first_solution_s']==0.
    np.testing.assert_array_equal(path,captured[0])
    assert all(c(x,y) for x,y in zip(path[:-1],path[1:]))


def test_search_expiry_and_iteration_limit_still_explicit(monkeypatch):
    a,b,c,d=inputs(); counter=iter([0.,2.])
    monkeypatch.setattr(mod.time,'perf_counter',lambda:next(counter))
    with pytest.raises(TimeoutError,match='time budget'):
        mod.plan_se3(a,b,c,d,timeout=1.)
    monkeypatch.setattr(mod.time,'perf_counter',lambda:0.)
    with pytest.raises(TimeoutError,match='iteration budget'):
        mod.plan_se3(a,b,c,d,timeout=None,max_iterations=0)
    with pytest.raises(ValueError):mod.plan_se3(a,b,c,d,timeout=float('inf'))
    with pytest.raises(ValueError):mod.plan_se3(a,b,c,d,max_iterations=-1)
