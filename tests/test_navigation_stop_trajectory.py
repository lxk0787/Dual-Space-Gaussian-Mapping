import numpy as np
import pytest
from gmmapro.navigation.stop_trajectory import parameterize_polyline


def test_stop_curve_stays_on_segments_and_obeys_derivative_limits():
    p=np.array([[0,0,0],[2,0,0],[2,3,1],[2,3,1]],float)
    r=parameterize_polyline(p,max_speed=.7,max_acceleration=.4)
    assert r['speed_bound']<=.7 and r['acceleration_bound']<=.4
    for a,b,cp,t in zip(p[:-1],p[1:],r['coefficients'],r['segment_time_s']):
        cp=np.array(cp);np.testing.assert_array_equal(cp[:,:3],np.repeat(a[:,None],3,axis=1))
        np.testing.assert_array_equal(cp[:,3:],np.repeat(b[:,None],3,axis=1))
        u=np.linspace(0,1,10001);q=10*u**3-15*u**4+6*u**5
        assert q.min()>=-1e-12 and q.max()<=1+1e-12
        v=np.linalg.norm(b-a)*(30*u**2-60*u**3+30*u**4)/t
        acc=np.linalg.norm(b-a)*(60*u-180*u**2+120*u**3)/t**2
        assert abs(v).max()<=.7 and abs(acc).max()<=.4
        assert v[0]==v[-1]==acc[0]==acc[-1]==0
    assert not r['official_optimizer'] and r['requires_certified_input']


@pytest.mark.parametrize('limit',[0,-1,float('nan'),float('inf')])
def test_invalid_limits_rejected(limit):
    with pytest.raises(ValueError):parameterize_polyline([[0,0,0],[1,0,0]],max_speed=limit)
