import numpy as np
import pytest
from gmmapro.navigation.trajectory_metrics import curve_metrics,clearance_samples


def test_straight_curve_and_exact_normalized_derivatives():
    cp=np.zeros((1,7,6));cp[0,:,0]=np.linspace(0,4,7);cp[0,:,2]=.55
    r=curve_metrics(cp);assert r['arc_length_m']==pytest.approx(4)
    assert r['normalized_velocity_energy']==pytest.approx(16)
    assert r['normalized_acceleration_energy']<1e-20 and r['normalized_jerk_energy']<1e-20
    assert r['kinematic_retime_s']==pytest.approx(4)
    pts,gap=clearance_samples(cp);assert gap<=.02000001
    assert np.max(np.diff(pts[:,0]))<=2*gap+1e-12


def test_same_curve_split_keeps_normalized_energies_and_length():
    from gmmapro.navigation.pose_spline_contract import split_controls
    rng=np.random.default_rng(55);cp=rng.normal(size=(7,6));a,b=split_controls(cp)
    x=curve_metrics([cp]);y=curve_metrics([a,b])
    assert x['arc_length_m']==pytest.approx(y['arc_length_m'],rel=1e-5)
    assert x['normalized_jerk_energy']==pytest.approx(y['normalized_jerk_energy'],rel=1e-12)


def test_polyline_does_not_claim_zero_acceleration():
    r=curve_metrics(path=[[0,0,0],[1,0,0],[1,1,0]])
    assert r['arc_length_m']==2 and r['normalized_jerk_energy'] is None
