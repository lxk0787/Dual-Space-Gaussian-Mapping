import importlib.util
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('val',root/'scripts/validate-navigation-trajectories.py'); val=importlib.util.module_from_spec(spec); spec.loader.exec_module(val)

def test_contact_recheck_rejects_crossing_path():
    path=np.array([[-1.,0.,0.,0.],[1.,0.,0.,0.]])
    ok,reason,minimum,_,n=val._check(path,[1.,0.,0.,0.],[.2,.2,.2],np.array([[0.,0.,0.]]),np.array([np.eye(3)*.01**2]),1.,.1,.1)
    assert not ok and reason=='ellipsoid_collision' and n>2 and minimum<=1.

def test_contact_recheck_accepts_clear_path():
    path=np.array([[-1.,0.,0.,0.],[1.,0.,0.,0.]])
    ok,reason,minimum,_,_=val._check(path,[1.,0.,0.,0.],[.05,.05,.05],np.array([[0.,1.,0.]]),np.array([np.eye(3)*.01**2]),1.,.1,.1)
    assert ok and reason=='certified_by_sampled_contact' and minimum>1.
