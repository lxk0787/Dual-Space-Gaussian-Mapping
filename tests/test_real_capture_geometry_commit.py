import numpy as np
import pytest
from gmmapro.real_capture.geometry_commit import GeometryCommitGuard,body_probes


class Native:
    def __init__(self,mean):self.mean=mean;self.components=[1,2,3]
    def query_occupancy_batch(self,p):return np.full(len(p),self.mean),np.zeros(len(p))


def test_inconsistent_revision_is_quarantined_without_deleting_an_obstacle():
    guard=GeometryCommitGuard(anchor_limit=64,minimum_conflicts=2)
    points=np.arange(30,dtype=float).reshape(10,3);native=Native(.01)
    assert guard.consider(native,128,points)['accepted']
    native.mean=.9;before=guard.anchors.copy();row=guard.consider(native,256,points+100)
    assert not row['accepted'] and guard.committed_frame==128
    np.testing.assert_array_equal(guard.anchors,before);assert native.components==[1,2,3]
    native.mean=.01;assert guard.consider(native,384,points+100)['accepted']
    assert guard.committed_frame==384 and not row['safety_certificate']


def test_guard_sampling_and_budget_are_deterministic_and_not_ground_truth():
    centers=np.arange(300,dtype=float).reshape(-1,3)
    a,b=GeometryCommitGuard(anchor_limit=32),GeometryCommitGuard(anchor_limit=32)
    probes=body_probes(centers)
    assert probes.shape==(len(centers)*65,3)
    assert np.linalg.norm(probes[:65]-centers[0],axis=1).max()<=.19001
    for g in [a,b]:g.consider(Native(.01),128,probes)
    np.testing.assert_array_equal(a.anchors,b.anchors);assert len(a.anchors)==32
    with pytest.raises(ValueError):a.consider(Native(.01),256,[[np.nan,0,0]])


def test_unknown_first_revision_is_not_committed_without_free_evidence():
    guard=GeometryCommitGuard(anchor_limit=32,minimum_conflicts=2)
    assert not guard.consider(Native(.5),128,np.zeros((10,3)))['accepted']
    assert guard.committed_frame is None
    assert guard.consider(Native(.01),256,np.array([[0.,0,0],[1.,0,0]]))['accepted']
    assert not guard.consider(Native(.99),384,np.zeros((10,3)))['accepted']
