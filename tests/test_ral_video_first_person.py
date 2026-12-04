"""Projection tests for the video-only native Gaussian renderer."""
import importlib.util
from pathlib import Path

import numpy as np


spec = importlib.util.spec_from_file_location('first_person', Path(__file__).resolve().parents[1]/
    'papers/ral_video_20261202/scripts/first_person.py')
fp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fp)


def empty_supports():
    return np.empty((0,3)), np.empty((0,3,3)), np.empty(0,np.uint64)


def test_ray_intersection_with_true_support():
    m = np.array([0.,0.,4.])
    A = np.diag([100.,25.,4.])  # radii .1, .2, .5
    near, far, rim, hit = fp.intersections(m,A,np.array([[0.,.1]]),np.array([[0.]]))
    np.testing.assert_allclose([near[0,0],far[0,0]],[3.5,4.5])
    assert hit[0,0] and not hit[0,1]
    np.testing.assert_allclose(rim[0,0],0.)


def test_projection_uses_perspective_ellipsoid_tangent():
    K=np.array([[300.,0.,320.],[0.,300.,200.],[0.,0.,1.]])
    m=np.array([[0.,0.,4.]])
    S=np.array([np.diag([1.,.04,.25])])
    good,bounds=fp.project_bounds(m,S,K,(400,640))
    assert good[0]
    radius_x=300./np.sqrt(16.-.25)
    radius_y=300.*.2/np.sqrt(16.-.25)
    np.testing.assert_array_equal(bounds[0],[np.floor(320-radius_x),np.floor(200-radius_y),
                                              np.ceil(320+radius_x)+1,np.ceil(200+radius_y)+1])


def test_render_observed_depth_visibility():
    K=np.array([[50.,0.,32.],[0.,50.,20.],[0.,0.,1.]])
    support=(np.array([[0.,0.,4.]]),np.array([np.diag([1.,.2,.05])]),np.array([1],np.uint64))
    empty=empty_supports()
    occupied=np.full((40,64),4.,np.float32)
    hidden=np.full_like(occupied,2.)
    unknown=np.zeros_like(occupied)
    _, visible=fp.render(occupied,K,support,empty)
    _, occluded=fp.render(hidden,K,support,empty)
    _, invalid=fp.render(unknown,K,support,empty)
    assert visible['occupied_visible_components']==1
    assert visible['occupied_visible_pixels']>0
    assert occluded['occupied_visible_pixels']==invalid['occupied_visible_pixels']==0
