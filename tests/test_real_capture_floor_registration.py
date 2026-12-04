import numpy as np
import pytest
from gmmapro.real_capture.floor_registration import FloorReference,solve_height_graph


def reference(stairs=True):
    points=[];views=[];heldout=[]
    for x in range(12):
        for y in range(8):
            height=.2 if stairs and x>=6 else 0.
            for view in range(5):
                for dx in [.03,.06,.09]:
                    points.append([x*.15+dx,y*.15+.04,height]);views.append(view);heldout.append(view==4)
    return np.array(points),np.array(views),np.array(heldout)


def test_repeated_floor_correction_preserves_a_measured_stair():
    p,v,h=reference();ref=FloorReference(p,v,h)
    delta,record=ref.correction(p+[0,0,.55])
    assert record['accepted'] and delta==pytest.approx(-.55)
    height,_=ref.heights([[.03,.04,0],[1.03,.04,0]])
    np.testing.assert_allclose(height,[0,.2])
    again=FloorReference(p,v,h);d2,r2=again.correction(p+[0,0,.55])
    assert delta==d2 and record==r2


def test_ambiguous_multiple_floors_are_not_averaged_into_support():
    p,v,h=reference(False);ref=FloorReference(np.r_[p,p+[0,0,1]],np.r_[v,v+10],np.r_[h,h])
    assert not ref.cells and ref.rejected>0
    _,record=ref.correction(p);assert not record['accepted']


def test_height_graph_keeps_xy_out_of_model_and_retains_real_height_difference():
    original=np.array([0.,.2,.7,.9]);edges=[(0,1,.2,.02),(1,2,.5,.04),(2,3,.2,.02)]
    solved,info=solve_height_graph(original,edges,[(2,0.,.005),(3,.2,.005)],[True,True,False,False])
    np.testing.assert_array_equal(solved[:2],original[:2]);assert abs(solved[2])<.01 and abs(solved[3]-.2)<.01
    assert solved[3]-solved[2]==pytest.approx(.2,abs=.005)
    assert info['only_vertical_variables'] and not info['constant_height_assumption']
    with pytest.raises(ValueError):solve_height_graph(original,edges,[],[False]*4)
