import runpy
from pathlib import Path
import numpy as np
import pytest
from gmmapro.navigation.native_evidence import NativeEvidenceField
from gmmapro.navigation.full_field_sphere import FieldSphereCollision,certify_capsule,make_domain,native_cells,field_corridors
from gmmapro.navigation.native_roadmap import VerifiedEllipsoidCells

def field(occupied=False):
    rows=[dict(component_id=1,is_free=True,mean=[0,0,0],covariance=(np.eye(3)*4).tolist(),
               mixture_weight=1e6,bounds_min=[-5]*3,bounds_max=[5]*3)]
    if occupied:rows.append(dict(component_id=2,is_free=False,mean=[0,0,0],covariance=(np.eye(3)*.01).tolist(),
               mixture_weight=1e7,bounds_min=[-.5]*3,bounds_max=[.5]*3))
    return NativeEvidenceField(rows,revision='test',tight_bounds=True)

def test_capsule_continuous_clear_and_midpoint_obstacle():
    assert certify_capsule(field(),[-1,0,0],[1,0,0],.23)['certified']
    assert not certify_capsule(field(True),[-1,0,0],[1,0,0],.23)['certified']

def test_unknown_and_invalid_radius_fail():
    assert not certify_capsule(field(),[7,0,0],[8,0,0],.23)['certified']
    with pytest.raises(ValueError):certify_capsule(field(),[0,0,0],[1,0,0],0)

def test_cells_same_field_and_stale_rejection():
    f=field();cells,stats=native_cells(f,radius=.23,cap=1)
    assert set(cells.component_ids)<=set(f.ids[f.free])
    plain=FieldSphereCollision(f,.23);cached=FieldSphereCollision(f,.23,cells)
    for x in [-1,0,1]:assert plain([x,0,0],[x+.2,0,0])==cached([x,0,0],[x+.2,0,0])
    cells.field_fingerprint='stale'
    with pytest.raises(ValueError):FieldSphereCollision(f,.23,cells)

def test_sphere_domain_and_spline():
    domain=make_domain(.23,dict(bounds=dict(lo=[-2]*3,hi=[2]*3)))
    np.testing.assert_allclose(domain.body.axes,[.23]*3)
    assert not domain([1.9,0,0,0,0,0,1])
    spans=np.zeros((1,7,6));spans[0,:,0]=np.linspace(-1,1,7)
    assert FieldSphereCollision(field(),.23).certify_spans(spans)['valid']

def test_corridors_include_seed_and_erode_body_once():
    domain=make_domain(.23,dict(bounds=dict(lo=[-2]*3,hi=[2]*3)))
    path=np.array([[-1,0,0,0,0,0,1],[1,.3,0,0,0,0,1]])
    corridors,stats=field_corridors(path,FieldSphereCollision(field(),.23),domain)
    assert len(corridors)==1
    A,b=corridors[0]
    assert np.all(A@path[:,:3].T<=b[:,None]+1e-12)
    # Each center box is only .015 m wide off-axis; the robot is not shrunk.
    assert np.all(A@np.array([0,1,0])>b)==False
    assert np.any(A@np.array([0,1,0])>b)

def test_capsule_certificate_includes_swept_ball_not_only_centerline():
    f=field(True)
    # Clear centerline at y=.4 but sphere intersects occupied support.
    assert not certify_capsule(f,[-1,.4,0],[1,.4,0],.35)['certified']

def test_complete_sphere_assets_physically_feasible(tmp_path):
    module=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/prepare-sphere023-assets.py'))
    module['prepare'](tmp_path)
    assert len(list((tmp_path/'inputs').glob('*/manifest.json')))==30
    import json
    for p in (tmp_path/'inputs').glob('*/tasks.json'):
        data=json.loads(p.read_text());assert data['body_axes']==[.23]*3 and len(data['tasks'])==10
        assert all('reference_witness' not in t for t in data['tasks'])
