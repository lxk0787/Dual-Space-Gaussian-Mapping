import numpy as np
from gmmapro.navigation.certified_free import CertifiedFreeAtlas


def atlas(occupied=2.):
    return CertifiedFreeAtlas(np.array([[occupied,0,0]]),np.array([np.diag([.2,.5,.5])**2]),
        np.zeros((1,3)),np.array([np.eye(3)*9]),np.full(3,-5.),np.full(3,5.),radius=.12)


def test_free_does_not_override_occupied_and_contains_continuous_hull():
    a=atlas();c=a.cells[0]
    assert c.contains([[0,0,0]]).all()
    assert not c.contains([[1.8,0,0]]).any()
    rng=np.random.default_rng(0);p=rng.uniform(-2,2,(10000,3));p=p[c.contains(p)]
    # Support plane guarantees x < leftmost obstacle - robot radius.
    assert np.all(p[:,0]<1.68)
    assert not a.containing_segment([0,0,0],[2,0,0])
    assert a.containing_segment([-.5,0,0],[.5,0,0])


def test_center_in_occupied_rejected_not_silently_carved():
    assert not atlas(0.).cells


def test_grid_entire_box_not_just_center_and_invalidation():
    a=atlas();pts=np.array([[[[1.6,0,0],[0,0,0]]]])
    blocked=np.ones(pts.shape[:-1],bool)
    result=a.clear_certified_voxels(pts,blocked,np.array([.4,.4,.4]))
    assert result.flat[0] and not result.flat[1]
    a.invalidate();assert a.containing_segment([0,0,0],[.1,0,0]) is None


def test_determinism_and_no_semantic_payload():
    a,b=atlas(),atlas()
    assert np.array_equal(a.cells[0].A,b.cells[0].A)
    assert set(vars(a.cells[0]))=={'component_id','center','lower','upper','A','b','obstacle_ids'}


def test_obstacles_outside_box_broadphase_cannot_touch_robot():
    a=atlas(20.); assert len(a.cells[0].obstacle_ids)==0
    assert a.containing_segment([0,0,0],[1,0,0])


def test_batched_shortcuts_have_same_cell_segment_proof():
    a=atlas();path=np.stack([np.linspace(-1,1,20),np.zeros(20),np.zeros(20)],1)
    out=a.shortcut_path(path)
    assert len(out)==2
    assert a.containing_segment(*out) is not None


def test_rotated_support_planes_protect_whole_robot_not_only_center():
    from scipy.spatial.transform import Rotation
    rng=np.random.default_rng(21)
    r=Rotation.from_euler('xyz',[.4,.8,.2]).as_matrix();q=r@np.diag([.3,1.,.4])**2@r.T
    a=CertifiedFreeAtlas(np.array([[2.,0,0]]),np.array([q]),np.zeros((1,3)),
        np.array([np.eye(3)*4]),np.full(3,-5.),np.full(3,5.),proposal_sigma=3.)
    assert a.cells
    p=rng.uniform(-4,4,(2000,3));p=p[a.cells[0].contains(p)]
    d=rng.normal(size=(100,3));d=.12*d/np.linalg.norm(d,axis=1,keepdims=True)
    delta=p[:,None]+d[None]-np.array([2.,0,0])
    assert np.min(np.einsum('pni,ij,pnj->pn',delta,np.linalg.inv(q),delta))>1


def test_sfc_pivot_progress_and_negative_halfspace_side():
    import ast
    from pathlib import Path
    import pytest
    torch=pytest.importorskip('torch')
    from gmmapro.navigation.splatnav_comparison import UPSTREAM,adapt_sfc_polyhedron
    p=UPSTREAM/'SFC/helper_utils.py'
    if not p.exists():pytest.skip('pinned official source not present')
    text=p.read_text();tree=ast.parse(text)
    fun=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='find_polyhedron')
    code=adapt_sfc_polyhedron(ast.get_source_segment(text,fun))
    scope={'torch':torch};exec(code,scope)
    points=torch.tensor([[1.,0,0],[-2.,0,0],[0,3.,0],[0,-3.,0]])
    A,b,_,ids=scope['find_polyhedron'](points,torch.zeros(3),torch.eye(3),torch.ones(3))
    # Every obstacle must be excluded, including negative-dot obstacles.
    assert torch.all(torch.any(A@points.T>=b[:,None]-1e-6,dim=0))
    assert len(ids)==len(set(ids.tolist()))
