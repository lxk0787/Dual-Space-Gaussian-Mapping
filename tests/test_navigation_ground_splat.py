import numpy as np
import pytest
from gmmapro.navigation.ground_benchmark import FlatGroundDomain,HEIGHT,RADIUS,catalog,construct
from gmmapro.navigation.se3_body import EllipsoidBody,SE3Collision
from gmmapro.navigation.ground_splat_free import GroundFreeAtlas,ground_slice

def atlas(obstacle=3.):
    return GroundFreeAtlas(np.array([[obstacle,0,.55]]),np.array([np.eye(3)*.2**2]),
        np.array([[0,0,.7]]),np.array([np.diag([4.,1.,.25])]),np.array([4]),[-5,-5,0],[5,5,3])

def test_native_slice_satisfies_original_ellipsoid():
    from scipy.spatial.transform import Rotation
    r=Rotation.from_euler('xyz',[.3,.5,.8]).as_matrix();q=r@np.diag([2.,.4,.8])@r.T;m=np.array([1.,2.,.9])
    c,s=ground_slice(m,q,.55);w,v=np.linalg.eigh(s);angles=np.linspace(0,2*np.pi,300)
    points=np.c_[c+(np.c_[np.cos(angles),np.sin(angles)]*np.sqrt(w))@v.T,np.full(300,.55)]
    d=points-m;np.testing.assert_allclose(np.einsum('ni,ij,nj->n',d,np.linalg.inv(q*9),d),1,atol=1e-10)

def test_ground_cell_does_not_override_occupied():
    assert atlas(0.).cells==[]
    a=atlas();assert a.cells
    assert a.containing_segment([-1,0,.55],[1,0,.55]) is not None
    assert a.containing_segment([-1,0,.55],[3,0,.55]) is None
    assert a.containing_segment([-1,0,.55],[1,0,1.55]) is None
    rng=np.random.default_rng(7);p=np.c_[rng.uniform(-4,4,(1000,2)),np.full(1000,.55)]
    p=p[a.cells[0].contains(p)];collision=SE3Collision(EllipsoidBody([.23]*3),np.array([[3,0,.55]]),np.array([np.eye(3)*.2**2]))
    assert all(collision(np.r_[x,[0,0,0,1]]) for x in p)

def test_grid_clear_only_ground_slice_and_whole_xy_cell():
    a=atlas();x,y,z=np.meshgrid(np.arange(-1,1,.1)+.05,np.arange(-1,1,.1)+.05,[.45,.55,.65],indexing='ij');centers=np.stack([x,y,z],axis=-1)
    result=a.clear_ground_grid(centers,np.ones(x.shape,bool),[.1,.1,.1]);assert np.any(~result[:,:,1])
    assert result[:,:,0].all() and result[:,:,2].all()

def test_ground_domain_rejects_vertical_flight_and_spline_humps():
    d=FlatGroundDomain(EllipsoidBody([RADIUS]*3),[0,0,0],[16,10,3])
    assert d([1,1,HEIGHT,0,0,0,1]);assert not d([1,1,2,0,0,0,1])
    cp=np.zeros((7,6));cp[:,:3]=[1,1,HEIGHT];assert d.control_hull_supported(cp)
    cp[3,2]=1.;assert not d.control_hull_supported(cp)

def test_no_elevated_apertures_and_real_cylinder_assets():
    specs=catalog();assert len(specs)==30 and sum(bool(s.get('stair_kind')) for s in specs)==3
    for s in specs:
        if s.get('stair_kind'):continue
        assert s['length']>=16 and 'window' not in s['family']
    s=next(s for s in specs if s['family']=='pillar_gates');tri,lo,hi,meta=construct(s)
    assert len(tri)>300 and any(p['shape']=='cylinder' for p in meta['parts'])

def test_official_adapter_enforces_ground_and_reuses_native_corridor():
    torch=pytest.importorskip('torch')
    from types import SimpleNamespace
    from gmmapro.navigation.ground_splat_free import install_ground_adapter
    xs=torch.tensor([-.05,.05]);zs=torch.tensor([.45,.55,.65]);x,y,z=torch.meshgrid(xs,xs,zs,indexing='ij')
    grid=torch.stack([x,y,z],-1)
    class Voxel:
        def __init__(self):
            self.grid_centers=grid;self.non_navigable_grid=torch.zeros(x.shape,dtype=torch.bool);self.cell_sizes=torch.tensor([.1,.1,.1]);self.device=torch.device('cpu')
        def get_indices(self,p):return torch.tensor([int(p[0]>0),int(p[1]>0),1 if abs(float(p[2])-.55)<.01 else 2])
        def create_path(self,a,b):return np.stack([a.numpy(),b.numpy()])
    class Plan:
        def __init__(self):
            self.gsplat_voxel=Voxel();self.collision_set=SimpleNamespace(compute_set_one_step=lambda s:dict(path=s));self.spline_planner=SimpleNamespace(optimize_b_spline=lambda p,a,b:len(p))
            self.original_calls=0
        def get_polytope_from_outputs(self,data):self.original_calls+=1;return torch.cat([torch.eye(3),-torch.eye(3)]),torch.ones(6)*3
    domain=FlatGroundDomain(EllipsoidBody([.23]*3),[-5,-5,0],[5,5,3]);p=Plan();state=install_ground_adapter(p,domain,atlas(),clear_grid=False)
    a=torch.tensor([-.05,-.05,.55]);b=torch.tensor([.05,.05,.55]);path=p.gsplat_voxel.create_path(a,b)
    data=p.collision_set.compute_set_one_step(torch.tensor(path));A,B=p.get_polytope_from_outputs(data)
    assert A.dtype==torch.tensor(path).dtype
    assert state['corridor_hits']==1 and p.original_calls==0
    assert torch.any(A@torch.tensor([0.,0.,.8],dtype=A.dtype)>B)
    assert p.spline_planner.optimize_b_spline([(A,B)],a,b)==2
    with pytest.raises(ValueError):p.gsplat_voxel.create_path(torch.tensor([0.,0.,.65]),b)

def test_support_seam_solver_precision_is_not_a_flight_allowance():
    from gmmapro.navigation.ground_benchmark import GroundStairDomain
    regions=[dict(lower=[0,0,.42],upper=[1,2,.70]),dict(lower=[1,0,.58],upper=[2,2,.86])]
    d=GroundStairDomain(EllipsoidBody([.23]*3),[0,0,0],[3,3,3],regions)
    cp=np.tile([1.+2e-7,1,.50,0,0,0],(7,1));assert d.control_hull_supported(cp)
    assert d(np.r_[cp[0,:3],[0,0,0,1]])
    cp[:,0]=1.001;assert not d.control_hull_supported(cp)
