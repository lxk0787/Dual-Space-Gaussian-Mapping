import numpy as np
import pytest
from gmmapro.navigation.native_evidence import NativeEvidenceField,quadratic_box_bounds
from gmmapro.navigation.capsule_planner import CapsuleChecker,LazyRoadmap,spatial_nodes
from gmmapro.navigation.native_roadmap import VerifiedEllipsoidCells


def row(i,free,mean,cov,weight=100,bounds=None):
    return dict(component_id=i,is_free=free,mean=mean,covariance=cov,mixture_weight=weight,
                bounds_min=[-100]*3 if bounds is None else bounds[0],bounds_max=[100]*3 if bounds is None else bounds[1])


def test_box_bounds_are_bounds_not_approximate_primal_minima():
    rng=np.random.RandomState(12);a=rng.randn(50,3,3);a=a@a.transpose(0,2,1)+np.eye(3)*.01
    d=rng.randn(50,3);b=np.einsum('nij,nj->ni',a,d);c=np.sum(d*b,axis=1)
    for iterations in (0,1,8):
        low,high=quadratic_box_bounds(a,b,c,iterations)
        for _ in range(100):
            u=rng.uniform(-1,1,(50,3));q=np.einsum('ni,nij,nj->n',u,a,u)+2*np.sum(b*u,axis=1)+c
            assert np.all(q>=low-1e-10) and np.all(q<=high+1e-10)


def test_oriented_box_field_support_and_dense_samples():
    rng=np.random.RandomState(4);rows=[]
    for i in range(20):
        m=rng.randn(3);a=rng.randn(3,3)
        rows.append(row(i,i%3!=0,m,a@a.T+.1*np.eye(3),bounds=[m-1,m+1]))
    field=NativeEvidenceField(rows,revision='test')
    for _ in range(10):
        axes=np.linalg.qr(rng.randn(3,3))[0];c=rng.randn(3);half=np.array([.5,.1,.05])
        bound=field.bound_box(c,axes,half)
        for p in c+(rng.uniform(-1,1,(100,3))*half)@axes.T:
            assert field.point(p)['mean']<=bound.occupancy_upper+1e-10


def test_long_capsule_does_not_sweep_roadside_obstacles():
    field=NativeEvidenceField([row(1,True,[0,0,0],np.diag([100,4,4]),weight=10000),
        row(2,False,[0,2,0],np.eye(3)*.1,weight=100)],revision='road')
    check=CapsuleChecker(field)
    assert check([-8,0,0],[8,0,0])
    assert not check([0,-3,0],[0,3,0])
    assert not field.bound_ball([0,0,0],8.1).accepted


def test_free_hints_absence_falls_back_and_unknown_gap_stays_rejected():
    field=NativeEvidenceField([row(1,True,[0,0,0],np.eye(3)*4,10000)],revision='one')
    empty=VerifiedEllipsoidCells([],[],[])
    for cells in (None,empty):assert CapsuleChecker(field,cells=cells)([-1,0,0],[1,0,0])
    disconnected=NativeEvidenceField([row(1,True,[-2,0,0],np.eye(3),bounds=[[-3,-1,-1],[-1,1,1]]),
        row(2,True,[2,0,0],np.eye(3),bounds=[[1,-1,-1],[3,1,1]])],revision='two')
    assert not CapsuleChecker(disconnected)([-2,0,0],[2,0,0])


def test_unknown_components_cannot_disappear_and_revision_must_match():
    field=NativeEvidenceField([row(1,True,[0,0,0],np.eye(3)*4,10000),
        row(2,False,[0,0,0],np.diag([-1,1,1]),bounds=[[-.1]*3,[.1]*3])],revision='one')
    check=CapsuleChecker(field,max_depth=3)
    assert not check([-1,0,0],[1,0,0])
    field.fingerprint='changed'
    with pytest.raises(ValueError):check([-1,0,0],[1,0,0])


def test_shortcuts_never_assume_free_cover_and_are_deterministic():
    nodes=np.array([[0,0,0],[0,2,0],[2,2,0],[2,0,0]])
    field=NativeEvidenceField([row(1,True,[1,1,0],np.eye(3)*4,10000)],revision='open')
    for _ in range(2):
        plan=LazyRoadmap(nodes,CapsuleChecker(field),max_edge=3)
        result=plan.query(0,3)
        assert result['success'] and result['path_length']==pytest.approx(2)
    points,chain=spatial_nodes(nodes[:1],nodes,spacing=.2)
    np.testing.assert_array_equal(points,nodes);assert chain==list(range(4))


def test_explicit_work_budget_is_not_reported_as_collision():
    field=NativeEvidenceField([row(1,True,[0,0,0],np.eye(3)*4,10000)],revision='open')
    planner=LazyRoadmap(np.array([[0,0,0],[1,0,0]]),CapsuleChecker(field))
    result=planner.query(0,1,max_region_checks=0)
    assert not result['success'] and result['status']=='search_budget_exhausted'
    assert planner.query(0,1)['success']


def test_free_hint_certificate_cannot_transfer_to_changed_field():
    from gmmapro.navigation.native_roadmap import native_verified_cells
    field=NativeEvidenceField([row(1,True,[0,0,0],np.eye(3)*4,10000)],revision='a')
    cells,_=native_verified_cells(field,[[0,0,0]])
    assert CapsuleChecker(field,cells=cells)([-.1,0,0],[.1,0,0])
    changed=NativeEvidenceField([row(1,True,[0,0,0],np.eye(3)*4,10000),
        row(2,False,[0,0,0],np.eye(3)*.01,10000)],revision='b')
    with pytest.raises(ValueError):CapsuleChecker(changed,cells=cells)


def test_actual_official_bezier_qp_single_corridor_and_adaptive_width():
    pytest.importorskip('clarabel');pytest.importorskip('cvxpy')
    from pathlib import Path
    from gmmapro.navigation.official_corridor import OfficialBezierRefiner
    upstream=Path('/data/external/navigation_references/splatnav')
    if not upstream.exists():pytest.skip('official pinned checkout unavailable')
    field=NativeEvidenceField([row(1,True,[0,0,0],np.eye(3)*4,10000,
        bounds=[[-3,-.13,-.13],[3,.13,.13]])],revision='narrow')
    refiner=OfficialBezierRefiner(field,upstream=upstream,adaptive_widths=(.01,.003))
    result=refiner.refine([[-1,0,0],[1,0,0]])
    assert result['success'] and result['duplicated_single_corridor']
    assert result['control_hull_residual']<=0 and result['endpoint_error']<1e-3
    assert result['corridors'][0]['width']<.03
    assert result['speed_bound']<=1+1e-9 and result['acceleration_bound']<=1+1e-9


def test_native_failed_factor_is_not_rescued_by_positive_reconstructed_matrix():
    class FakeNative:
        def query_components(self,lo,hi,occupied):
            if occupied:return []
            return [dict(row(1,True,[0,0,0],np.eye(3),10000),
                         covariance_factor=np.eye(3),covariance_factor_valid=False)]
    normal=NativeEvidenceField.from_native(FakeNative(),revision='same')
    checked=NativeEvidenceField.from_native(FakeNative(),revision='same',use_native_factor=True)
    assert normal.bound_ball([0,0,0],.1).accepted
    assert not checked.bound_ball([0,0,0],.1).accepted
    assert normal.fingerprint!=checked.fingerprint


def test_prefilter_rejects_only_center_witnesses_not_certifies_body():
    field=NativeEvidenceField([row(1,True,[0,0,0],np.eye(3)*4,10000,
        bounds=[[-2,-2,-2],[2,2,2]])],revision='a')
    nodes=np.array([[0,0,0],[1,0,0],[10,0,0]])
    planner=LazyRoadmap(nodes,CapsuleChecker(field),prefilter_centers=True)
    assert planner.center_valid.tolist()==[True,True,False]
    assert planner.query(0,1)['success'] and not planner.query(0,2)['success']


def test_recorded_trajectory_never_bypasses_occupied_or_unknown_regions():
    from gmmapro.navigation.capsule_planner import certified_trajectory_seed,shortcut_certified_path
    trajectory=np.array([[-1,0,0],[0,0,0],[1,0,0]])
    free=row(1,True,[0,0,0],np.eye(3)*4,10000)
    field=NativeEvidenceField([free],revision='free');check=CapsuleChecker(field)
    result=certified_trajectory_seed(check,trajectory,trajectory[0],trajectory[-1])
    assert result['success']
    assert shortcut_certified_path(check,result['path'])['path_length']==pytest.approx(2.)
    blocked=NativeEvidenceField([free,row(2,False,[0,0,0],np.eye(3)*.01,10000)],revision='blocked')
    assert not certified_trajectory_seed(CapsuleChecker(blocked),trajectory,trajectory[0],trajectory[-1])['success']


def test_factor_field_matches_actual_native_occupancy_on_plane():
    native=pytest.importorskip('gmmap_cpp')
    config=native.MapConfig();config.width=64;config.height=48
    config.fx=50.;config.fy=50.;config.cx=31.5;config.cy=23.5
    config.num_threads=1;config.minimum_lines=2;config.minimum_pixels=20
    config.min_gaussian_length=.2
    mapper=native.InstanceMap(config)
    mapper.integrate_depth(np.full((48,64),2.,np.float32),np.eye(4,dtype=np.float32))
    snapshots=mapper.query_components(np.full(3,-100,np.float32),np.full(3,100,np.float32),False)
    if not snapshots or 'covariance_factor' not in snapshots[0]:pytest.skip('factor API not built')
    field=NativeEvidenceField.from_native(mapper,revision='plane',use_native_factor=True)
    points=np.array([[x,0,z] for x in (-.2,0,.2) for z in (.5,1.,1.5,2.)],np.float32)
    mean,_=mapper.query_occupancy_batch(points)
    np.testing.assert_allclose([field.point(p)['mean'] for p in points],mean,rtol=1e-4,atol=3e-5)


def test_weighted_search_preserves_edge_validation_and_determinism():
    class Checker:
        checks=0
        work_limit=None
        def __call__(self,a,b):
            # A wall blocks crossings below y=1, including the direct route.
            self.checks+=1
            return not (a[0]*b[0]<0 and min(a[1],b[1])<1)
    nodes=np.array([[-1,0,0],[-1,2,0],[1,2,0],[1,0,0]])
    results=[]
    for weight in (1.,1.5,1.5):
        check=Checker();planner=LazyRoadmap(nodes,check,max_edge=5,heuristic_weight=weight)
        result=planner.query(0,3)
        assert result['success']
        assert all(check(a,b) for a,b in zip(result['path'][:-1],result['path'][1:]))
        results.append(result['path'])
    assert results[1]==results[2]
    for weight in (0.,float('nan'),float('inf')):
        with pytest.raises(ValueError):LazyRoadmap(nodes,Checker(),heuristic_weight=weight)
