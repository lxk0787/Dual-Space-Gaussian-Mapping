import numpy as np
import pytest
from scipy.interpolate import BSpline
from gmmapro.navigation.native_evidence import NativeEvidenceField
from gmmapro.navigation.free_corridor import FreeCorridor,LocalCertificateCache,time_parameterize
from gmmapro.navigation.ellipsoid_constraints import certify_bezier


def row(i,free,mean=(0,0,0),cov=None,weight=10,bounds=None):
    return dict(component_id=i,is_free=free,mean=mean,covariance=np.eye(3) if cov is None else cov,
        mixture_weight=weight,bounds_min=[-5]*3 if bounds is None else bounds[0],
        bounds_max=[5]*3 if bounds is None else bounds[1])


def test_native_normalization_support_and_unknown():
    field=NativeEvidenceField([row(1,True,weight=10),row(2,False,weight=2)],revision='a')
    point=field.point([0,0,0])
    assert point['mean']==pytest.approx(2.25/12.5)
    assert field.point([6,0,0])['mean']==.5
    assert not field.bound_ball([6,0,0],.1).accepted
    assert field.bound_ball([0,0,0],0).occupancy_upper==pytest.approx(point['mean'])


def test_ball_bound_dominates_dense_points_including_partial_support():
    rng=np.random.RandomState(1);rows=[]
    for i in range(25):
        a=rng.randn(3,3);q=a@a.T+.1*np.eye(3);m=rng.randn(3)
        rows.append(row(i,i%3!=0,m,q,weight=rng.uniform(.1,10),bounds=[m-1,m+1]))
    field=NativeEvidenceField(rows,revision='a')
    for radius in (0,.01,.2,1.):
        for center in rng.randn(6,3):
            bound=field.bound_ball(center,radius)
            points=rng.randn(80,3);points/=np.maximum(1,np.linalg.norm(points,axis=1))[:,None]
            assert all(field.point(p)['mean']<=bound.occupancy_upper+1e-12 for p in center+radius*points)


def test_invalid_component_is_unknown_not_silently_removed():
    field=NativeEvidenceField([row(1,True),row(2,False,cov=np.diag([1,1,-1]))],revision='x')
    assert not field.point([0,0,0])['valid']
    assert field.bound_ball([0,0,0],.1).reason=='invalid_native_component'


def test_spatial_candidates_match_brute_force_and_sorted_ids():
    rows=[row(i,True,mean=(i,0,0),bounds=[[i-.1,-1,-1],[i+.1,1,1]]) for i in reversed(range(50))]
    field=NativeEvidenceField(rows,revision='x')
    for x in np.arange(0,50,.45):
        c=np.array([x,.2,0]);r=.8
        delta=np.maximum(np.maximum(field.lo-c,c-field.hi),0)
        np.testing.assert_array_equal(field.candidates(c,r),np.flatnonzero(np.sum(delta**2,axis=1)<=r*r+1e-12))


def test_free_union_control_points_not_sufficient_and_valid_corridor_passes():
    q=np.eye(3)*.01;cp=np.zeros((4,4));cp[:,0]=[-2,-2,2,2]
    kwargs=dict(require_free=True,free_means=[[-2,0,0],[2,0,0]],free_shapes=[np.eye(3)*.5]*2,max_depth=5)
    assert not certify_bezier(cp,[[0,0,0]],[q],[],[],**kwargs).certified
    assert certify_bezier(cp,[[0,0,0]],[q],[],[],require_free=True,
        free_means=[[0,0,0]],free_shapes=[np.diag([9,1,1])]).certified


def test_kinematic_hull_bounds_cover_dense_derivatives():
    rng=np.random.RandomState(3);cp=rng.randn(8,4);knots=np.r_[np.zeros(4),np.arange(1,5),np.full(4,5)]
    out=time_parameterize(knots,cp,speed=1,acceleration=.8,yaw_rate=.7,yaw_acceleration=.4)
    curve=BSpline(knots,cp,3);ts=np.linspace(0,5,10001);scale=5/out['duration_s']
    for derivative,linear,angular in [(1,'speed_upper','yaw_rate_upper'),(2,'acceleration_upper','yaw_acceleration_upper')]:
        d=curve(ts,nu=derivative)*scale**derivative
        assert np.linalg.norm(d[:,:3],axis=1).max()<=out[linear]+1e-10
        assert abs(d[:,3]).max()<=out[angular]+1e-10
    assert out['speed_upper']<=1 and out['acceleration_upper']<=.8
    assert out['yaw_rate_upper']<=.7 and out['yaw_acceleration_upper']<=.4


def test_cache_insertion_fusion_removal_and_revision_fail_closed():
    cache=LocalCertificateCache('0')
    cache.put('near',[-1]*3,[1]*3,True);cache.put('far',[10]*3,[11]*3,True)
    with pytest.raises(ValueError):cache.get('near',revision='1')
    # Newly inserted obstacle has no old component-ID dependency, still invalidates.
    assert cache.update('1',[[[0,0,0],[.1,.1,.1]]])==1
    assert cache.get('near',revision='1') is None
    assert cache.get('far',revision='1') is True
    assert cache.update('2',[[[9]*3,[12]*3],[[20]*3,[21]*3]])==1
    cache.put('x',[0]*3,[1]*3,True)
    assert cache.update('3')==1


def test_corridor_integrated_spline_and_kinematic_limits():
    from gmmapro.navigation.pose_spline import refine_pose_spline
    cp=np.zeros((5,4));cp[:,0]=np.linspace(-1,1,5)
    corridor=FreeCorridor([[0,0,0]],[np.diag([4,1,1])],contract='bounded_free_cells',revision='test')
    result=refine_pose_spline(cp,[[0,0,0]],[np.eye(3)*.01],[],[],geometry_contract='bounded_solids',
        height=0,outer_iterations=1,num_samples=7,free_corridor=corridor,
        motion_limits=dict(speed=1,acceleration=1,yaw_rate=1,yaw_acceleration=1))
    assert result.accepted and result.diagnostics['known_free_checked']
    assert result.diagnostics['kinematic_limits_checked'] and not result.diagnostics['dynamics_checked']


def test_native_ellipsoid_and_continuous_curve_certificates_fail_on_hidden_obstacle():
    from gmmapro.navigation.native_evidence import certify_native_bezier
    free=row(1,True,cov=np.eye(3)*4,weight=100)
    field=NativeEvidenceField([free],revision='a')
    assert field.certify_ellipsoid([0,0,0],np.diag([1,.01,.01]))['certified']
    cp=np.zeros((4,4));cp[:,0]=np.linspace(-1,1,4);q=np.eye(3)*.01
    assert certify_native_bezier(field,cp,[[0,0,0]],[q])['certified']
    blocked=NativeEvidenceField([free,row(2,False,cov=np.eye(3)*.01,weight=100)],revision='b')
    assert not blocked.certify_ellipsoid([0,0,0],np.eye(3),max_depth=5)['certified']
    assert not certify_native_bezier(blocked,cp,[[0,0,0]],[q],max_depth=5)['certified']


def test_field_roadmap_and_cell_ablation_same_clear_fixture():
    from gmmapro.navigation.native_roadmap import build_roadmap,query_roadmap,cover_segment_by_balls
    field=NativeEvidenceField([row(1,True,cov=np.eye(3)*4,weight=100)],revision='a')
    nodes=np.zeros((7,3));nodes[:,0]=np.linspace(-1,1,7)
    for use_cells in (False,True):
        graph,stats,cells=build_roadmap(field,nodes,use_cells=use_cells)
        result=query_roadmap(graph,nodes,0,6)
        assert result['success'] and result['path_length']==pytest.approx(2)
    assert not cover_segment_by_balls([-2,0,0],[2,0,0],[[-2,0,0],[2,0,0]],[.5,.5])


def test_orientation_graph_rejects_disconnected_free_regions():
    from gmmapro.navigation.orientation_corridor import orientation_corridor_seed
    corridor=FreeCorridor([[-2,0,0],[2,0,0]],[np.eye(3)*.5]*2,contract='bounded_free_cells',revision='test')
    out=orientation_corridor_seed([-2,0,0,0],[2,0,0,0],corridor,[[0,0,0]],[np.eye(3)*.01],[],[],yaw_slices=3,max_depth=3)
    assert not out['success']


def test_verified_native_cells_keep_anisotropy_and_cover_no_unknown_gap():
    from gmmapro.navigation.native_roadmap import native_verified_cells,VerifiedEllipsoidCells
    field=NativeEvidenceField([row(1,True,cov=np.diag([4,1,1]),weight=1000)],revision='x')
    cells,records=native_verified_cells(field,[[0,0,0]])
    assert len(cells.means)==1 and records[0]['accepted']
    assert cells.shapes[0,0,0]/cells.shapes[0,1,1]==4
    assert cells.covers([-.5,0,0],[.5,0,0],.1)
    split=VerifiedEllipsoidCells([[-2,0,0],[2,0,0]],[np.eye(3)*.25]*2,[1,2])
    assert not split.covers([-2,0,0],[2,0,0],.1)


def test_quadratic_ball_dual_bounds_and_anisotropic_false_positive():
    from gmmapro.navigation.native_evidence import quadratic_ball_dual_bounds
    rng=np.random.RandomState(19);d=rng.randn(100,3);a=np.exp(rng.uniform(-4,12,(100,3)));radius=.2
    lo,hi=quadratic_ball_dual_bounds(d,a,radius)
    for _ in range(100):
        u=rng.randn(100,3);u*=radius/np.maximum(1,np.linalg.norm(u,axis=1))[:,None]
        actual=np.sum(a*(d+u)**2,axis=1)
        assert np.all(actual>=lo-1e-8) and np.all(actual<=hi+1e-8)
    # A very thin Gaussian far away tangentially: min-eigenvalue triangle gives
    # zero lower bound, but the dual correctly excludes its high-density region.
    lo,hi=quadratic_ball_dual_bounds([[20,0,0]],[[1,1e8,1]],.1)
    assert lo[0]>390


def test_tight_native_bounds_dominate_samples_and_do_not_change_point_readout():
    rows=[row(1,True,cov=np.eye(3)*4,weight=1000),row(2,False,mean=(20,0,0),cov=np.diag([1,1e-8,1]),bounds=[[-30]*3,[30]*3])]
    loose=NativeEvidenceField(rows,revision='x');tight=NativeEvidenceField(rows,revision='x',tight_bounds=True)
    assert tight.point([0,0,0])==loose.point([0,0,0])
    assert not loose.bound_ball([0,0,0],.1).accepted
    assert tight.bound_ball([0,0,0],.1).accepted
