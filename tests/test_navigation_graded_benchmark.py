import numpy as np
from collections import Counter
from gmmapro.navigation.narrow_benchmark import specs,construct,reference_tasks,valid_centers,AXES
from gmmapro.navigation.se3_body import EllipsoidBody
from gmmapro.navigation.se3_planner import SE3MeshValidator
from gmmapro.navigation.pose_spline_contract import WorkspacePoseDomain


def test_thirty_preregistered_metric_scenes():
    catalog=specs()
    assert len(catalog)==len({s['scene'] for s in catalog})==30
    assert Counter(s['difficulty'] for s in catalog)==dict(easy=10,medium=10,hard=10)
    assert all(n==3 for n in Counter(s['family'] for s in catalog).values())
    for family in {s['family'] for s in catalog}:
        levels=[s for s in catalog if s['family']==family]
        assert levels[0]['length']<levels[1]['length']<levels[2]['length']
        assert levels[0]['width']>levels[1]['width']>levels[2]['width']>2*AXES[1]
    import hashlib
    hashes=[hashlib.sha256(construct(s)[0].tobytes()).hexdigest() for s in catalog]
    assert len(set(hashes))==30,'scene families must not duplicate identical geometry'


def test_reference_witnesses_exist_without_planner_or_map_selection():
    body=EllipsoidBody(AXES)
    for spec in specs():
        triangles,lo,hi,meta=construct(spec)
        tasks=reference_tasks(meta);assert len(tasks)==10 and tasks==reference_tasks(meta)
        assert np.isfinite(triangles).all()
        domain=WorkspacePoseDomain(body,lo,hi);validator=SE3MeshValidator(triangles,body,lo,hi)
        if meta.get('support_regions') is not None:
            from gmmapro.navigation.stair_domain import StairSupportDomain
            domain=StairSupportDomain(body,lo,hi,meta['support_regions'])
        for task in [tasks[0],tasks[-1]]:
            path=np.array(task['reference_witness'])
            assert valid_centers(path[:,:3],meta).all()
            assert all(domain.segment(a,b) and validator.segment(a,b) for a,b in zip(path[:-1],path[1:])),spec['scene']


def test_stairs_prohibit_flying_and_split_seed_into_supported_hulls():
    from gmmapro.navigation.stair_domain import StairSupportDomain
    body=EllipsoidBody(AXES)
    for spec in specs()[-3:]:
        tri,lo,hi,meta=construct(spec);domain=StairSupportDomain(body,lo,hi,meta['support_regions'])
        task=reference_tasks(meta)[0];a,b=np.array(task['start']),np.array(task['goal'])
        assert not domain.segment(a,b)
        path,regions=domain.split_support_route(np.array(task['reference_witness']))
        assert len(regions)==len(path)-1
        for (x,y),(A,B) in zip(zip(path[:-1],path[1:]),regions):
            assert np.all(A@x[:3]<=B+1e-8) and np.all(A@y[:3]<=B+1e-8)
            assert domain.control_hull_supported(np.linspace(x,y,7))


def test_continuous_spline_cannot_fly_between_floors():
    from gmmapro.navigation.stair_domain import StairSupportDomain
    from gmmapro.navigation.pose_spline_contract import pose6,certify_spans
    from gmmapro.navigation.se3_body import SE3Collision
    tri,lo,hi,meta=construct(specs()[-3]);body=EllipsoidBody(AXES)
    domain=StairSupportDomain(body,lo,hi,meta['support_regions']);task=reference_tasks(meta)[0]
    cp=np.linspace(pose6(task['start']),pose6(task['goal']),7)
    check=SE3Collision(body,np.empty((0,3)),np.empty((0,3,3)))
    assert not certify_spans([cp],check,domain)['valid']


def test_splat_optimizer_enforces_shared_center_support_regions():
    import sys,pytest
    pytest.importorskip('cvxpy');pytest.importorskip('torch')
    sys.path.insert(0,'/data/external/navigation_references/splatnav')
    from splatplan.spline_so3 import SplinePlannerSO3
    from gmmapro.navigation.pose_spline_contract import WorkspacePoseDomain
    body=EllipsoidBody(AXES);domain=WorkspacePoseDomain(body,[-3]*3,[3]*3)
    planner=SplinePlannerSO3(body,domain)
    A=np.vstack([np.eye(3),-np.eye(3)]);b=np.ones(6)*3
    seed=np.array([[-1,0,.56,0,0,0],[0,0,.56,0,0,0],[1,0,.56,0,0,0]])
    support_b=np.array([3,3,.70,3,3,-.42]);planner.center_regions=[(A,support_b)]*2
    spans,info=planner.optimize_pose_spline([(A,b)]*2,seed,8.)
    assert info['solver_success']
    assert np.all(spans[:,:,2]>=.42-1e-7) and np.all(spans[:,:,2]<=.70+1e-7)
    planner.center_regions=[(A,np.array([3,3,.20,3,3,0]))]*2
    _,info=planner.optimize_pose_spline([(A,b)]*2,seed,8.)
    assert not info['solver_success']
