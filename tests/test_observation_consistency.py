from dataclasses import replace
from types import SimpleNamespace
import json
import numpy as np
import pytest

from gmmapro.core.gaussian_projection import project_gaussians, bhattacharyya_2d
from gmmapro.outdoor.observation_consistency import ObservationConsistency
from gmmapro.outdoor.field_evidence import FieldConfig
from gmmapro.outdoor.field_support import GeometrySnapshot


def observation(index, *, depth_scale=1., moving=True, parent=2**63+17, entity=7):
    pose = np.eye(4); pose[0,3] = index*.2 if moving else 0.
    grid = np.indices((9,9)).reshape(2,-1).T*.075-.3
    points = np.column_stack((grid, np.full(len(grid),5.)))
    camera = points-pose[:3,3]
    k = np.array([[100.,0,50],[0,100,50],[0,0,1.]])
    uv = camera @ k.T; uv = uv[:,:2]/uv[:,2,None]
    points = camera*depth_scale+pose[:3,3]
    obs = SimpleNamespace(index=index, pose=pose, intrinsics=k, points=points,
        boundary=np.zeros(len(points),bool), pixel_rc=np.rint(uv[:,::-1]).astype(int),
        depth=np.full((100,100),5.*depth_scale), entity_mask=np.full((100,100),entity,np.int64))
    snapshot = GeometrySnapshot(index, [parent], [[0.,0,5]], [np.eye(3)*25])
    return obs, snapshot, np.full(len(points),parent,np.uint64), np.full(len(points),entity,np.int64)


def config(**kw):
    return FieldConfig(stage='R', observation_consistency=True, **kw)


def test_common_depth_mode_preserves_correct_translated_crop_and_detects_depth_error():
    bank = ObservationConsistency(config(consistency_metric='common_depth'))
    for i in range(3):
        a,s,p,e = observation(i)
        if i==2:
            a.points[:,0] += .15
            a.pixel_rc[:,1] += 3
        weight,stats=bank.observe(a,s,[],p,e)
    assert stats['consistency_matched']==1
    np.testing.assert_allclose(weight,1.,atol=1e-10)
    a,s,p,e=observation(3,depth_scale=1.3)
    weight,stats=bank.observe(a,s,[],p,e)
    assert stats['consistency_w2_sum']==0.
    assert stats['consistency_disagreement_sum']>1.
    assert np.all(weight==.5)


def test_projection_jacobian_matches_small_sigma_point_covariance():
    k = np.array([[300.,1.,120.],[0,290,90],[0,0,1]])
    mean = np.array([[1.,.3,10.]]); c = np.diag([1e-6,2e-6,3e-6])[None]
    uv, projected, valid = project_gaussians(mean,c,np.eye(4),k)
    assert valid.tolist() == [True]
    j = np.empty((2,3))
    def f(x):
        p = k @ x; return p[:2]/p[2]
    for d in range(3):
        delta = np.eye(3)[d]*1e-5
        j[:,d] = (f(mean[0]+delta)-f(mean[0]-delta))/2e-5
    np.testing.assert_allclose(projected[0],j@c[0]@j.T+np.eye(2),rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(uv[0],f(mean[0]))
    assert not project_gaussians([[0,0,-1]],[np.eye(3)],np.eye(4),k)[2][0]
    np.testing.assert_allclose(bhattacharyya_2d(uv[0],projected[0],uv,projected),[1.])


def test_matching_does_not_reject_large_3d_disagreement_before_measuring_it():
    good, bad = ObservationConsistency(config()), ObservationConsistency(config())
    for i in range(3):
        a,s,p,e = observation(i)
        clean, _ = good.observe(a,s,[],p,e)
        a,s,p,e = observation(i,depth_scale=1.4 if i==2 else 1.)
        noisy, stats = bad.observe(a,s,[],p,e)
    np.testing.assert_allclose(clean,1.,atol=1e-10)
    assert stats['consistency_matched'] == 1
    assert stats['consistency_w2_sum'] > 3.
    assert np.all(noisy == .5)
    assert bad.history[-1]['patches'][0]['parent'] == 2**63+17


def test_decimal_truncated_camera_and_invalid_overlap_covariance():
    a,s,p,e = observation(0)
    a.pose[0,0] += 2e-6
    assert project_gaussians([[0,0,5]],[np.eye(3)*.01],a.pose,a.intrinsics)[2][0]
    a.pose[0,0] = 1.01
    with pytest.raises(ValueError,match='rigid'):
        project_gaussians([[0,0,5]],[np.eye(3)*.01],a.pose,a.intrinsics)
    with pytest.raises(ValueError,match='SPD'):
        bhattacharyya_2d([0,0],-np.eye(2),[[0,0]],[-np.eye(2)])


def test_projection_is_equivariant_under_rigid_world_coordinates():
    angle=.7
    r=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
    pose=np.eye(4);pose[:3,:3]=r;pose[:3,3]=[1200.,-2300.,40.]
    means=np.array([[1.,.5,10.],[-.4,.8,4.]])
    cov=np.tile(np.diag([.01,.02,.003]),(2,1,1))
    world=means@r.T+pose[:3,3]
    world_cov=r[None]@cov@r.T[None]
    k=np.array([[200.,0,100],[0,200,100],[0,0,1.]])
    a=project_gaussians(means,cov,np.eye(4),k)
    b=project_gaussians(world,world_cov,pose,k)
    np.testing.assert_allclose(a[0],b[0],atol=1e-10)
    np.testing.assert_allclose(a[1],b[1],atol=1e-10)
    np.testing.assert_array_equal(a[2],b[2])


def test_identical_view_and_thin_insufficient_support_remain_neutral():
    bank = ObservationConsistency(config())
    for i in range(4):
        a,s,p,e = observation(i,moving=False,depth_scale=1.4 if i==3 else 1.)
        weight, stats = bank.observe(a,s,[],p,e)
        assert np.all(weight == 1.) and stats['consistency_matched'] == 0
    a,s,p,e = observation(4)
    a.boundary[:] = True
    weights, stats = bank.observe(a,s,[],p,e)
    assert stats['consistency_patches'] == 0 and np.all(weights==1.)


def test_cannot_link_occlusion_rollback_resume_and_free_rejection():
    bank = ObservationConsistency(config())
    for i in range(2):
        a,s,p,e = observation(i); bank.observe(a,s,[],p,e)
    before = bank.state()
    a,s,p,e = observation(2,depth_scale=1.4)
    a.entity_mask[:] = 9; a.depth[:] = 1.
    values, stats = bank.observe(a,s,[],p,e)
    assert np.all(values==1.) and stats['consistency_matched']==0
    bank.rollback(); assert bank.state()==before
    resumed = ObservationConsistency(config()); resumed.restore(json.loads(json.dumps(before)))
    a,s,p,e = observation(2,depth_scale=1.4)
    np.testing.assert_array_equal(bank.observe(a,s,[],p,e)[0],resumed.observe(a,s,[],p,e)[0])
    a,s,p,e = observation(3)
    with pytest.raises(ValueError,match='free'):
        bank.observe(a,GeometrySnapshot(3,[],[],[]),[],p,e)


def test_lineage_migrates_without_fusing_patches_and_removes_absent_parents():
    bank = ObservationConsistency(config())
    a,s,p,e = observation(0,parent=4); bank.observe(a,s,[],p,e)
    a,s,p,e = observation(1,parent=8)
    bank.observe(a,s,[(1,8,[4])],p,e)
    assert [f['patches'][0]['parent'] for f in bank.history]==[8,8]
    a,s,p,e = observation(2,parent=9)
    bank.observe(a,s,[(2,0,[8])],p,e)
    assert sum(len(f['patches']) for f in bank.history)==1


@pytest.mark.parametrize('change', [dict(consistency_min_views=7),dict(consistency_weight_floor=0.),
    dict(consistency_history_frames=1.5),dict(consistency_overlap_min=1.1),dict(observation_consistency=1)])
def test_invalid_settings(change):
    with pytest.raises(ValueError):
        FieldConfig(**dict(dict(stage='R',observation_consistency=True),**change))


def test_history_and_rollback_window_remain_bounded():
    bank = ObservationConsistency(config())
    for i in range(20):
        a,s,p,e = observation(i)
        bank.observe(a,s,[],p,e)
    assert len(bank.history) == len(bank.journal) == 6
    assert sum(len(f['patches']) for f in bank.history) <= 6*512
    for _ in range(6): bank.rollback()
    assert bank.latest == 13
    with pytest.raises(ValueError,match='bounded'):
        bank.rollback()


def test_no_cross_entity_matching_and_absent_pixels_do_not_create_labels():
    bank = ObservationConsistency(config())
    for i in range(2):
        a,s,p,e = observation(i); bank.observe(a,s,[],p,e)
    a,s,p,e = observation(2,entity=9,depth_scale=1.4)
    weight, stats = bank.observe(a,s,[],p,e)
    assert stats['consistency_matched']==0
    np.testing.assert_array_equal(weight,np.ones(len(p)))


def test_enabled_backend_checkpoint_and_default_off_parity(tmp_path):
    from test_outdoor_field import backend_observations
    from gmmapro.outdoor.field_backend import FieldBackend, graph_state
    c = config(support_engine='scipy')
    enabled = FieldBackend(c)
    disabled = FieldBackend(replace(c,observation_consistency=False))
    for obs,snapshot,lineage in backend_observations():
        a,_=enabled.update(obs,snapshot,lineage)
        b,_=disabled.update(obs,snapshot,lineage)
        # Four points per entity cannot satisfy a six-point observed patch.
        np.testing.assert_array_equal(a,b)
        assert graph_state(enabled.graph)==graph_state(disabled.graph)
        assert graph_state(enabled.legacy)==graph_state(disabled.legacy)
    enabled.save(tmp_path/'enabled')
    restored=FieldBackend.load(tmp_path/'enabled')
    assert restored.consistency.state()==enabled.consistency.state()
    np.testing.assert_array_equal(restored.decode(obs.points)[0],enabled.decode(obs.points)[0])
    disabled.save(tmp_path/'disabled')
    assert FieldBackend.load(tmp_path/'disabled').consistency is None
