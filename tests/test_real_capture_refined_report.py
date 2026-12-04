import numpy as np
import pytest
from gmmapro.real_capture.refined_report import checked_curve,task_rows,body_trajectory,wire


def test_failed_plan_never_loads_or_draws_observed_route():
    assert checked_curve({'status':'failed','path':'/not/a/real/path'}) is None


def test_uncertified_curve_is_not_a_successful_figure(tmp_path):
    path=tmp_path/'path.npz';np.savez(path,xyz=np.zeros((3,3)))
    with pytest.raises(ValueError,match='Uncertified'):
        checked_curve(dict(status='certified_estimated_map',path=str(path),attempts=[dict(status='certified_estimated_map',certificate={'valid':False})]))


def test_report_metrics_keep_failures_and_total_attempt_time():
    nav={'tasks':[dict(query_id='blue_door',arrival_policy='object_approach',status='failed',
        attempts=[dict(status='failed',elapsed_s=2.,error='blocked'),dict(status='failed',elapsed_s=3.,error='no path')])]}
    row=task_rows(nav)[0]
    assert row['all_attempts_s']==5 and row['path_length_m'] is None
    assert row['failure_reasons']==['blocked','no path']


def test_world_gauge_is_one_rigid_same_source_image_alignment(tmp_path):
    a=tmp_path/'a';b=tmp_path/'b';a.mkdir();b.mkdir()
    T=np.tile(np.eye(4),(3,1,1));T[:,0,3]=[0,1,2]
    R=np.array([[0,-1,0,5],[1,0,0,2],[0,0,1,1],[0,0,0,1.]])
    for folder,poses in [(a,T),(b,R@T)]:np.savez(folder/'trajectory.npz',timestamps_s=[0,1,2],frame_ids=[0,1,2],world_from_camera=poses)
    _,points=body_trajectory(b,np.eye(4),a)
    np.testing.assert_allclose(points,T[:,:3,3])


def test_vector_ellipsoid_lines_render_without_refitting():
    import matplotlib.pyplot as plt
    fig=plt.figure();ax=fig.add_subplot(111,projection='3d')
    cov=np.array([np.diag([.2,.1,.01]),np.eye(3)])
    wire(ax,np.array([[0,0,0],[1,0,0]]),cov,color='blue',sigma=3,maximum=2)
    assert len(ax.collections)==1
    plt.close(fig)


def test_interactive_decompresses_each_native_member_only_once(tmp_path):
    from gmmapro.real_capture.report import interactive
    class Archive(dict):
        def __getitem__(self,key):
            self.reads[key]=self.reads.get(key,0)+1
            return super().__getitem__(key)
    native=Archive(is_free=np.array([False,True]),means=np.array([[0.,0,0],[1.,0,0]]),covariances=np.tile(np.eye(3),(2,1,1)))
    native.reads={}
    interactive(tmp_path,np.array([[0.,0,0],[1.,0,0]]),np.array([[128]*3,[255]*3]),native,np.array([[0.,0,0],[1.,0,0]]),{'tasks':[]})
    assert native.reads=={'is_free':1,'covariances':1,'means':1}
    assert (tmp_path/'interactive_map.html').is_file()
