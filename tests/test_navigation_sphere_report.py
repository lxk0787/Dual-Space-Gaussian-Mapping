import runpy
from pathlib import Path
import pytest
import numpy as np

@pytest.fixture(scope='module')
def report():return runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/report-sphere023-navigation.py'))

def row(success,method='field_rrt',scene='easy_01',task=0):
    return dict(scene=scene,method=method,seed=0,task=task,success=success,physical_success=success,
        solver_success=success,field_success=success,query_s=1.,validation_s=.1,path_length_m=2. if success else None,
        straight_distance_m=1.,failure=None if success else 'failed')

def test_failures_retained_and_lengths_only_success(report):
    s=report['statistics']([row(True),row(False,task=1)])
    assert s['requests']==2 and s['success_rate']==.5 and s['length_success_mean_m']==2.
    assert s['failures']=={'failed':1}

def test_no_success_is_not_zero_length(report):
    assert report['statistics']([row(False)])['length_success_mean_m'] is None

def test_paired_gains_losses_not_just_net(report):
    rows=[row(True,task=0),row(False,task=1),row(False,method='field_free_rrt',task=0),row(True,method='field_free_rrt',task=1)]
    s=report['paired'](rows,'field_rrt','field_free_rrt')
    assert s['gains']==1 and s['losses']==1 and s['joint_success']==0 and s['joint_length_delta_m'] is None

def test_scene_interval_deterministic(report):
    assert report['interval']([0,1,.5])==report['interval']([0,1,.5])

def test_compact_pdf_backend_runs_on_installed_python(report,tmp_path):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots();ax.plot([0,1],[0,1]);path=tmp_path/'test.pdf'
    with report['PdfPages'](path) as pdf:pdf.savefig(fig)
    plt.close(fig)
    assert path.read_bytes().startswith(b'%PDF') and path.stat().st_size<1_000_000

def test_asset_view_does_not_cut_half_vertical_wall(report):
    import matplotlib.pyplot as plt
    from gmmapro.navigation.narrow_benchmark import box_triangles
    fig=plt.figure();ax=fig.add_subplot(projection='3d')
    tri=box_triangles([1,1,1],[2,2,2]);packet=dict(bounds=dict(lo=[0,0,0],hi=[2,2,2]))
    report['asset'](ax,tri,packet)
    # Three complete exterior faces remain, each made of two triangles.
    assert len(ax.collections[0]._segslices)==6
    plt.close(fig)
