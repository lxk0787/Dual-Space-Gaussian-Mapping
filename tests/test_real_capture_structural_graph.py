import numpy as np
import pytest
from pathlib import Path
import subprocess
from gmmapro.real_capture.structural_graph import parallel_angle


def test_parallel_prior_does_not_distinguish_forward_from_reverse_travel():
    assert parallel_angle([5.,0.],[-3.,0.])==pytest.approx(0.)
    assert parallel_angle([0.,5.],[2.,0.])==pytest.approx(np.pi/2)
    angle=np.deg2rad(19.)
    assert parallel_angle([1.,0.],[np.cos(angle),np.sin(angle)])==pytest.approx(angle)


def test_native_gtsam_relative_transform_direction(tmp_path):
    binary=Path('/runs/go2w_refined_20261107/tools/go2w_structural_graph-v2')
    if not binary.exists():pytest.skip('Optional pinned real-data GTSAM adapter not built')
    poses=[]
    for x in [0.,1.1,2.1]:
        p=np.eye(4);p[0,3]=x;poses.append(p)
    (tmp_path/'nodes').write_text(''.join(str(i)+'\t'+'\t'.join(map(str,p[:3].ravel()))+'\n' for i,p in enumerate(poses)))
    T=np.eye(4);T[0,3]=1;I=np.eye(6)*100
    (tmp_path/'edges').write_text(''.join('\t'.join(map(str,[a,a+1,0,*T[:3].ravel(),*I.ravel()]))+'\n' for a in [0,1]))
    (tmp_path/'geometry').write_text('')
    subprocess.run([str(binary),str(tmp_path/'nodes'),str(tmp_path/'edges'),str(tmp_path/'geometry'),'0',str(tmp_path/'out')],check=True,capture_output=True)
    values=np.loadtxt(tmp_path/'out');np.testing.assert_allclose(values[:,4],[0,1,2],atol=1e-5)


def test_measured_pose_prior_couples_to_the_native_graph_without_a_height_constant(tmp_path):
    binary=Path('/runs/go2w_navigation_fix_20261109/return-registration-joint/go2w_structural_graph')
    if not binary.exists():pytest.skip('Optional visibility-aware GTSAM adapter not built')
    A=np.eye(4);B=np.eye(4);B[0,3]=1;B[2,3]=.5;target=B.copy();target[2,3]=0
    (tmp_path/'nodes').write_text(''.join(str(i)+'\t'+'\t'.join(map(str,T[:3].ravel()))+'\n' for i,T in enumerate([A,B])))
    (tmp_path/'edges').write_text('\t'.join(map(str,[0,1,0,*B[:3].ravel(),*(np.eye(6)*100).ravel()]))+'\n')
    (tmp_path/'geometry').write_text('\t'.join(map(str,['pose_prior',1,*target[:3].ravel(),.01,.01]))+'\n')
    subprocess.run([str(binary),str(tmp_path/'nodes'),str(tmp_path/'edges'),str(tmp_path/'geometry'),'0',str(tmp_path/'out')],check=True,capture_output=True)
    values=np.loadtxt(tmp_path/'out');assert abs(values[1,12])<.02
    np.testing.assert_allclose(values[:,4],[0,1],atol=1e-4)
