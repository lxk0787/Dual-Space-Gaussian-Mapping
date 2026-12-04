import importlib.util
from pathlib import Path
import numpy as np


def module():
    p=Path(__file__).resolve().parents[1]/'scripts/run-certified-free-centered-grid.py'
    spec=importlib.util.spec_from_file_location('centered_grid',p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


def test_sphere_kernel_reflection_symmetry_and_face_contact():
    k=module().sphere_box_kernel([.2,.2,.2],.12)
    assert np.array_equal(k,k[::-1,::-1,::-1])
    c=np.array(k.shape)//2
    assert k[tuple(c)]
    for axis in range(3):
        p=c.copy();p[axis]+=1
        assert k[tuple(p)]  # Face distance .1 < .12; all corners farther away.
    assert k.sum()==7


def test_anisotropic_kernel_matches_exact_box_distance():
    cell=np.array([.08,.15,.24]);r=.19;k=module().sphere_box_kernel(cell,r)
    for idx in np.ndindex(k.shape):
        offset=(np.array(idx)-np.array(k.shape)//2)*cell
        nearest=np.clip(np.zeros(3),offset-cell/2,offset+cell/2)
        assert k[idx]==(np.linalg.norm(nearest)<=r)
