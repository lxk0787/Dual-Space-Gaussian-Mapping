"""CUDA execution is opt-in, so CPU-only CI never takes an unselected GPU."""
import os
import numpy as np
import pytest


def test_cuda_body_contract_without_device():
    from gmmapro.navigation.contact_cuda import CudaSphereCollision
    from gmmapro.navigation.se3_body import EllipsoidBody
    with pytest.raises(ValueError,match='sphere only'):
        CudaSphereCollision(EllipsoidBody([.23,.2,.1]),np.zeros((1,3)),np.eye(3)[None])


@pytest.mark.skipif(os.environ.get('GMMAP_TEST_CUDA_CONTACT')!='1',reason='explicit CUDA audit required')
def test_cuda_native_contact_and_boundary():
    from gmmapro.navigation.contact_cuda import CudaSphereContact
    from gmmapro.navigation.contact_native import load_contact
    means=np.array([[.4,0,0],[1.4,.1,.1],[0,0,0]],float)
    cov=np.array([np.diag([.1,.02,.003])]*3)
    k=CudaSphereContact(means,cov);n=load_contact()
    out=k.values(np.arange(3),np.zeros(3),.23**2,.6**2)
    expect=[[n(-m,np.eye(3)*a,c)['value'] for a in [.23**2,.6**2]] for m,c in zip(means,cov)]
    np.testing.assert_allclose(out,expect,rtol=1e-10,atol=1e-11)
    with pytest.raises(ValueError):k.values(np.array([3]),np.zeros(3),.1,.1)
