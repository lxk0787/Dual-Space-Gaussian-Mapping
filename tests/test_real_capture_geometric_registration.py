import numpy as np
from scipy.spatial.transform import Rotation
from gmmapro.real_capture.geometric_registration import SurfelReference,surfels


def test_three_measured_planes_recover_vertical_pose_without_flattening_the_scene():
    x,y=np.meshgrid(np.linspace(-2,2,50),np.linspace(-2,2,50));a=x.ravel();b=y.ravel()
    points=np.vstack([np.c_[a,b,np.zeros(len(a))],np.c_[a,np.full(len(a),-2),b],np.c_[np.full(len(a),-2),a,b]])
    normals=np.repeat([[0,0,1],[0,1,0],[1,0,0]],len(a),axis=0)
    initial=np.eye(4);initial[2,3]=.7;initial[:3,:3]=Rotation.from_euler('x',2,degrees=True).as_matrix()
    fitted,row=SurfelReference(points,normals).register(points[::2],normals[::2],initial)
    assert row['accepted'] and not row['constant_height_imposed']
    assert np.linalg.norm(fitted[:3,3])<.02 and Rotation.from_matrix(fitted[:3,:3]).magnitude()<.01


def test_unobservable_plane_tangent_translation_is_not_invented():
    x,y=np.meshgrid(np.linspace(-5,5,60),np.linspace(-5,5,60));points=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    normals=np.tile([0.,0,1],(len(points),1));initial=np.eye(4);initial[:3,3]=[.123,.234,.4]
    fitted,_=SurfelReference(points,normals).fit(points,normals,initial)
    np.testing.assert_allclose(fitted[:2,3],initial[:2,3],atol=1e-10)
    assert abs(fitted[2,3])<1e-5


def test_invalid_depth_never_creates_registration_surfaces():
    K=np.array([[50.,0,32],[0,50,24],[0,0,1]])
    p,n=surfels(np.zeros((48,64)),K);assert not len(p) and not len(n)
    p,n=surfels(np.ones((48,64)),K);assert len(p)>0
    assert np.all(np.sum(p*n,axis=1)<0)


def test_geometric_plane_fit_cannot_override_measured_free_conflicts():
    x,y=np.meshgrid(np.linspace(-2,2,40),np.linspace(-2,2,40));p=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
    n=np.tile([0.,0,1],(len(p),1));ref=SurfelReference(p,n)
    _,row=ref.register(p,n,np.eye(4),visibility=lambda points,T:dict(fraction=.2))
    assert not row['accepted']
