"""Visualization of stored Gaussian geometry, without fitting replacement shapes."""
import numpy as np


def ellipsoid_surface(mean,covariance,sigma=2.,latitude=10,longitude=18):
    mean=np.asarray(mean,float);cov=np.asarray(covariance,float)
    if mean.shape!=(3,) or cov.shape!=(3,3) or not np.isfinite(cov).all():raise ValueError('invalid geometry')
    if not np.allclose(cov,cov.T):raise ValueError('asymmetric covariance')
    values,rotation=np.linalg.eigh(cov)
    if values.min()<=0 or sigma<=0:raise ValueError('positive shape required')
    u,v=np.meshgrid(np.linspace(0,2*np.pi,longitude),np.linspace(0,np.pi,latitude))
    unit=np.stack([np.cos(u)*np.sin(v),np.sin(u)*np.sin(v),np.cos(v)],axis=-1)
    return mean+(unit*(sigma*np.sqrt(values)))@rotation.T


def select_object_geometry(means,covariances,object_ids,object_id,limit=240):
    """Require explicit stored IDs. AABB membership is not object ownership."""
    ids=np.flatnonzero(np.asarray(object_ids)==object_id)
    if len(ids)>limit:ids=ids[np.linspace(0,len(ids)-1,limit,dtype=int)]
    return np.asarray(means)[ids],np.asarray(covariances)[ids],ids
