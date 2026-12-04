"""Text-free residual regions and optional shared-forward feature pooling.

Residual regions are connected observed 3-D/RGB support, not rectangular image
patches or predicted semantic classes. Their IDs occupy a separate namespace.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

REGION_BASE = 1 << 40


def residual_regions(frame, proposal_masks, *, radius_m=1.25, rgb_sigma=.15,
                     minimum_points=16, maximum_regions=64):
    from .semantic_map import depth_to_world
    valid = np.isfinite(frame.depth_m) & (frame.depth_m > 0)
    masks = np.asarray(proposal_masks, bool)
    if len(masks):valid &= ~masks.any(0)
    rc = np.argwhere(valid)
    if len(rc) < minimum_points:return np.empty((0,*valid.shape),bool)
    xyz = depth_to_world(frame)[valid].astype(float)
    rgb = np.asarray(frame.rgb)[valid].astype(float)/255.
    distance, neighbors = cKDTree(xyz).query(xyz, k=min(len(xyz),9), distance_upper_bound=radius_m)
    if neighbors.ndim == 1:neighbors=neighbors[:,None];distance=distance[:,None]
    rows = np.broadcast_to(np.arange(len(xyz))[:,None],neighbors.shape)
    keep=(neighbors<len(xyz)) & (rows!=neighbors)
    r,c=rows[keep],neighbors[keep]
    good=np.linalg.norm(rgb[r]-rgb[c],axis=1)<=rgb_sigma
    # A geometric gap or abrupt RGB boundary cannot be bridged by one big GMM.
    r,c=r[good],c[good]
    graph=coo_matrix((np.ones(2*len(r)),(np.r_[r,c],np.r_[c,r])),shape=(len(xyz),len(xyz)))
    _, labels=connected_components(graph,directed=False)
    counts=np.bincount(labels)
    chosen=sorted(np.flatnonzero(counts>=minimum_points),key=lambda i:(-int(counts[i]),int(i)))[:maximum_regions]
    output=np.zeros((len(chosen),*valid.shape),bool)
    for i,label in enumerate(chosen):
        p=rc[labels==label];output[i,p[:,0],p[:,1]]=True
    return output


class SharedRegionTap:
    """Intercept the existing joint pooling boundary, not the tracker or logits."""
    def __init__(self, provider, config, proposal_dir):
        from pathlib import Path
        self.provider=provider;self.config=config;self.proposal_dir=Path(proposal_dir)
        joint_provider=provider
        while getattr(joint_provider,'joint_encoder',None) is None:
            child=getattr(joint_provider,'proposal_provider',getattr(joint_provider,'provider',None))
            if child is None:raise ValueError('field region tap requires the pinned shared NACLIP encoder')
            joint_provider=child
        self.encoder=joint_provider.joint_encoder
        self.original=self.encoder.encode_joint
        self.encoder.encode_joint=self._joint
        self.regions=np.empty((0,0,0),bool);self.features=np.empty((0,0),np.float32)
        self.retained=np.empty(0,int);self.frame=None;self.extra_pools=0

    def __getattr__(self,name):return getattr(self.provider,name)

    def predict(self,frame):
        from .proposals import load_proposal_frame
        if frame.ground_truth_labels is not None:raise ValueError('GT forbidden in field mapping')
        proposals=load_proposal_frame(self.proposal_dir/f'{frame.frame_id:06d}.npz',image_shape=frame.depth_m.shape)
        self.frame=frame
        self.regions=residual_regions(frame,proposals.masks,radius_m=self.config.mode_distance_m,rgb_sigma=self.config.rgb_sigma)
        self.features=np.empty((0,0),np.float32);self.retained=np.empty(0,int)
        return self.provider.predict(frame)

    def _joint(self,rgb,masks):
        extra=self.regions
        if not len(extra):return self.original(rgb,masks)
        combined=np.concatenate((masks,extra))
        scalar,features,retained=self.original(rgb,combined)
        original=retained<len(masks)
        self.features=features[~original].detach().float().cpu().numpy()
        self.retained=retained[~original]-len(masks)
        self.extra_pools+=len(self.retained)
        return scalar,features[original],retained[original]
