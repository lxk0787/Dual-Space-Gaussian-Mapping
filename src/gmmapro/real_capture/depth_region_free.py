"""Conservative box exclusion against measured depth-pixel free frusta.

This proves a whole box lies in the selected image's ray-cell free model,
conditional on estimated calibration/pose and a declared depth margin. Unknown
pixels and occluders never authorize free space. It is not a physical certificate.
"""
import numpy as np


class DepthFreeFrustum:
    def __init__(self,depth,K,world_from_camera,*,margin=.135,relative=.02,pixel_padding=2):
        self.K=np.asarray(K,float);self.inv=np.linalg.inv(np.asarray(world_from_camera,float))
        depth=np.asarray(depth,float)
        if depth.ndim!=2 or not np.isfinite(depth).all() or margin<0 or relative<0 or pixel_padding<1:raise ValueError('Finite measured depth and conservative margins required')
        self.height,self.width=depth.shape;self.margin=margin;self.relative=relative;self.padding=pixel_padding
        level=np.where((depth>.2)&(depth<12),depth,0);self.levels=[level]
        while min(level.shape)>1:
            h,w=level.shape;pad=np.zeros(((h+1)//2*2,(w+1)//2*2));pad[:h,:w]=level
            level=pad.reshape(pad.shape[0]//2,2,pad.shape[1]//2,2).min(axis=(1,3));self.levels.append(level)

    def boxes(self,lower,upper):
        lower,upper=np.asarray(lower,float).reshape(-1,3),np.asarray(upper,float).reshape(-1,3)
        if lower.shape!=upper.shape or not np.isfinite(lower).all() or not np.isfinite(upper).all() or (lower>upper).any():raise ValueError('Ordered finite boxes required')
        bits=np.array([(a,b,c) for a in [0,1] for b in [0,1] for c in [0,1]])
        corners=lower[:,None,:]+bits[None,:,:]*(upper-lower)[:,None,:]
        pc=corners@self.inv[:3,:3].T+self.inv[:3,3];zmin=pc[:,:,2].min(1);zmax=pc[:,:,2].max(1)
        pixel=pc@self.K.T;uv=pixel[:,:,:2]/np.maximum(pixel[:,:,2:],1e-12)
        lo=np.floor(uv.min(1)).astype(np.int64)-self.padding;hi=np.ceil(uv.max(1)).astype(np.int64)+self.padding
        visible=(zmin>.2)&(zmax<12)&np.all(lo>=0,axis=1)&(hi[:,0]<self.width)&(hi[:,1]<self.height)
        answer=np.zeros(len(lower),bool);ids=np.flatnonzero(visible)
        if not len(ids):return answer
        sizes=(hi[ids]-lo[ids]+1).max(1);levels=np.ceil(np.log2(sizes)).astype(int);levels=np.clip(levels,0,len(self.levels)-1)
        for level in np.unique(levels):
            chosen=ids[levels==level];l=lo[chosen]//(2**level);h=hi[chosen]//(2**level);image=self.levels[level]
            # A rectangle of side <= cell size spans <= 2 cells per axis.
            # Min-pool cells over-cover the original rectangle, conservatively.
            minimum=np.minimum.reduce([image[l[:,1],l[:,0]],image[l[:,1],h[:,0]],image[h[:,1],l[:,0]],image[h[:,1],h[:,0]]])
            answer[chosen]=minimum>zmax[chosen]+self.margin+self.relative*zmax[chosen]+1e-6
        # Coarse pooling is a fast sufficient test, not an exact rectangle
        # minimum. Its over-cover can include a wall/floor OUTSIDE the projected
        # support. Resolve only rejected rectangles at original resolution;
        # never crop away an occluder or unknown pixel inside the rectangle.
        for i in ids[~answer[ids]]:
            x0,y0=lo[i];x1,y1=hi[i]
            minimum=self.levels[0][y0:y1+1,x0:x1+1].min()
            answer[i]=minimum>zmax[i]+self.margin+self.relative*zmax[i]+1e-6
        return answer
