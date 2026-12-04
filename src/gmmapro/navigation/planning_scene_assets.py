"""Deterministic surface adapter for point-cloud planning benchmarks.

This constructs the reference WORLD before simulated sensing, not a planner
voxel map. All planners subsequently receive the same native GMMap snapshot.
"""
import numpy as np


def voxel_boundary_triangles(cells, resolution):
    """Exact exposed cube faces; no internal faces or convex-hull shortcuts."""
    cells=np.unique(np.asarray(cells,dtype=np.int64).reshape(-1,3),axis=0)
    if not len(cells):return np.empty((0,3,3),dtype=float)
    if not np.isfinite(resolution) or resolution<=0:raise ValueError('positive finite resolution required')
    lower=cells.min(0)-1;shape=cells.max(0)-lower+2
    def keys(c):
        x=c-lower
        return (x[:,0]*shape[1]+x[:,1])*shape[2]+x[:,2]
    occupied=np.sort(keys(cells));tri=[]
    for axis in range(3):
        others=[i for i in range(3) if i!=axis]
        for sign in [-1,1]:
            shift=np.zeros(3,dtype=np.int64);shift[axis]=sign
            query=keys(cells+shift);idx=np.searchsorted(occupied,query)
            hit=(idx<len(occupied)) & (occupied[np.minimum(idx,len(occupied)-1)]==query)
            exposed=cells[~hit]
            corners=np.zeros((4,3));corners[:,axis]=float(sign>0)
            corners[:,others]=[[0,0],[1,0],[1,1],[0,1]]
            faces=(exposed[:,None,:]+corners[None,:,:])*resolution
            tri.append(faces[:,[[0,1,2],[0,2,3]],:].reshape(-1,3,3))
    return np.concatenate(tri)


def extract_cpp_function(source,name):
    """Extract pinned upstream implementation without rewriting its body."""
    begin=source.index('void '+name+'()')
    opening=source.index('{',begin);depth=0
    for end in range(opening,len(source)):
        depth+=(source[end]=='{')-(source[end]=='}')
        if depth==0:return source[begin:end+1]
    raise ValueError('unclosed C++ function')
