"""Batch validation of occupied local support after native lineage changes."""
import numpy as np


def migrate_observed_patches(history,lineage,snapshot,regularizer,sigma):
    if not lineage:return history
    redirect={}
    for op,target,sources in lineage:
        if op in (1,'fuse','Fuse'):
            redirect.update({int(s):int(target) for s in sources if int(s)!=int(target)})
    resolved={}
    def resolve(parent):
        if parent in resolved:return resolved[parent]
        first=parent;seen=set()
        while parent in redirect:
            if parent in seen:raise ValueError('cyclic native lineage')
            seen.add(parent);parent=redirect[parent]
        resolved[first]=parent
        return parent
    result=[]
    for frame in history:
        patches=frame['patches']
        parents=np.array([resolve(p['parent']) for p in patches],np.uint64)
        cols=np.searchsorted(snapshot.ids,parents)
        present=cols<len(snapshot.ids)
        present[present]&=snapshot.ids[cols[present]]==parents[present]
        rows=np.flatnonzero(present);accepted=[]
        if len(rows):
            delta=np.array([patches[i]['mean'] for i in rows])-snapshot.means[cols[rows]]
            cov=snapshot.covariances[cols[rows]]+np.eye(3)*regularizer
            distance=np.einsum('ni,ni->n',delta,np.linalg.solve(cov,delta))
            # Scalar dot and einsum may differ by a last bit. Re-evaluate the
            # exact reference expression at the support boundary.
            close=np.abs(distance-sigma**2)<=64*np.finfo(float).eps*np.maximum(1.,np.abs(distance)+sigma**2)
            for i in np.flatnonzero(close):distance[i]=float(delta[i]@np.linalg.solve(cov[i],delta[i]))
            accepted=rows[distance<=sigma**2]
        result.append(dict(frame,patches=[dict(patches[i],parent=int(parents[i])) for i in accepted]))
    return result
