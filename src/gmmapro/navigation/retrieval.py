"""Object-level cosine retrieval; text cannot change identity or geometry."""
import numpy as np


def rank_objects(ids, features, query, *, top_k=5, eligible=None):
    ids=np.asarray(ids,np.int64);features=np.asarray(features,np.float64);query=np.asarray(query,np.float64)
    if features.ndim!=2 or features.shape[0]!=len(ids) or query.shape!=(features.shape[1],):
        raise ValueError('incompatible feature space/dimensions')
    if not np.isfinite(query).all() or np.linalg.norm(query)<1e-12:raise ValueError('invalid text feature')
    if len(np.unique(ids))!=len(ids):raise ValueError('duplicate identities')
    norms=np.linalg.norm(features,axis=1)
    valid=(ids>0)&np.isfinite(features).all(1)&(norms>1e-12)
    if eligible is not None:valid&=np.asarray(eligible,bool)
    scores=np.full(len(ids),-np.inf)
    scores[valid]=(features[valid]@query)/(norms[valid]*np.linalg.norm(query))
    order=np.lexsort((ids,-scores));order=order[np.isfinite(scores[order])][:top_k]
    return [dict(object_id=int(ids[i]),cosine=float(scores[i])) for i in order]
