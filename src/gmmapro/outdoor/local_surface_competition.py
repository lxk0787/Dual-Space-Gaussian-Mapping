"""Parent-local area-normalized class competition; no identity or embeddings."""
import numpy as np


def surface_kernel(points, mean, covariance, floor_m, sigma):
    """Units 1/m²: tangent normalization, with normal-direction support gate.

    Unlike a 3D density, vanishing thickness cannot arbitrarily amplify mass.
    The shared 2*pi factor cancels in posterior ratios.
    """
    covariance=np.asarray(covariance,np.float64)
    if covariance.shape!=(3,3) or not np.isfinite(covariance).all():
        raise ValueError('finite 3x3 covariance required')
    values,vectors=np.linalg.eigh(.5*(covariance+covariance.T))
    values=np.maximum(values,floor_m**2)
    delta=(points-np.asarray(mean,np.float64))@vectors
    distance=np.sum(delta*delta/values,axis=1)
    return np.where(distance<=sigma**2,np.exp(-.5*distance)/np.sqrt(values[1]*values[2]),0.)


def compete_parent_surface(points,parent,dominant_class,table,candidates,*,
                           floor_m,sigma,margin,native_confidence):
    """Redistribute each retained minority class mass over its local modes.

    Caller enforces independent-view commitment. Splitting a mode into equal
    copies with conserved weight cannot create evidence. Parent-local only.
    """
    points=np.asarray(points,np.float64).reshape(-1,3)
    if (not np.isfinite(points).all() or not np.isfinite([floor_m,sigma,margin,native_confidence]).all()
            or floor_m<=0 or sigma<=0 or not 0<=margin<1):
        raise ValueError('finite points, positive scales and posterior margin in [0,1) required')
    if parent.get('is_free',False):raise ValueError('free Gaussian cannot carry semantic competition')
    if any(not np.isfinite(v) or v<0 for v in table.values()):raise ValueError('invalid semantic mass')
    labels=np.full(len(points),dominant_class,np.uint16)
    confidence=np.full(len(points),native_confidence,np.float32)
    total=sum(table.values())
    if total<=0 or table.get(dominant_class,0)<=0:raise ValueError('positive dominant evidence required')
    grouped={};keys=set()
    for c in sorted(candidates,key=lambda c:c['key']):
        if c['key'] in keys:raise ValueError('duplicate local support key')
        keys.add(c['key'])
        if int(c['parent_id'])!=int(parent['component_id']):raise ValueError('cross-parent support')
        if not np.isfinite(c['weight']) or c['weight']<=0:raise ValueError('invalid mode weight')
        reliability = c.get('reliability', 1.)
        if not np.isfinite(reliability) or not 0 <= reliability <= 1:
            raise ValueError('mode reliability must be in [0,1]')
        if c['class_id']!=dominant_class and table.get(c['class_id'],0)>0:
            grouped.setdefault(int(c['class_id']),[]).append(c)
    base_kernel=surface_kernel(points,parent['mean'],parent['covariance'],floor_m,sigma)
    base_score=(table[dominant_class]/total)*base_kernel
    score_sum=base_score.copy();best=base_score.copy()
    for class_id in sorted(grouped):
        modes=grouped[class_id];weight=sum(c['weight'] for c in modes)
        value=np.zeros(len(points),np.float64)
        for c in modes:
            value+=(c['weight']/weight)*c.get('reliability',1.)*surface_kernel(points,c['mean'],c['covariance'],floor_m,sigma)
        value*=table[class_id]/total
        score_sum+=value
        better=value>best
        best[better]=value[better];labels[better]=class_id
    accepted=(score_sum>0)&((best-base_score)>margin*score_sum)&(base_kernel>0)
    labels[~accepted]=dominant_class
    confidence[accepted]=(best[accepted]/score_sum[accepted]).astype(np.float32)
    return labels,confidence
