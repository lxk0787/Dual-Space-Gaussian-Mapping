"""View-conditioned stand-off goals, not centroid proximity behind a wall.

Saved observation directions only rank proposals. They NEVER certify visibility
or safety; the unchanged ground and occupied body oracle checks each goal.
"""
import numpy as np


def object_support_distance(points,means,covariances,*,sigma=2.):
    """Euclidean distance to a union of bounded object ellipsoids, not density.

    Solve the scalar closest-point multiplier outside each SPD ellipsoid.
    Zero means inside its support. This is ONLY a semantic target-distance
    calculation; it cannot delete or certify an obstacle in the native map.
    """
    points=np.asarray(points,float).reshape(-1,3);means=np.asarray(means,float).reshape(-1,3)
    covariances=np.asarray(covariances,float)
    if sigma<=0 or not len(means) or covariances.shape!=(len(means),3,3):raise ValueError('Object ellipsoid dimensions/sigma')
    if not all(np.isfinite(v).all() for v in [points,means,covariances]):raise ValueError('Finite object geometry required')
    if not np.allclose(covariances,covariances.transpose(0,2,1),atol=1e-10):raise ValueError('Symmetric object covariance required')
    values,vectors=np.linalg.eigh(covariances)
    if (values<=0).any():raise ValueError('Positive definite object covariance required')
    distance=np.full(len(points),np.inf)
    for center,eigenvalues,rotation in zip(means,values,vectors):
        local=(points-center)@rotation;axes2=eigenvalues*sigma**2
        outside=np.sum(local**2/axes2,axis=1)>1
        current=np.zeros(len(points));x=local[outside]
        # The analytic upper bound makes the multiplier residual <= 0.
        lower=np.zeros(len(x));upper=np.linalg.norm(x,axis=1)*np.sqrt(axes2.max())
        for _ in range(60):
            mid=(lower+upper)*.5;residual=np.sum(axes2*x**2/(axes2+mid[:,None])**2,axis=1)
            high=residual<=1;upper=np.where(high,mid,upper);lower=np.where(high,lower,mid)
        closest=x*axes2/(axes2+upper[:,None]);current[outside]=np.linalg.norm(x-closest,axis=1)
        distance=np.minimum(distance,current)
    return distance


def support_approach_goals(roadmap,center,observers,means,covariances,*,maximum=4,sigma=2.):
    """Same distance band, measured from target extent rather than its centroid.

    An explicit alternative arrival-region definition. Not a claim that the
    old centroid-based task has been solved; native collision/ground unchanged.
    """
    from scipy.spatial import cKDTree
    means=np.asarray(means,float);covariances=np.asarray(covariances,float)
    observers=np.asarray(observers,float).reshape(-1,3);center=np.asarray(center,float)
    # Validate even if no observer exists, and do not repair bad object shapes.
    object_support_distance(np.empty((0,3)),means,covariances,sigma=sigma)
    record=dict(target_distance_reference='Euclidean distance to object-specific bounded GMM support, NOT centroid',
        target_support_sigma=float(sigma),distance_band_m=[.5,2.5],view_conditioned=bool(len(observers)),
        blocked_states_rejected=0,visibility_certificate=False,selected_support_distance_m=[])
    if not len(observers):record.update(candidate_cells=0,view_compatible_cells=0);return [],record
    tree=getattr(roadmap,'tree',None)
    if tree is None:tree=cKDTree(roadmap.points)
    ids=set()
    for mean,cov in zip(means,covariances):
        radius=sigma*np.sqrt(np.linalg.eigvalsh(cov).max())+2.5
        ids.update(tree.query_ball_point(mean,radius+1e-10))
    ids=np.asarray(sorted(ids),int);distance=object_support_distance(roadmap.points[ids],means,covariances,sigma=sigma)
    valid=(distance>=.5)&(distance<=2.5);ids,distance=ids[valid],distance[valid]
    record['candidate_cells']=len(ids);delta=roadmap.points[ids]-center
    view=observers-center;view/=np.maximum(np.linalg.norm(view,axis=1)[:,None],1e-12)
    alignment=np.max((delta/np.maximum(np.linalg.norm(delta,axis=1)[:,None],1e-12))@view.T,axis=1)
    valid=alignment>=.5;ids,distance=ids[valid],distance[valid]
    proximity=np.min(np.linalg.norm(roadmap.points[ids,None,:]-observers[None,:,:],axis=2),axis=1)
    preferred=np.argsort(abs(distance-1.5)+.1*proximity,kind='stable')
    # Preserve a near-witness proposal, rather than exhausting four desirable
    # but disconnected 1.5m stances before considering the measured-view side.
    witness=np.argsort(proximity,kind='stable')
    order=np.r_[witness,preferred] if not len(witness) else np.r_[witness[:1],preferred]
    record['proposal_order']='nearest eligible saved-witness stance, then preferred 1.5m target-support stand-off'
    goals=[]
    for j in order:
        point=roadmap.points[ids[j]]
        if not roadmap.state(point):record['blocked_states_rejected']+=1;continue
        if all(np.linalg.norm(point-g)>=.5 for g in goals):
            goals.append(point);record['selected_support_distance_m'].append(float(distance[j]))
        if len(goals)>=maximum:break
    record['view_compatible_cells']=len(ids);return goals,record


def approach_goals(roadmap,center,observers,*,maximum=4):
    center=np.asarray(center,float);observers=np.asarray(observers,float).reshape(-1,3)
    delta=roadmap.points-center;distance=np.linalg.norm(delta,axis=1);ids=np.flatnonzero((distance>=.5)&(distance<=2.5))
    record=dict(candidate_cells=len(ids),blocked_states_rejected=0,view_conditioned=bool(len(observers)),
        policy='saved-view direction + 1.5m stand-off; not a visibility/semantic certificate')
    if len(observers):
        view=observers-center;view/=np.maximum(np.linalg.norm(view,axis=1)[:,None],1e-12)
        alignment=np.max((delta[ids]/distance[ids,None])@view.T,axis=1)
        ids=ids[alignment>=.5]
        proximity=np.min(np.linalg.norm(roadmap.points[ids,None,:]-observers[None,:,:],axis=2),axis=1)
        score=abs(distance[ids]-1.5)+.1*proximity
        ids=ids[np.argsort(score,kind='stable')]
    else:ids=ids[np.argsort(distance[ids],kind='stable')]
    goals=[]
    for i in ids:
        p=roadmap.points[i]
        if not roadmap.state(p):record['blocked_states_rejected']+=1;continue
        if all(np.linalg.norm(p-g)>=.5 for g in goals):goals.append(p)
        if len(goals)>=maximum:break
    record['view_compatible_cells']=len(ids);return goals,record
