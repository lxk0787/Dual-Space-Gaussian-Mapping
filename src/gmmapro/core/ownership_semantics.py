"""Open-vocabulary residual readout without overwriting established objects.

Inputs are predictions only. No class whitelist or GT is consulted; the full
protocol vocabulary remains queryable. Scalar cosine gaps are not calibrated
probabilities, so output confidence is not fabricated from them.
"""
import numpy as np


def residual_semantic_competition(local, base_labels, base_confidence, instance_ids,
                                  entity_ids, features, text, label_ids, *,
                                  maximum_base_confidence=.75, minimum_cosine_margin=.03):
    local=np.asarray(local,np.int64);base_labels=np.asarray(base_labels)
    base_confidence=np.asarray(base_confidence);instance_ids=np.asarray(instance_ids)
    entity_ids=np.asarray(entity_ids,np.int64);features=np.asarray(features,float)
    text=np.asarray(text,float);label_ids=np.asarray(label_ids)
    if (local.ndim!=1 or any(x.shape!=local.shape for x in (base_labels,base_confidence,instance_ids))
            or features.ndim!=2 or text.ndim!=2 or features.shape[1]!=text.shape[1]
            or len(features)!=len(entity_ids) or len(text)!=len(label_ids) or len(text)<1
            or len(np.unique(entity_ids))!=len(entity_ids) or len(np.unique(label_ids))!=len(label_ids)
            or np.any(instance_ids<0) or not np.isfinite(features).all() or not np.isfinite(text).all()
            or not np.isfinite(base_confidence).all() or not np.isfinite([maximum_base_confidence,minimum_cosine_margin]).all()
            or minimum_cosine_margin<0):
        raise ValueError('aligned finite semantic inputs required')
    labels=base_labels.copy()
    valid_features=np.linalg.norm(features,axis=1)>1e-12
    features=features/np.maximum(np.linalg.norm(features,axis=1,keepdims=True),1e-12)
    if np.any(np.linalg.norm(text,axis=1)<=1e-12):raise ValueError('nonzero text features required')
    text=text/np.linalg.norm(text,axis=1,keepdims=True)
    order=np.argsort(entity_ids);entity_ids,features,valid_features=entity_ids[order],features[order],valid_features[order]
    locations=np.searchsorted(entity_ids,local)
    valid=(local>0)&(locations<len(entity_ids))
    rows=np.flatnonzero(valid);valid[rows]=entity_ids[locations[rows]]==local[rows]
    rows=np.flatnonzero(valid);valid[rows]&=valid_features[locations[rows]]
    protected=valid&(instance_ids>0)
    eligible=valid&(instance_ids==0)&(base_confidence<maximum_base_confidence)
    rows=np.flatnonzero(eligible)
    vocabulary_order=np.argsort(label_ids);vocabulary=label_ids[vocabulary_order]
    # Only scores per used entity, not per pixel x vocabulary or per Gaussian.
    used=np.unique(locations[rows]);similarity=features[used]@text.T
    # Stable lowest class ID breaks exact text ties independently of input order.
    winner=vocabulary_order[np.argmax(similarity[:,vocabulary_order],axis=1)]
    changed=0
    for begin in range(0,len(rows),65536):
        r=rows[begin:begin+65536];which=np.searchsorted(used,locations[r])
        oldpos=np.searchsorted(vocabulary,base_labels[r]);known=oldpos<len(vocabulary)
        j=np.flatnonzero(known);known[j]=vocabulary[oldpos[j]]==base_labels[r[j]]
        previous=np.full(len(r),-1.)
        previous[known]=similarity[which[known],vocabulary_order[oldpos[known]]]
        gap=similarity[which,winner[which]]-previous
        change=(gap>=minimum_cosine_margin)&(label_ids[winner[which]]!=base_labels[r])
        labels[r[change]]=label_ids[winner[which[change]]];changed+=int(change.sum())
    np.testing.assert_array_equal(labels[instance_ids>0],base_labels[instance_ids>0])
    return labels,base_confidence.copy(),dict(eligible_points=int(eligible.sum()),
        protected_instance_points=int(protected.sum()),changed_points=changed,
        policy='only unowned surface; no vocabulary restriction')
