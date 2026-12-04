"""Bounded, decode-only competition inside mixed geometry cores.

Native component IDs identify occupied support, not object identity. Evidence is
balanced by component, so changing the number of surface samples cannot create
extra independent votes. The supplied entity IDs must already be committed by
the causal graph. No semantic model, GT, or identity formation is performed here.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class IdentityCorePartitionConfig:
    enabled: bool = False
    minimum_components: int = 2
    minimum_component_fraction: float = .05
    maximum_dominant_purity: float = .70
    maximum_entities: int = 8
    minimum_child_points: int = 5
    relative_distance_margin: float = .15

    def __post_init__(self):
        if self.minimum_components < 2 or self.maximum_entities < 2 or self.minimum_child_points < 1:
            raise ValueError('invalid partition count bound')
        if not all(np.isfinite(x) and 0 <= x <= 1 for x in (
                self.minimum_component_fraction, self.maximum_dominant_purity, self.relative_distance_margin)):
            raise ValueError('invalid partition fraction')


def partition_identity_cores(xyz, core_ids, semantic_labels, entity_ids, component_ids,
                             *, radius_by_label, default_radius=1.,
                             config=IdentityCorePartitionConfig()):
    """Split only mixed cores; unexplained or tied points retain original ID.

    Distance is limited by the *existing* class core radius, never an unbounded
    nearest-entity assignment. Seeds are component-committed surface supports,
    not raw depth-confirmed point observations; this limitation must be disclosed.
    All IDs returned are local decoder IDs, not newly born persistent tracks.
    """
    xyz=np.asarray(xyz,np.float64)
    cores=np.asarray(core_ids,np.int64).reshape(-1)
    labels=np.asarray(semantic_labels,np.int64).reshape(-1)
    entities=np.asarray(entity_ids,np.int64).reshape(-1)
    components=np.asarray(component_ids,np.uint64).reshape(-1)
    if xyz.shape!=(len(cores),3) or any(len(v)!=len(cores) for v in (labels,entities,components)):
        raise ValueError('unaligned partition inputs')
    if not np.isfinite(xyz).all() or np.any(cores<0) or np.any(entities<0):
        raise ValueError('nonfinite geometry or negative identity')
    if not np.isfinite(default_radius) or default_radius<=0 or any(not np.isfinite(v) or v<=0 for v in radius_by_label.values()):
        raise ValueError('invalid support radius')
    out=cores.copy()
    audit=dict(enabled=config.enabled,split_cores=0,children=0,changed_points=0,
               rejected_sparse=0,rejected_dominant=0,rejected_budget=0,records=[],
               evidence='committed component-derived surface support; not raw observation coreset')
    if not config.enabled:return out,audit
    if np.any((components==0)&(entities>0)):
        raise ValueError('committed identity without occupied component support')
    # Group once instead of scanning the full surface for every core.
    order=np.argsort(cores,kind='stable')
    groups=np.split(order,np.flatnonzero(np.diff(cores[order]))+1)
    next_id=int(cores.max(initial=0))+1
    for indices in groups:
        if not len(indices) or cores[indices[0]]<=0:continue
        parent=int(cores[indices[0]])
        cid=components[indices];eid=entities[indices]
        valid=cid>0
        unique,first,inverse=np.unique(cid[valid],return_index=True,return_inverse=True)
        votes=eid[valid][first]
        if np.any(eid[valid]!=votes[inverse]):
            raise ValueError('inconsistent committed IDs for one native component')
        values,counts=np.unique(votes[votes>0],return_counts=True)
        if len(values)<2:
            audit['rejected_sparse']+=1;continue
        if counts.max()/counts.sum()>=config.maximum_dominant_purity:
            audit['rejected_dominant']+=1;continue
        good=(counts>=config.minimum_components)&(counts/len(unique)>=config.minimum_component_fraction)
        chosen=values[good]
        if len(chosen)<2:
            audit['rejected_sparse']+=1;continue
        if len(chosen)>config.maximum_entities:
            audit['rejected_budget']+=1;continue
        class_values,class_counts=np.unique(labels[indices],return_counts=True)
        label=int(class_values[np.lexsort((class_values,-class_counts))[0]])
        radius=float(radius_by_label.get(label,default_radius))
        points=xyz[indices]
        best=np.full(len(indices),np.inf);second=best.copy()
        assignment=np.zeros(len(indices),np.int64)
        for entity in chosen:  # ascending IDs, deterministic tie handling
            seed=eid==entity
            tree=cKDTree(points[seed])
            distance=tree.query(points,k=1,distance_upper_bound=np.nextafter(radius,np.inf),workers=1)[0]
            better=distance<best
            second=np.where(better,best,np.minimum(second,distance))
            assignment=np.where(better,entity,assignment)
            best=np.minimum(best,distance)
        # Existing committed seeds cannot be overwritten by a nearby different ID.
        seeds=np.isin(eid,chosen)
        margin=np.zeros(len(indices))
        pair=np.isfinite(best)&np.isfinite(second)
        margin[pair]=(second[pair]-best[pair])/np.maximum(second[pair],1.e-12)
        safe=np.isfinite(best)&(~np.isfinite(second)|(margin>=config.relative_distance_margin))
        assignment[~safe]=0
        assignment[(eid>0)&~seeds]=0  # weak competing IDs are not silently relabeled
        assignment[seeds]=eid[seeds]
        surviving=[int(e) for e in chosen if np.count_nonzero(assignment==e)>=config.minimum_child_points]
        if len(surviving)<2:
            audit['rejected_sparse']+=1;continue
        children=[]
        for entity in surviving:
            selected=indices[assignment==entity]
            out[selected]=next_id
            children.append(dict(decoder_id=next_id,entity_id=entity,points=len(selected)))
            next_id+=1
        audit['records'].append(dict(parent_core=parent,components=len(unique),
            positive_components=int(counts.sum()),radius_m=radius,children=children,
            residual_points=int(np.count_nonzero(out[indices]==parent))))
        audit['split_cores']+=1;audit['children']+=len(children)
    audit['changed_points']=int(np.count_nonzero(out!=cores))
    return out,audit


def decode_identity_cores(xyz, core_ids, labels, entity_ids, component_ids, *,
                          graph_mapping, radius_by_label):
    """Single integration boundary: legacy by default, optional local partition."""
    from .ellipsoid_instances import merge_instance_cores_by_entity_evidence
    config=IdentityCorePartitionConfig(**graph_mapping.get('core_partition',{}))
    partitioned,detail=partition_identity_cores(xyz,core_ids,labels,entity_ids,component_ids,
        radius_by_label=radius_by_label,config=config)
    keys=('minimum_core_support_fraction','minimum_entity_purity','minimum_entity_margin',
          'minimum_cores_per_merge','require_same_semantic_label')
    output,audit=merge_instance_cores_by_entity_evidence(partitioned,labels,entity_ids,
        **{k:graph_mapping[k] for k in keys if k in graph_mapping},return_diagnostics=True)
    if config.enabled:audit['core_partition']=detail
    return output,audit
