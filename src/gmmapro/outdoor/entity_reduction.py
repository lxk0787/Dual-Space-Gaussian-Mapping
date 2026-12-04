"""Stable single-sort reduction of entity/component likelihood evidence."""
import numpy as np


def entity_component_sums(entity_ids, component_ids, weights):
    """Return sorted entities and sorted component sums, bitwise scalar order.

    A stable lexicographic sort preserves original raster order *within* every
    pair. np.add.at then performs the exact same sequence of additions as the
    reference per-entity mask/np.unique/add.at path. Never pack 64-bit IDs into
    a multiplied integer key (which could overflow or lose precision).
    """
    entities = np.asarray(entity_ids)
    components = np.asarray(component_ids)
    weights = np.asarray(weights, np.float64)
    if entities.ndim != 1 or components.shape != entities.shape or weights.shape != entities.shape:
        raise ValueError("aligned one-dimensional entity/component evidence required")
    keep = components > 0
    entities, components, weights = entities[keep], components[keep], weights[keep]
    if not len(components):
        return ()
    order = np.lexsort((components, entities))
    entities, components, weights = entities[order], components[order], weights[order]
    boundary = np.r_[True, (entities[1:] != entities[:-1]) | (components[1:] != components[:-1])]
    inverse = np.cumsum(boundary, dtype=np.int64) - 1
    sums = np.zeros(int(inverse[-1]) + 1, np.float64)
    np.add.at(sums, inverse, weights)
    entities, components = entities[boundary], components[boundary]
    ends = np.r_[0, 1 + np.flatnonzero(entities[1:] != entities[:-1]), len(entities)]
    return tuple((int(entities[a]), components[a:b], sums[a:b]) for a,b in zip(ends[:-1], ends[1:]))
