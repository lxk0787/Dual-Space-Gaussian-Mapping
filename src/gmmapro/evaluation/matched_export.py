"""GT-independent, deterministic common export grid for system comparisons.

This is a lossy publication adapter, not a surface completion algorithm. It
does not turn a coarse voxel centre into a finer map or fill Gaussian holes.
"""
import numpy as np


def common_grid_surface(xyz, labels, instance_ids=None, *, spacing_m=0.5,
                        vote_policy="semantic_then_instance"):
    if vote_policy not in {"semantic_then_instance", "joint_mode"}:
        raise ValueError("unknown publication voting policy")
    xyz = np.asarray(xyz)
    labels = np.asarray(labels)
    ids = np.zeros(len(xyz), np.int64) if instance_ids is None else np.asarray(instance_ids)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or labels.shape != (len(xyz),) or ids.shape != labels.shape:
        raise ValueError("expected Nx3 xyz and matching scalar semantic/instance arrays")
    if not np.isfinite(spacing_m) or spacing_m <= 0 or not np.isfinite(xyz).all():
        raise ValueError("finite geometry and positive grid spacing required")
    if not np.issubdtype(labels.dtype, np.integer) or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("labels and IDs must be integers")
    if (labels < 0).any() or (ids < 0).any():
        raise ValueError("unknown must be explicitly encoded as zero")
    if not len(xyz):
        return dict(xyz=np.empty((0, 3), np.float32), labels=labels.copy(), instance_ids=ids.copy())
    scaled = xyz.astype(np.float64) / spacing_m
    if np.abs(scaled).max() >= 2**52 or ids.max() > np.iinfo(np.int64).max:
        raise ValueError("coordinates or IDs exceed exact supported range")
    # Match RayFronts' origin-zero round-to-nearest-even voxel convention.
    keys = np.rint(scaled).astype(np.int64)
    votes = np.column_stack((keys, labels, ids))
    unique, counts = np.unique(votes, axis=0, return_counts=True)
    if vote_policy == "semantic_then_instance":
        # Semantic publication MUST NOT depend on how a method fragments IDs.
        # First rank semantic totals per cell, then choose the most supported
        # instance INSIDE that winning semantic class. No nonexistent pair.
        first_semantic = np.r_[True, np.any(unique[1:, :4] != unique[:-1, :4], axis=1)]
        starts = np.flatnonzero(first_semantic)
        semantic_totals = np.add.reduceat(counts, starts)
        semantic_totals = semantic_totals[np.cumsum(first_semantic)-1]
        order = np.lexsort((unique[:, 4], -counts, unique[:, 3], -semantic_totals,
                            unique[:, 2], unique[:, 1], unique[:, 0]))
    else:
        # Retained solely to reproduce the superseded v3 engineering trial.
        order = np.lexsort((unique[:, 4], unique[:, 3], -counts,
                            unique[:, 2], unique[:, 1], unique[:, 0]))
    unique = unique[order]
    first = np.r_[True, np.any(unique[1:, :3] != unique[:-1, :3], axis=1)]
    selected = unique[first]
    return dict(xyz=(selected[:, :3] * spacing_m).astype(np.float32),
                labels=selected[:, 3], instance_ids=selected[:, 4])
