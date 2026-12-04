"""Transfer frozen surface identity without reclustering export samples.

No semantic/instance GT, language features or free-space Gaussians enter this
module. Quantization follows the semantic export's ROUND rule, not floor.
"""
import numpy as np


def transfer_surface_identity(raw_xyz, raw_labels, raw_ids, weights,
                              target_xyz, target_labels, voxel_m):
    """Same class/cell weighted ID vote; no nearest expansion or new identities.

    Sampling density still influences evidence; this does not claim continuous
    measure invariance. It only removes a second identity-formation step.
    """
    xyz = np.asarray(raw_xyz, np.float64)
    target = np.asarray(target_xyz, np.float64)
    labels, ids, classes = [np.asarray(value) for value in (raw_labels, raw_ids, target_labels)]
    weights = np.asarray(weights, np.float64)
    if not np.isfinite(voxel_m) or voxel_m <= 0:
        raise ValueError("finite positive cell size required")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or target.ndim != 2 or target.shape[1] != 3:
        raise ValueError("Nx3 point arrays required")
    if any(value.ndim != 1 for value in (labels, ids, weights, classes)) or not (
        len(labels) == len(ids) == len(weights) == len(xyz) and len(classes) == len(target)
    ):
        raise ValueError("aligned one-dimensional labels/IDs/weights required")
    if any(value.dtype.kind not in "iu" for value in (labels, ids, classes)):
        raise ValueError("integer class/instance IDs required")
    if any(np.any(value < 0) for value in (labels, ids, classes)):
        raise ValueError("IDs must be non-negative")
    if not np.all(np.isfinite(target)):
        raise ValueError("target coordinates must be finite")
    output = np.zeros(len(target), np.int64)
    valid = np.all(np.isfinite(xyz), axis=1) & np.isfinite(weights) & (weights > 0) & (labels > 0) & (ids > 0)
    if not np.any(valid) or not len(target):
        return output
    keys = np.rint(xyz[valid] / voxel_m).astype(np.int64)
    entries = np.column_stack((keys, labels[valid], ids[valid]))
    values = weights[valid]
    # Canonical summation order makes weighted near-ties permutation invariant.
    order = np.lexsort((values, entries[:, 4], entries[:, 3], entries[:, 2], entries[:, 1], entries[:, 0]))
    pairs, inverse = np.unique(entries[order], axis=0, return_inverse=True)
    totals = np.bincount(inverse, weights=values[order], minlength=len(pairs))
    winners = {}
    for pair, score in zip(pairs, totals):
        key = tuple(pair[:4])
        candidate = (float(score), -int(pair[4]))
        if candidate > winners.get(key, (-1., 0)):
            winners[key] = candidate
    target_keys = np.rint(target / voxel_m).astype(np.int64)
    for i, (key, label) in enumerate(zip(target_keys, classes)):
        winner = winners.get(tuple(key) + (int(label),))
        if winner is not None:
            output[i] = -winner[1]
    return output
