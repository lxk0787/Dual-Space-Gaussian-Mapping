"""Conservative publication-only control for a local responsibility field.

Do not rename every surface point by its track: only accepted field overrides
may change a core label. Track/core ambiguity causes abstention, never a global
object merge. This consumes predictions only, and cannot mutate the tracker.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LocalRefinementResult:
    instance_ids: np.ndarray
    changed: np.ndarray
    statistics: dict


def refine_local_cores(core_ids, base_tracks, decoded_tracks, *,
                       auxiliary_id_start=1 << 40):
    """Refine accepted local overrides without global track renaming.

    A track associated with exactly one existing core can recover that core.
    A track without any existing core receives one deterministic fresh ID, shared
    by all of its accepted local points. Multiple possible cores cause abstention.
    Background, unsupported points and auxiliary semantic regions stay unchanged.
    No threshold is fitted here, nor are semantics/GT/coordinates used as identity.
    """
    arrays = [np.asarray(a) for a in (core_ids, base_tracks, decoded_tracks)]
    if any(a.ndim != 1 or a.dtype.kind not in 'iu' for a in arrays):
        raise ValueError('core and track labels must be one-dimensional integers')
    if len({len(a) for a in arrays}) != 1:
        raise ValueError('unaligned core/track labels')
    if any(np.any(a < 0) for a in arrays):
        raise ValueError('negative identity')
    if any(a.size and int(a.max()) > np.iinfo(np.int64).max for a in arrays):
        raise ValueError('identity exceeds signed int64')
    cores, base, decoded = [a.astype(np.int64, copy=False) for a in arrays]
    result = cores.copy()
    valid_base = (cores > 0) & (base > 0) & (base < auxiliary_id_start)
    eligible = valid_base & (decoded > 0) & (decoded < auxiliary_id_start) & (base != decoded)
    pairs = np.unique(np.column_stack((base[valid_base], cores[valid_base])), axis=0)
    possible = {}
    for track, core in pairs:
        possible.setdefault(int(track), []).append(int(core))
    largest = int(cores.max()) if len(cores) else 0
    ambiguous = 0
    new_ids = {}
    rows = np.flatnonzero(eligible)
    targets, inverse, counts = np.unique(decoded[rows], return_inverse=True, return_counts=True)
    destination_by_target = np.zeros(len(targets), np.int64)
    for index, track in enumerate(map(int, targets)):
        destinations = possible.get(track, [])
        if len(destinations) > 1:
            ambiguous += int(counts[index])
            continue
        if destinations:
            destination = destinations[0]
        else:
            if largest == np.iinfo(np.int64).max:
                raise OverflowError('no available publication instance ID')
            largest += 1
            destination = largest
            new_ids[track] = destination
        destination_by_target[index] = destination
    destinations = destination_by_target[inverse]
    accepted = destinations > 0
    result[rows[accepted]] = destinations[accepted]
    changed = result != cores
    if np.any(changed & ~eligible):
        raise AssertionError('a non-local point was modified')
    return LocalRefinementResult(result, changed, dict(
        surface_points=len(cores), accepted_local_overrides=int(eligible.sum()),
        changed_points=int(changed.sum()), ambiguous_core_abstentions=ambiguous,
        new_publication_ids=len(new_ids), unchanged_outside_local_overrides=True,
        identity_scope='publication only; source tracker and geometry unchanged'))


def decode_local_surface(backend, xyz, labels, confidence, reference_ids,
                         graph_mapping, radii):
    """Use the R control publication, then change only accepted field overrides.

    Works with the live backend and its read-only query snapshot identically.
    Language, geometry and source identity evidence are not mutated.
    """
    from .identity_core_partition import decode_identity_cores
    if backend.config.stage not in ('F', 'D'):
        raise ValueError('local publication control requires the F/D field')
    xyz = np.asarray(xyz)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError('surface must have shape N,3')
    if any(np.asarray(a).shape != (len(xyz),) for a in (labels, confidence, reference_ids)):
        raise ValueError('unaligned surface arrays')
    parents = np.zeros(len(xyz), np.uint64)
    base = np.zeros(len(xyz), np.int64)
    local = np.zeros(len(xyz), np.int64)
    for start in range(0, len(xyz), backend.config.query_chunk_points):
        selected = slice(start, start + backend.config.query_chunk_points)
        parents[selected] = backend.index.query(xyz[selected], device=backend.config.device).hard(backend.snapshot)[0]
        base[selected] = backend.graph.decode(parents[selected])
        local[selected], _, _ = backend.decode(xyz[selected], parent_ids=parents[selected])
    control, _ = decode_identity_cores(xyz, reference_ids, labels, base, parents,
                                       graph_mapping=graph_mapping, radius_by_label=radii)
    refined = refine_local_cores(control, base, local)
    return xyz, labels, confidence, refined.instance_ids, control, refined.statistics
