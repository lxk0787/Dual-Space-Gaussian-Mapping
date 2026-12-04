"""Monotone early gate: only a provably unique admissible candidate may proceed."""
from .field_suite import admissibility


def unique_partial_candidate(base, candidates):
    accepted, unresolved = [], []
    for name, scores in candidates.items():
        if any(scene in scores and not admissibility(values, scores[scene]) for scene, values in base.items()):
            continue  # Any one failed development scene is a permanent rejection.
        if all(scene in scores for scene in base):
            accepted.append(name)
        else:
            unresolved.append(name)
    return accepted[0] if len(accepted) == 1 and not unresolved else None
