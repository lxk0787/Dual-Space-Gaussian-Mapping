import numpy as np
import pytest
from gmmapro.core.support_algebra import hard_sparse_support


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_segmented_winner_exact_empty_rows_unsorted_ids_ties_and_uint64(seed):
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 10, 1000)
    ptr = np.r_[0, counts.cumsum()]; cols = rng.integers(0, 5, ptr[-1])
    stable = np.array([2**63+3, 7, 2**62+1, 2**64-1, 19], np.uint64)
    likelihood = rng.integers(0, 4, len(cols)).astype(float)/3
    labels, scores = hard_sparse_support(ptr, cols, likelihood, stable)
    for row in range(len(counts)):
        edges = range(ptr[row], ptr[row+1])
        if not counts[row]:
            assert labels[row] == scores[row] == 0
        else:
            winner = min(edges, key=lambda j: (-likelihood[j], stable[cols[j]]))
            assert labels[row] == stable[cols[winner]]
            assert scores[row] == likelihood[winner]


def test_graph_decodes_current_evidence_once_per_unique_parent(monkeypatch):
    from gmmapro.outdoor.ellipsoid_instances import OnlineEllipsoidInstanceGraph
    graph = OnlineEllipsoidInstanceGraph(); calls = []
    def current(parent):
        calls.append(parent); return parent + len(calls)
    monkeypatch.setattr(graph, 'component_entity', current)
    assert graph.decode([9, 9, 3, 0]).tolist() == [12, 12, 5, 1]
    assert calls == [0, 3, 9]
    calls.clear()
    assert graph.decode([9, 9, 3, 0]).tolist() == [12, 12, 5, 1]
