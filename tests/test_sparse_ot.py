from gmmapro.tracking import SparseTransportConfig, SparseWindowTransport


def test_sparse_transport_is_deterministic_and_one_to_one():
    solver = SparseWindowTransport(SparseTransportConfig(temperature=.08))
    candidates = (((4, .8), (7, .7)), ((4, .75), (7, .2)))
    first = solver.solve(candidates, (7, 4), .15)
    second = solver.solve(candidates, (4, 7), .15)
    assert first == second
    assert first.assignments == (7, 4)
    assert len({value for value in first.assignments if value}) == 2
    assert first.edges == 4


def test_sparse_transport_birth_absorbs_missing_candidate():
    result = SparseWindowTransport().solve(((), ((3, .8),)), (3,), .2)
    assert result.assignments == (0, 3)


def test_sparse_transport_never_materializes_rejected_edges():
    result = SparseWindowTransport().solve((((2, .19),),), (2,), .2)
    assert result.assignments == (0,)
    assert result.edges == 0

