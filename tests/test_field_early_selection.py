from gmmapro.evaluation.field_early_selection import unique_partial_candidate


def metrics(ap=.5):
    return dict(semantic_miou=.3, ap50=ap, fragment=.1, merge=.1, unlabeled=.1)


def test_partial_gate_requires_unique_final_winner():
    base={'a':metrics(),'b':metrics()}
    r={'a':metrics(),'b':metrics()}
    assert unique_partial_candidate(base,{'R':r,'F':{'a':metrics(.3)}})=='R'
    assert unique_partial_candidate(base,{'R':r,'F':{'a':metrics()}}) is None
    assert unique_partial_candidate(base,{'R':r,'F':r}) is None
    assert unique_partial_candidate(base,{'R':{'a':metrics()},'F':{'a':metrics(.3)}}) is None
    assert unique_partial_candidate(base,{'R':{'a':metrics(.3)},'F':{'a':metrics(.3)}}) is None
