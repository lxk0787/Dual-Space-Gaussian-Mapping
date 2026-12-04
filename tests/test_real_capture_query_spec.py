import pytest
from gmmapro.real_capture.tasks import retrieval_queries,QUERIES


def test_default_queries_are_unchanged_and_explicit_outdoor_only_bank_is_supported():
    assert retrieval_queries()==QUERIES
    assert retrieval_queries([('bench','a wooden bench','outdoor')])==[('bench','a wooden bench','outdoor')]


@pytest.mark.parametrize('queries',[[],[('../escape','tree','outdoor')],[('a','tree','invalid')],[('a','','outdoor')],[('a','tree','outdoor'),('a','bench','outdoor')]])
def test_invalid_query_banks_cannot_overwrite_other_outputs(queries):
    with pytest.raises(ValueError):retrieval_queries(queries)
