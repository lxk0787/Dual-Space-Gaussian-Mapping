import torch


def _cosine_scores(query, candidates):
    query = query / torch.linalg.vector_norm(query)
    candidates = candidates / torch.linalg.vector_norm(candidates, dim=-1, keepdim=True)
    return candidates @ query


def test_relative_canonical_rule_prefers_class_with_worst_case_margin():
    # This mirrors the small pure-tensor decision in the exporter without
    # importing OVI's heavyweight transformers module during unit tests.
    query = torch.tensor([1.0, 0.0])
    classes = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    canon = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
    class_similarity = _cosine_scores(query, classes)
    canonical_similarity = _cosine_scores(query, canon)
    relative = torch.exp(class_similarity[None]) / (
        torch.exp(class_similarity[None]) + torch.exp(canonical_similarity[:, None])
    )
    assert int(torch.argmax(torch.min(relative, dim=0).values)) == 0
