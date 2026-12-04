from dataclasses import replace

import numpy as np
import pytest

from gmmapro.outdoor.config import gaussian_semantic_config_from_mapping, load_extended_benchmark_json
from gmmapro.outdoor.semantic_map import GaussianSemanticConfig, GaussianSemanticMap
from pathlib import Path


def parts():
    return [{"component_id": i + 1, "mean": np.array([.1*i, 0., 0.]),
             "covariance": np.diag([1., 1., .01]), "is_free": False} for i in range(3)]


def evaluate(rule, iterations=3, evidence=None, order=None):
    config = GaussianSemanticConfig(semantic_graph_refinement=True, graph_alpha=.5,
        graph_iterations=iterations, graph_update_rule=rule, top_k_classes=4)
    mapper = GaussianSemanticMap(None, config)
    mapper._evidence = evidence or {1: {1: 9., 2: 1.}, 2: {2: 10.}, 3: {2: 10.}}
    components = parts()
    result = mapper._context_evidence(components if order is None else [components[i] for i in order])
    return mapper, result


def test_anchored_update_retains_original_evidence_over_many_iterations():
    _, old = evaluate("legacy", 30)
    mapper, new = evaluate("anchored_bilateral", 30)
    assert old[1][2] > old[1][1]
    assert new[1][1] == pytest.approx(.81)
    assert new[1][1] > new[1][2]
    assert mapper._evidence[1] == {1: 9., 2: 1.}  # decode is reversible
    assert 99 not in new  # no invented free/unobserved support


def test_disjoint_semantic_edges_are_not_created_despite_coplanar_geometry():
    evidence = {1: {1: 10.}, 2: {2: 10.}, 3: {3: 10.}}
    mapper, result = evaluate("anchored_bilateral", evidence=evidence)
    assert mapper._graph_edges == 0
    assert result == {1: {1: 1.}, 2: {2: 1.}, 3: {3: 1.}}
    legacy, _ = evaluate("legacy", evidence=evidence)
    assert legacy._graph_edges == 3


def test_anchor_graph_order_and_same_class_invariance():
    _, expected = evaluate("anchored_bilateral")
    for order in ([2, 1, 0], [1, 0, 2]):
        _, actual = evaluate("anchored_bilateral", order=order)
        assert actual == expected
    _, homogeneous = evaluate("anchored_bilateral", evidence={i: {1: 3.} for i in (1, 2, 3)})
    assert homogeneous == {i: {1: 1.} for i in (1, 2, 3)}


def test_unobserved_component_does_not_receive_semantics():
    _, result = evaluate("anchored_bilateral", evidence={1: {1: 9., 2: 1.}, 2: {2: 10.}})
    assert 3 not in result


def test_config_preserves_legacy_default_and_explicit_runtime_gate():
    assert GaussianSemanticConfig().graph_update_rule == "legacy"
    with pytest.raises(ValueError, match="update rule"):
        GaussianSemanticConfig(graph_update_rule="unregistered")
    root = Path(__file__).parents[1] / "configs/benchmark"
    legacy = load_extended_benchmark_json(root / "semantickitti_outdoor_v34_cached_graph_control_dev.json")
    candidate = load_extended_benchmark_json(root / "semantickitti_outdoor_v39_anchored_graph_dev.json")
    a = gaussian_semantic_config_from_mapping(legacy["gmmap"])
    b = gaussian_semantic_config_from_mapping(candidate["gmmap"])
    assert replace(a, graph_update_rule="anchored_bilateral") == b
    for field in ("dataset", "input", "segmentation", "online_identity"):
        assert legacy.get(field) == candidate.get(field)
