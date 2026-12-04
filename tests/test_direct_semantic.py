import numpy as np
import pytest

from gmmapro.evaluation.direct_semantic import (
    compact_semantics_from_instance_evidence,
    decode_direct_semantics,
    fit_direct_semantics,
    refine_direct_semantics_graph,
)


def component(component_id, x, free=False):
    return {
        "component_id": component_id,
        "mean": np.array([x, 0.0, 0.0]),
        "covariance": np.diag([0.01, 0.0025, 0.0025]),
        "occupancy_mean": 0.9,
        "is_free": free,
    }


def test_direct_semantics_keeps_compact_top_k_and_decodes_without_instances():
    points = np.array(
        [[-0.08, 0, 0], [-0.03, 0, 0], [0.03, 0, 0], [0.08, 0, 0],
         [0.92, 0, 0], [0.97, 0, 0], [1.03, 0, 0], [1.08, 0, 0]],
        dtype=np.float64,
    )
    labels = np.array([3, 3, 3, 3, 8, 8, 8, 8], dtype=np.uint16)
    model = fit_direct_semantics(
        [component(11, 0.0), component(12, 1.0)], points, labels, top_k=2
    )
    decoded, confidence = decode_direct_semantics(model, points, mode="sum")
    assert np.array_equal(decoded, labels)
    assert np.all(confidence > 0)
    assert model.semantic_payload_bytes == 2 * 2 * (2 + 4)
    assert model.labeled_component_count == 2


def test_direct_semantics_refuses_free_space_components():
    with pytest.raises(ValueError, match="free-space"):
        fit_direct_semantics(
            [component(1, 0.0, free=True)],
            np.zeros((1, 3)),
            np.ones(1, dtype=np.uint16),
        )


def test_winner_mode_exposes_single_gaussian_top1_limit():
    points = np.array([[-0.03, 0, 0], [0.03, 0, 0]], dtype=np.float64)
    labels = np.array([4, 9], dtype=np.uint16)
    model = fit_direct_semantics([component(1, 0.0)], points, labels, top_k=2)
    decoded, _ = decode_direct_semantics(model, points, mode="winner")
    assert len(np.unique(decoded)) == 1


def test_compact_instance_transport_never_copies_object_embeddings():
    components = [
        dict(component(1, 0.0), instance_evidence={4: (3.0, 2), 7: (1.0, 1)}),
        dict(component(2, 1.0), instance_evidence={7: (2.0, 3)}),
    ]
    model = compact_semantics_from_instance_evidence(
        components, {4: 10, 7: 20}, top_k=2
    )
    np.testing.assert_array_equal(model.labels, [[10, 20], [20, 0]])
    np.testing.assert_allclose(model.evidence[0], [0.75, 0.25])
    assert model.semantic_payload_bytes == 24
    assert not hasattr(model, "semantic_embedding")


def test_boundary_gated_graph_fills_only_same_surface_unlabeled_component():
    components = [
        dict(component(1, 0.0), instance_evidence={4: (3.0, 2)}, boundary_strength=0),
        dict(component(2, 0.12), instance_evidence={}, boundary_strength=0),
        dict(component(3, 0.24), instance_evidence={}, boundary_strength=1),
    ]
    model = compact_semantics_from_instance_evidence(components, {4: 10}, top_k=2)
    refined, audit = refine_direct_semantics_graph(
        model, neighbors=2, radius_scale=4.0, boundary_cut=0.75
    )
    assert refined.labels[1, 0] == 10
    assert refined.labels[2, 0] == 0
    assert audit["filled"] == 1
