from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from plyfile import PlyData, PlyElement

from gmmapro.backends import AssociationConfig, GMMapInstanceBackend, OviTsdfBackend
from gmmapro.backends.gmmap_instance import (
    FULL_SURFACE_SAMPLES_PER_COMPONENT,
    load_native_module,
)
from gmmapro.contracts import (
    EvidencePartitionChild, FrameInput, InstanceState, LiftedEntity,
)
from gmmapro.evaluation import project_instance_points_to_target
from gmmapro.segmentation import GMMapStructureConfig


class FakeNativeMap:
    def __init__(self):
        self.integrations = 0
        self.query_kinds = []
        self.evidence = {}
        self.boundary_strength = {}
        self.last_depth = None
        self.component = {
            "component_id": 11,
            "is_free": False,
            "measurement_count": 20,
            "mixture_weight": 20.0,
            "mean": np.array([0.0, 0.0, 2.0], dtype=np.float32),
            "covariance": np.eye(3, dtype=np.float32) * 0.04,
            "bounds_min": np.array([-0.6, -0.6, 1.4], dtype=np.float32),
            "bounds_max": np.array([0.6, 0.6, 2.6], dtype=np.float32),
            "occupancy_mean": 1.0,
            "occupancy_variance": 0.0,
            "instance_evidence": self.evidence,
        }

    def integrate_depth(self, depth, pose):
        assert depth.dtype == np.float32
        assert pose.dtype == np.float32
        self.integrations += 1
        self.last_depth = depth.copy()

    def set_boundary_strength(self, component_id, strength):
        self.boundary_strength[component_id] = max(
            self.boundary_strength.get(component_id, 0.0), float(strength)
        )

    def add_boundary_components(self, means, covariances, counts):
        self.added_boundary_components = (
            means.copy(), covariances.copy(), counts.copy()
        )

    def add_instance_detail_components(
        self, means, covariances, counts, instance_ids, evidence_weights,
        observations, top_k,
    ):
        self.added_instance_detail_components = (
            means.copy(), covariances.copy(), counts.copy(),
            instance_ids.copy(), evidence_weights.copy(), observations.copy(),
            int(top_k),
        )

    def query_components(self, lower, upper, occupied):
        self.query_kinds.append(occupied)
        return [self.component] if occupied else []

    def add_instance_evidence(
        self, component_id, instance_id, weight, observations, top_k
    ):
        assert component_id == 11
        current_weight, current_observations = self.evidence.get(instance_id, (0.0, 0))
        self.evidence[instance_id] = (
            current_weight + weight,
            current_observations + observations,
        )
        ordered = sorted(self.evidence.items(), key=lambda item: (-item[1][0], item[0]))
        self.evidence.clear()
        self.evidence.update(ordered[:top_k])

    def byte_accounting(self):
        return {
            "occupied_component_objects": 128,
            "free_component_objects": 64,
            "sparse_instance_evidence": 32,
            "lineage": 16,
            "rtree_estimated": 64,
            "serialized": 96,
        }

    def component_statistics(self):
        return {
            "occupied_components": 1,
            "free_components": 0,
            "occupied_evidence_entries": len(self.evidence),
            "lineage_events": 0,
            "boundary_components": len(self.boundary_strength),
            "boundary_fusion_rejections": 0,
            "instance_conflict_fusion_rejections": 0,
        }

    def save(self, path):
        with open(path, "wb") as output:
            output.write(b"fake")


def test_from_camera_constructs_real_cpu_native_backend():
    """Exercise the real binding so positional forwarding drift cannot hide."""
    module = load_native_module()
    backend = GMMapInstanceBackend.from_camera(
        height=8,
        width=12,
        intrinsics=np.asarray(
            [[10.0, 0.0, 5.5], [0.0, 10.0, 3.5], [0.0, 0.0, 1.0]],
            np.float32,
        ),
        max_depth_m=10.0,
        num_threads=1,
        use_cuda=False,
        adaptive_threshold_scale=0.70,
        noise_threshold=0.2,
        boundary_adaptive=False,
        boundary_max_scale=3.0,
        boundary_hellinger_scale=0.25,
        instance_conflict_min_confidence=0.75,
        instance_conflict_min_weight=2.0,
        native_module=module,
    )
    assert type(backend._map).__module__ == "gmmap_cpp"
    assert backend._map.component_statistics()["occupied_components"] == 0


def test_reused_raycast_likelihood_is_exact_for_unchanged_geometry():
    first_native = FakeNativeMap()
    first_native.evidence[3] = (4.0, 2)
    cached = GMMapInstanceBackend(
        first_native, AssociationConfig(reuse_raycast_likelihoods=True)
    )
    cached._map_min = np.array([-.6, -.6, 1.4], np.float32)
    cached._map_max = np.array([.6, .6, 2.6], np.float32)
    frame = make_frame()
    association_labels = cached.raycast_instances(
        frame, stabilize_tracks=False, include_decode=False
    )
    final_labels = cached.raycast_instances(
        frame, stabilize_tracks=False, include_decode=True
    )

    second_native = FakeNativeMap()
    second_native.evidence[3] = (4.0, 2)
    reference = GMMapInstanceBackend(second_native)
    reference._map_min = cached._map_min.copy()
    reference._map_max = cached._map_max.copy()
    expected = reference.raycast_instances(frame, stabilize_tracks=False)
    np.testing.assert_array_equal(association_labels, expected)
    np.testing.assert_array_equal(final_labels, expected)
    assert cached.statistics()["raycast_likelihood_cache_hits"] == 1


def test_reused_raycast_likelihood_decodes_evidence_written_between_passes():
    native = FakeNativeMap()
    backend = GMMapInstanceBackend(
        native, AssociationConfig(reuse_raycast_likelihoods=True)
    )
    backend._map_min = np.array([-.6, -.6, 1.4], np.float32)
    backend._map_max = np.array([.6, .6, 2.6], np.float32)
    frame = make_frame()
    before = backend.raycast_instances(
        frame, stabilize_tracks=False, include_decode=False
    )
    assert not np.any(before)
    native.evidence[9] = (5.0, 1)
    after = backend.raycast_instances(
        frame, stabilize_tracks=False, include_decode=True
    )
    assert np.count_nonzero(after == 9) > 0

    reference_native = FakeNativeMap()
    reference_native.evidence[9] = (5.0, 1)
    reference = GMMapInstanceBackend(reference_native)
    reference._map_min = backend._map_min.copy()
    reference._map_max = backend._map_max.copy()
    np.testing.assert_array_equal(
        after, reference.raycast_instances(frame, stabilize_tracks=False)
    )


class GraphNativeMap(FakeNativeMap):
    def __init__(self):
        super().__init__()

        def component(component_id, mean, covariance, evidence):
            return {
                "component_id": component_id,
                "is_free": False,
                "measurement_count": 20,
                "mixture_weight": 20.0,
                "mean": np.asarray(mean, dtype=np.float32),
                "covariance": np.diag(covariance).astype(np.float32),
                "bounds_min": np.asarray(mean, dtype=np.float32) - 0.2,
                "bounds_max": np.asarray(mean, dtype=np.float32) + 0.2,
                "occupancy_mean": 1.0,
                "occupancy_variance": 0.0,
                "instance_evidence": evidence,
            }

        planar = [0.04, 0.04, 0.001]
        self.components = [
            component(1, [0.0, 0.0, 2.0], planar, {1: (10.0, 3)}),
            component(2, [0.15, 0.0, 2.0], planar, {}),
            component(3, [0.30, 0.0, 2.0], planar, {1: (10.0, 3)}),
            # A much smaller nearby component must not inherit the wall label.
            component(4, [0.15, 0.04, 2.0], [0.001, 0.001, 0.0001], {2: (5.0, 2)}),
            # Strong disagreeing evidence cuts an otherwise valid planar edge.
            component(5, [0.0, 0.10, 2.0], planar, {2: (5.0, 2)}),
        ]

    def query_components(self, lower, upper, occupied):
        self.query_kinds.append(occupied)
        return self.components if occupied else []


class SpatialNativeMap(FakeNativeMap):
    def __init__(self, components):
        super().__init__()
        self.components = components
        self.last_query_bounds = None

    def query_components(self, lower, upper, occupied):
        self.query_kinds.append(occupied)
        self.last_query_bounds = (np.asarray(lower).copy(), np.asarray(upper).copy())
        if not occupied:
            return []
        return [
            component for component in self.components
            if np.all(component["bounds_max"] >= lower)
            and np.all(component["bounds_min"] <= upper)
        ]

    def add_instance_evidence(
        self, component_id, instance_id, weight, observations, top_k
    ):
        component = next(
            item for item in self.components if item["component_id"] == component_id
        )
        evidence = component["instance_evidence"]
        current_weight, current_observations = evidence.get(instance_id, (0.0, 0))
        evidence[instance_id] = (
            current_weight + weight,
            current_observations + observations,
        )


def make_native_component(component_id, x, evidence=None, sigma=0.2, boundary=0.0):
    mean = np.array([x, 0.0, 2.0], dtype=np.float32)
    extent = 3.0 * sigma
    return {
        "component_id": component_id,
        "is_free": False,
        "measurement_count": 20,
        "mixture_weight": 20.0,
        "mean": mean,
        "covariance": np.eye(3, dtype=np.float32) * sigma * sigma,
        "bounds_min": mean - extent,
        "bounds_max": mean + extent,
        "occupancy_mean": 1.0,
        "occupancy_variance": 0.0,
        "boundary_strength": boundary,
        "instance_evidence": {} if evidence is None else dict(evidence),
    }


def make_frame():
    depth = np.full((3, 3), 2.0, dtype=np.float32)
    intrinsics = np.array(
        [[10.0, 0.0, 1.0], [0.0, 10.0, 1.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    labels = np.ones((3, 3), dtype=np.int32)
    ys, xs = np.indices(depth.shape, dtype=np.float32)
    points = np.stack(((xs - 1.0) * 0.2, (ys - 1.0) * 0.2, depth), axis=-1)
    entity = LiftedEntity(1, labels == 1, points.reshape(-1, 3))
    return FrameInput(
        frame_id=0,
        rgb=np.zeros((3, 3, 3), dtype=np.uint8),
        depth_m=depth,
        world_from_camera=np.eye(4, dtype=np.float32),
        intrinsics=intrinsics,
        entity_masks=labels,
        entities=(entity,),
    )


def test_continuous_vote_locks_and_semantics_remain_object_level():
    native = FakeNativeMap()
    backend = GMMapInstanceBackend(native, AssociationConfig(lock_threshold=0.2))
    frame = make_frame()

    first = backend.integrate(frame)
    assert len(first) == 1
    assert first[0].is_new_instance
    assert first[0].instance_id == 1
    assert first[0].component_votes[0][0] == 11

    second = backend.integrate(frame)
    assert not second[0].is_new_instance
    assert second[0].instance_id == 1
    assert second[0].score > 0.99
    assert native.integrations == 2
    assert all(native.query_kinds), "free components entered association"

    backend.update_semantics(1, np.array([3.0, 4.0], dtype=np.float32), 2.0)
    state = backend.instances()[1]
    np.testing.assert_allclose(state.semantic_embedding, [0.6, 0.8])
    assert "semantic" not in native.component
    assert state.component_ids == [11]
    assert backend.memory_bytes() > 0


def test_split_geometry_and_evidence_matches_atomic_integration():
    atomic_native = FakeNativeMap()
    split_native = FakeNativeMap()
    atomic = GMMapInstanceBackend(
        atomic_native, AssociationConfig(lock_threshold=0.2)
    )
    split = GMMapInstanceBackend(
        split_native, AssociationConfig(lock_threshold=0.2)
    )
    frame = make_frame()

    atomic_result = atomic.integrate(frame)
    split.integrate_geometry(frame)
    structure = split.structural_regions(
        frame, GMMapStructureConfig(minimum_region_pixels=1)
    )
    split_result = split.integrate_instance_evidence(frame)

    assert atomic_result == split_result
    assert atomic_native.integrations == split_native.integrations == 1
    assert structure.statistics["candidate_components"] == 1
    assert np.count_nonzero(structure.label_map) > 0


def test_forced_ovi_ids_bypass_tracking_and_keep_thing_and_stuff_evidence():
    native = FakeNativeMap()
    backend = GMMapInstanceBackend(native, AssociationConfig(top_k=4))
    base = make_frame()
    first = base.entities[0]
    stuff = LiftedEntity(
        entity_id=2,
        mask=first.mask.copy(),
        points_world=first.points_world.copy(),
        is_thing=False,
    )
    frame = FrameInput(
        frame_id=base.frame_id,
        rgb=base.rgb,
        depth_m=base.depth_m,
        world_from_camera=base.world_from_camera,
        intrinsics=base.intrinsics,
        entity_masks=base.entity_masks,
        entities=(first, stuff),
    )
    backend.integrate_geometry(frame)
    results = backend.integrate_instance_evidence_assigned(frame, (7, 8))
    assert [item.instance_id for item in results] == [7, 8]
    assert set(native.evidence) == {7, 8}
    assert backend._track_first is None


def test_superpoint_lineage_redecodes_without_rewriting_gaussian_evidence(
    tmp_path,
):
    native = FakeNativeMap()
    backend = GMMapInstanceBackend(native, AssociationConfig(top_k=4))
    frame = make_frame()
    backend.set_external_evidence_label_map({101: 7})
    backend.integrate_geometry(frame)
    result = backend.integrate_instance_evidence_labeled(frame, (7,), (101,))

    assert result[0].instance_id == 7
    assert set(native.evidence) == {101}
    assert np.count_nonzero(backend.raycast_instances(frame) == 7) > 0

    backend.set_external_evidence_label_map({101: 8})
    assert np.count_nonzero(backend.raycast_instances(frame) == 8) > 0
    assert set(native.evidence) == {101}, "dynamic resolver rewrote native evidence"
    statistics = backend.statistics()
    assert statistics["external_evidence_label_mode"] == 1
    assert statistics["external_evidence_labels"] == 1
    assert statistics["external_evidence_label_reassignments"] == 1
    backend.save_artifacts(tmp_path)
    table = np.load(tmp_path / "object_table.npz")
    assert int(table["format_version"][0]) == 9
    np.testing.assert_array_equal(table["evidence_label_ids"], [101])
    np.testing.assert_array_equal(table["evidence_label_instance_ids"], [8])


def test_identity_conditioned_lineage_gmm_bypasses_shared_component_evidence(
    tmp_path,
):
    native = FakeNativeMap()
    backend = GMMapInstanceBackend(
        native,
        AssociationConfig(
            identity_conditioned_lineage_gmm=True,
            lineage_gmm_coreset_voxel_m=0.02,
            lineage_gmm_component_budget=4,
            lineage_gmm_minimum_points_per_component=2,
            lineage_gmm_split_refinement_steps=1,
            lineage_gmm_candidate_components=4,
            lineage_gmm_chunk_size=16,
        ),
    )
    frame = make_frame()
    backend.set_external_evidence_label_map({101: 7})
    backend.integrate_geometry(frame)
    result = backend.integrate_instance_evidence_labeled(frame, (7,), (101,))

    assert result[0].component_votes == ()
    assert native.evidence == {}, "shared occupied Gaussian received identity evidence"
    decoded = backend.label_points(frame.entities[0].points_world)
    assert np.count_nonzero(decoded == 7) >= 7

    backend.set_external_evidence_label_map({101: 8})
    reassigned = backend.label_points(frame.entities[0].points_world)
    assert np.count_nonzero(reassigned == 8) >= 7
    assert native.evidence == {}
    backend.save_artifacts(tmp_path)
    table = np.load(tmp_path / "lineage_gmm_observation_state.npz")
    assert len(table["lineage_gmm_cell_keys"]) == 9
    assert (tmp_path / "lineage_instance_gmm.bin").stat().st_size > 0
    assert backend.statistics()["lineage_gmm_components"] <= 4


def test_incremental_lineage_gmm_serializes_when_raw_cells_are_dropped(tmp_path):
    backend = GMMapInstanceBackend(
        FakeNativeMap(),
        AssociationConfig(
            identity_conditioned_lineage_gmm=True,
            lineage_gmm_external_surface_observations=True,
            lineage_gmm_external_validity_resolver=True,
            lineage_gmm_coreset_voxel_m=0.02,
            lineage_gmm_incremental_model_voxel_m=0.04,
            lineage_gmm_component_budget=4,
            lineage_gmm_minimum_points_per_component=2,
            lineage_gmm_candidate_components=4,
            lineage_gmm_chunk_size=16,
            lineage_gmm_weighted_cells=True,
            lineage_gmm_incremental=True,
            lineage_gmm_retain_raw_cells=False,
        ),
    )
    points = np.asarray(
        [[0.05 * index, 0.01, 1.0] for index in range(8)], np.float32
    )
    backend.set_external_evidence_label_map({101: 7})
    backend.set_identity_gmm_valid_label_map({101: 7})
    backend.observe_identity_gmm_surface(
        points, np.full(len(points), 101, np.uint32), view_key=1
    )
    backend.update_identity_gmm_incremental(frame_index=1)

    manifest = backend.save_artifacts(tmp_path)
    state = np.load(tmp_path / "lineage_gmm_observation_state.npz")
    assert len(state["lineage_gmm_cell_keys"]) == 0
    assert len(state["lineage_gmm_model_cell_keys"]) > 0
    assert manifest["lineage_gmm_model_serialized"] > 0
    assert manifest["lineage_gmm_observation_state_serialized"] > 0


def test_external_stable_surface_replaces_entity_ingestion_without_native_labels():
    native = FakeNativeMap()
    backend = GMMapInstanceBackend(
        native,
        AssociationConfig(
            identity_conditioned_lineage_gmm=True,
            lineage_gmm_external_surface_observations=True,
            lineage_gmm_resolved_cell_deduplication=True,
            lineage_gmm_coreset_voxel_m=0.02,
            lineage_gmm_component_budget=4,
            lineage_gmm_minimum_points_per_component=2,
            lineage_gmm_split_refinement_steps=1,
            lineage_gmm_candidate_components=4,
            lineage_gmm_chunk_size=16,
        ),
    )
    frame = make_frame()
    backend.set_external_evidence_label_map({101: 7})
    backend.integrate_geometry(frame)
    backend.integrate_instance_evidence_labeled(frame, (7,), (101,))
    assert backend.statistics()["lineage_gmm_cells"] == 0

    points = frame.entities[0].points_world
    written = backend.observe_identity_gmm_surface(
        points, np.full(len(points), 101, np.uint32)
    )
    assert written > 0
    assert backend.fit_identity_gmm_snapshot() > 0
    assert np.count_nonzero(backend.label_points(points) == 7) >= 7
    assert native.evidence == {}


def test_incremental_surface_validity_is_separate_from_complete_ovi_identity():
    native = FakeNativeMap()
    backend = GMMapInstanceBackend(
        native,
        AssociationConfig(
            identity_conditioned_lineage_gmm=True,
            lineage_gmm_external_surface_observations=True,
            lineage_gmm_incremental=True,
            lineage_gmm_weighted_cells=True,
            lineage_gmm_external_validity_resolver=True,
            lineage_gmm_coreset_voxel_m=0.02,
            lineage_gmm_component_budget=4,
            lineage_gmm_minimum_points_per_component=2,
            lineage_gmm_candidate_components=4,
            lineage_gmm_chunk_size=16,
        ),
    )
    frame = make_frame()
    points = frame.entities[0].points_world
    backend.set_external_evidence_label_map({101: 7})
    backend.observe_identity_gmm_surface(
        points, np.full(len(points), 101, np.uint32), view_key=0
    )

    # Full online identity alone cannot publish an invalid OVI lineage.
    backend.update_identity_gmm_incremental(frame_index=1)
    assert np.count_nonzero(backend.label_points(points)) == 0
    backend.set_identity_gmm_valid_label_map({101: 7})
    assert backend.update_identity_gmm_incremental(frame_index=2) > 0
    assert np.count_nonzero(backend.label_points(points) == 7) >= 7
    backend.set_identity_gmm_valid_label_map({})
    assert backend.update_identity_gmm_incremental(frame_index=3) == 0
    assert np.count_nonzero(backend.label_points(points)) == 0
    assert native.evidence == {}


def test_final_surface_lineage_gmm_serializes_without_coreset_cells(tmp_path):
    backend = GMMapInstanceBackend(
        FakeNativeMap(),
        AssociationConfig(
            identity_conditioned_lineage_gmm=True,
            lineage_gmm_component_budget=4,
            lineage_gmm_minimum_points_per_component=2,
            lineage_gmm_split_refinement_steps=1,
            lineage_gmm_candidate_components=4,
            lineage_gmm_chunk_size=16,
        ),
    )
    points = make_frame().entities[0].points_world
    backend.compact_identity_gmm_surface(
        points, np.full(len(points), 7, np.uint32)
    )
    manifest = backend.save_artifacts(tmp_path)

    state = np.load(tmp_path / "lineage_gmm_observation_state.npz")
    assert len(state["lineage_gmm_cell_keys"]) == 0
    assert len(state["lineage_gmm_surface_points"]) == len(points)
    assert manifest["lineage_gmm_model_serialized"] > 0
    assert manifest["lineage_gmm_observation_state_serialized"] > 0
    assert (tmp_path / "lineage_instance_gmm.bin").is_file()


def test_multiple_superpoint_labels_resolve_and_sum_into_one_object():
    native = FakeNativeMap()
    native.evidence.update({101: (2.0, 1), 102: (3.0, 1)})
    backend = GMMapInstanceBackend(native)
    backend.set_external_evidence_label_map({101: 7, 102: 7})
    component = backend._component_from_native(native.component)

    assert backend._component_evidence(component) == {7: 5.0}


def test_label_lineage_tentative_responsibility_decodes_local_modes():
    native = FakeNativeMap()
    native.evidence.update({101: (4.0, 1), 102: (4.0, 1)})
    backend = GMMapInstanceBackend(
        native,
        AssociationConfig(
            responsibility_field_enabled=True,
            responsibility_minimum_points=2,
            responsibility_decode_tentative=True,
            responsibility_maximum_instances=8,
        ),
    )
    backend.set_external_evidence_label_map({101: 7, 102: 8})
    component = backend._component_from_native(native.component)
    left = np.array([[-.18, 0.0, 2.0], [-.16, 0.0, 2.0]], np.float32)
    right = np.array([[.16, 0.0, 2.0], [.18, 0.0, 2.0]], np.float32)
    for view_key in (1, 2):
        for label, points in ((101, left), (102, right)):
            backend._responsibility_field.observe(
                component_id=component.component_id,
                mean_xyz=component.mean_xyz,
                covariance_xyz=component.covariance_xyz,
                instance_id=label,
                points_xyz=points,
                view_key=view_key,
                depth_consistency=1.0,
                weight=float(len(points)),
            )
    field = backend._responsibility_field.components[component.component_id]
    assert int(field.state) == 1, "single-view field must remain tentative"
    labels, _ = backend._decode_responsibility(
        component, np.concatenate((left[:1], right[:1])),
        backend._component_evidence(component),
    )
    np.testing.assert_array_equal(labels, [7, 8])


def test_label_lineage_single_tentative_mode_cannot_override_native_top1():
    native = FakeNativeMap()
    native.evidence.update({101: (5.0, 1), 102: (4.0, 1)})
    backend = GMMapInstanceBackend(
        native,
        AssociationConfig(
            responsibility_field_enabled=True,
            responsibility_minimum_points=2,
            responsibility_decode_tentative=True,
            responsibility_tentative_minimum_modes=2,
            responsibility_tentative_minimum_views=2,
        ),
    )
    backend.set_external_evidence_label_map({101: 7, 102: 8})
    component = backend._component_from_native(native.component)
    right = np.array([[.16, 0.0, 2.0], [.18, 0.0, 2.0]], np.float32)
    for view_key in (1, 2):
        backend._responsibility_field.observe(
            component_id=component.component_id,
            mean_xyz=component.mean_xyz,
            covariance_xyz=component.covariance_xyz,
            instance_id=102,
            points_xyz=right,
            view_key=view_key,
            depth_consistency=1.0,
            weight=float(len(right)),
        )
    labels, _ = backend._decode_responsibility(
        component, right[:1], backend._component_evidence(component),
    )
    np.testing.assert_array_equal(labels, [7])


def test_external_identity_merge_is_deterministic():
    backend = GMMapInstanceBackend(FakeNativeMap())
    first = backend.allocate_external_instance()
    second = backend.allocate_external_instance()
    assert backend.merge_external_instances((second, first, second)) == first
    assert backend._resolve_instance(second) == first


def test_external_identity_split_clones_only_object_level_semantic_state():
    native = FakeNativeMap()
    backend = GMMapInstanceBackend(native)
    parent = backend.allocate_external_instance()
    child = backend.allocate_external_instance()
    coverage = np.asarray([[1, 0], [0, 1]], np.uint8)
    backend.update_semantics(
        parent, np.asarray([3.0, 4.0], np.float32), 2.0, coverage
    )

    assert backend.clone_external_instance_state(parent, child)
    parent_state = backend._instances[parent]
    child_state = backend._instances[child]
    np.testing.assert_allclose(child_state.semantic_embedding, [0.6, 0.8])
    assert child_state.semantic_weight == 2.0
    np.testing.assert_array_equal(child_state.view_coverage, coverage)
    assert child_state.component_ids == []
    assert backend._semantic_sums[child] is not backend._semantic_sums[parent]
    assert child_state.view_coverage is not parent_state.view_coverage
    assert not backend.clone_external_instance_state(parent, child)
    assert "semantic" not in native.component


def test_native_batch_evidence_writer_is_preferred_and_accounted():
    class BatchNativeMap(FakeNativeMap):
        def __init__(self):
            super().__init__()
            self.batch_calls = []

        def add_instance_evidence(self, *args):
            raise AssertionError("scalar evidence writer should not be used")

        def add_instance_evidence_batch(
            self, component_ids, instance_ids, weights, observations, top_k
        ):
            self.batch_calls.append(
                (
                    component_ids.copy(), instance_ids.copy(), weights.copy(),
                    observations.copy(), int(top_k),
                )
            )
            for component_id, instance_id, weight, count in zip(
                component_ids, instance_ids, weights, observations
            ):
                FakeNativeMap.add_instance_evidence(
                    self, int(component_id), int(instance_id), float(weight),
                    int(count), int(top_k),
                )

    native = BatchNativeMap()
    backend = GMMapInstanceBackend(native, AssociationConfig(lock_threshold=0.2))
    backend.integrate(make_frame())

    assert len(native.batch_calls) == 1
    component_ids, instance_ids, weights, observations, top_k = native.batch_calls[0]
    np.testing.assert_array_equal(component_ids, [11])
    np.testing.assert_array_equal(instance_ids, [1])
    assert weights.dtype == np.float64
    np.testing.assert_array_equal(observations, [1])
    assert top_k == backend.config.top_k
    assert backend.statistics()["evidence_batch_calls"] == 1
    assert backend.statistics()["evidence_records_written"] == 1


def test_object_geometry_refresh_is_lazy_and_cached_until_next_mutation():
    native = FakeNativeMap()
    backend = GMMapInstanceBackend(native, AssociationConfig(lock_threshold=0.2))

    backend.integrate(make_frame())
    queries_after_integration = len(native.query_kinds)
    assert backend.statistics()["object_geometry_dirty"] == 1
    assert len(native.query_kinds) == queries_after_integration

    assert backend.instances()[1].component_ids == [11]
    assert len(native.query_kinds) == queries_after_integration + 1
    assert backend.statistics()["object_geometry_dirty"] == 0
    backend.instances()
    assert len(native.query_kinds) == queries_after_integration + 1

    backend.integrate(make_frame())
    queries_after_second_integration = len(native.query_kinds)
    assert backend.statistics()["object_geometry_dirty"] == 1
    backend.memory_breakdown()
    assert len(native.query_kinds) == queries_after_second_integration + 1
    assert backend.statistics()["object_geometry_refreshes"] == 2


def test_causal_online_association_and_native_labels_round_trip_through_replay(tmp_path):
    from gmmapro.tracking import ObservationReplayCache

    backend = GMMapInstanceBackend(
        FakeNativeMap(),
        AssociationConfig(lock_threshold=.2, observation_replay_dir=str(tmp_path)),
    )
    online = backend.integrate(make_frame())
    online_labels = backend.raycast_instances(make_frame())
    packet = ObservationReplayCache(tmp_path).read(0)
    replayed = ObservationReplayCache.associations(packet)
    assert [item.instance_id for item in replayed] == [item.instance_id for item in online]
    assert [item.is_new_instance for item in replayed] == [item.is_new_instance for item in online]
    assert [[key for key, _ in item.component_votes] for item in replayed] == [
        [key for key, _ in item.component_votes] for item in online
    ]
    np.testing.assert_allclose(
        [[score for _, score in item.component_votes] for item in replayed],
        [[score for _, score in item.component_votes] for item in online], rtol=1e-6,
    )
    np.testing.assert_allclose(
        [item.score for item in replayed], [item.score for item in online], rtol=1e-6
    )
    assert packet.native_raycast.shape == make_frame().depth_m.shape
    np.testing.assert_array_equal(packet.decoded_raycast, online_labels)


def test_track_history_reprojection_commits_without_tentative_map_feedback():
    native = FakeNativeMap()
    backend = GMMapInstanceBackend(
        native,
        AssociationConfig(
            lock_threshold=.2,
            track_first_enabled=True,
            track_first_window=3,
            track_first_observation_history=True,
            track_first_min_confirmed_observations=2,
            track_first_tentative_max_age=6,
        ),
    )
    first = backend.integrate(make_frame())[0]
    assert first.is_new_instance
    assert native.evidence == {}, "tentative identity leaked into native evidence"
    second = backend.integrate(replace(make_frame(), frame_id=1))[0]
    assert second.instance_id == first.instance_id
    assert not second.is_new_instance
    assert native.evidence == {}, "pre-commit history association wrote native evidence"
    third = backend.integrate(replace(make_frame(), frame_id=2))[0]
    assert third.instance_id == first.instance_id
    assert backend.statistics()["track_first_committed"] == 1
    assert native.evidence, "committed track did not flush bounded evidence"
    audit = backend.association_audit_events()
    assert any(
        candidate["history_reprojection"] > 0.0
        for event in audit for candidate in event.get("candidates", ())
    )


def test_split_phase_rejects_missing_or_duplicate_geometry():
    backend = GMMapInstanceBackend(FakeNativeMap(), AssociationConfig())
    frame = make_frame()
    with np.testing.assert_raises(RuntimeError):
        backend.integrate_instance_evidence(frame)
    backend.integrate_geometry(frame)
    with np.testing.assert_raises(RuntimeError):
        backend.integrate_geometry(frame)
    backend.integrate_instance_evidence(frame)


def test_global_assignment_prevents_two_current_masks_collapsing_to_one_object():
    components = [
        make_native_component(21, -1.0, {7: (10.0, 3)}, sigma=0.1),
        make_native_component(22, 1.0, {7: (10.0, 3)}, sigma=0.1),
    ]
    native = SpatialNativeMap(components)
    backend = GMMapInstanceBackend(
        native,
        AssociationConfig(
            lock_threshold=0.2,
            global_one_to_one=True,
            strong_many_to_one_threshold=0.0,
        ),
    )
    backend._next_instance_id = 8
    associations = backend._associate_entities(
        (
            (1, np.array([[-1.0, 0.0, 2.0]], dtype=np.float32)),
            (2, np.array([[1.0, 0.0, 2.0]], dtype=np.float32)),
        )
    )
    assert [item.instance_id for item in associations] == [7, 8]
    assert [item.is_new_instance for item in associations] == [False, True]


def test_global_assignment_allows_only_strong_many_to_one_track_reuse():
    components = [
        make_native_component(23, -1.0, {7: (10.0, 3)}, sigma=0.1),
        make_native_component(24, 1.0, {7: (10.0, 3)}, sigma=0.1),
    ]
    backend = GMMapInstanceBackend(
        SpatialNativeMap(components),
        AssociationConfig(
            lock_threshold=0.2,
            global_one_to_one=True,
            strong_many_to_one_threshold=0.75,
        ),
    )
    backend._next_instance_id = 8
    associations = backend._associate_entities(
        (
            (1, np.array([[-1.0, 0.0, 2.0]], dtype=np.float32)),
            (2, np.array([[1.0, 0.0, 2.0]], dtype=np.float32)),
        )
    )
    assert [item.instance_id for item in associations] == [7, 7]
    assert not any(item.is_new_instance for item in associations)
    assert backend.statistics()["strong_many_to_one_reuses"] == 1


def test_cropformer_boundary_rejects_strong_many_to_one_and_records_cannot_link():
    components = [
        make_native_component(27, -1.0, {7: (10.0, 3)}, sigma=0.1),
        make_native_component(28, 1.0, {7: (10.0, 3)}, sigma=0.1),
    ]
    backend = GMMapInstanceBackend(
        SpatialNativeMap(components),
        AssociationConfig(
            lock_threshold=0.2,
            global_one_to_one=True,
            strong_many_to_one_threshold=0.75,
            boundary_conditioned_reuse=True,
            merge_observations=1,
        ),
    )
    backend._next_instance_id = 8
    first_points = np.array([[-1.0, 0.0, 2.0]], dtype=np.float32)
    second_points = np.array([[1.0, 0.0, 2.0]], dtype=np.float32)
    first = LiftedEntity(
        1,
        np.array([[True]]),
        first_points,
        upstream_segment=SimpleNamespace(
            source_cropformer_id=11, structural_region_ids=(1,)
        ),
    )
    second = LiftedEntity(
        2,
        np.array([[True]]),
        second_points,
        upstream_segment=SimpleNamespace(
            source_cropformer_id=12, structural_region_ids=(2,)
        ),
    )

    associations = backend._associate_entities(
        ((1, first_points, first), (2, second_points, second))
    )

    assert [item.instance_id for item in associations] == [7, 8]
    statistics = backend.statistics()
    assert statistics["boundary_reuse_rejections"] == 1
    assert statistics["cannot_link_pairs"] == 1
    assert not associations[1].component_votes
    assert 8 not in components[1]["instance_evidence"]
    assert statistics["conflict_component_write_rejections"] == 1
    assert backend._merge_instances(7, 8) == 7
    assert backend._resolve_instance(8) == 8
    assert backend.statistics()["cannot_link_merge_rejections"] == 1


def test_pieces_from_same_cropformer_entity_may_share_one_object_track():
    components = [
        make_native_component(29, -0.1, {7: (10.0, 3)}, sigma=0.05),
        make_native_component(30, 0.1, {7: (10.0, 3)}, sigma=0.05),
    ]
    backend = GMMapInstanceBackend(
        SpatialNativeMap(components),
        AssociationConfig(
            lock_threshold=0.2,
            global_one_to_one=True,
            strong_many_to_one_threshold=0.75,
            boundary_conditioned_reuse=True,
        ),
    )
    first_points = np.array([[-0.1, 0.0, 2.0]], dtype=np.float32)
    second_points = np.array([[0.1, 0.0, 2.0]], dtype=np.float32)
    contexts = [
        LiftedEntity(
            index,
            np.array([[True]]),
            points,
            upstream_segment=SimpleNamespace(
                source_cropformer_id=21, structural_region_ids=(2,)
            ),
        )
        for index, points in ((1, first_points), (2, second_points))
    ]

    associations = backend._associate_entities(
        (
            (1, first_points, contexts[0]),
            (2, second_points, contexts[1]),
        )
    )

    assert [item.instance_id for item in associations] == [7, 7]
    assert backend.statistics()["strong_many_to_one_reuses"] == 1


def test_distinct_cropformer_regions_cannot_reuse_one_contested_large_parent():
    backend = GMMapInstanceBackend(
        FakeNativeMap(),
        AssociationConfig(contested_parent_cannot_link=True),
    )
    common = {
        "entity_id": 1,
        "points": np.zeros((1, 3), dtype=np.float32),
        "structural_region_ids": (9,),
        "has_boundary_context": True,
        "bounds_min": np.zeros(3),
        "bounds_max": np.ones(3),
    }
    first = {**common, "source_cropformer_id": 11}
    second = {**common, "entity_id": 2, "source_cropformer_id": 12}
    assert backend._same_frame_reuse_is_compatible(first, second)
    assert not backend._contested_parent_reuse_is_compatible(
        first, second, {101, 102}, {102, 103}
    )
    assert backend._contested_parent_reuse_is_compatible(
        first, second, {101}, {103}
    )
    same_source = {**second, "source_cropformer_id": 11}
    assert backend._contested_parent_reuse_is_compatible(
        first, same_source, {102}, {102}
    )
    assert backend.statistics()["cannot_link_pairs"] == 0


def test_distinct_cropformer_fragments_may_reuse_when_gmmap_surface_agrees():
    components = [
        make_native_component(32, -0.03, {7: (10.0, 3)}, sigma=0.01),
        make_native_component(33, 0.03, {7: (10.0, 3)}, sigma=0.01),
    ]
    backend = GMMapInstanceBackend(
        SpatialNativeMap(components),
        AssociationConfig(
            lock_threshold=0.2,
            strong_many_to_one_threshold=0.75,
            boundary_conditioned_reuse=True,
            reuse_max_aabb_gap_m=0.08,
        ),
    )
    observations = []
    for index, (x, crop_id) in enumerate(((-0.03, 31), (0.03, 32)), start=1):
        points = np.array([[x, 0.0, 2.0]], dtype=np.float32)
        context = LiftedEntity(
            index,
            np.array([[True]]),
            points,
            upstream_segment=SimpleNamespace(
                source_cropformer_id=crop_id, structural_region_ids=(5,)
            ),
        )
        observations.append((index, points, context))

    associations = backend._associate_entities(tuple(observations))

    assert [item.instance_id for item in associations] == [7, 7]
    assert backend.statistics()["strong_many_to_one_reuses"] == 1


def test_structure_fallback_fragments_use_local_3d_support_not_global_sigma():
    backend = GMMapInstanceBackend(
        SpatialNativeMap([]),
        AssociationConfig(
            boundary_conditioned_reuse=True,
            reuse_max_aabb_gap_m=0.08,
        ),
    )
    first = {
        "source_cropformer_id": 1,
        "structural_region_ids": (),
        "has_boundary_context": True,
        "bounds_min": np.array([0.0, 0.0, 0.0]),
        "bounds_max": np.array([0.1, 0.1, 0.1]),
    }
    local = {
        "source_cropformer_id": 2,
        "structural_region_ids": (),
        "has_boundary_context": True,
        "bounds_min": np.array([0.15, 0.0, 0.0]),
        "bounds_max": np.array([0.25, 0.1, 0.1]),
    }
    remote = dict(local)
    remote["bounds_min"] = np.array([1.0, 0.0, 0.0])
    remote["bounds_max"] = np.array([1.1, 0.1, 0.1])

    assert backend._same_frame_reuse_is_compatible(local, first)
    assert not backend._same_frame_reuse_is_compatible(remote, first)


def test_online_track_stabilizer_is_causal_and_merges_after_frozen_consensus():
    backend = GMMapInstanceBackend(
        SpatialNativeMap([]),
        AssociationConfig(
            online_track_stabilization=True,
            online_track_min_positive_frames=3,
        ),
    )
    backend._instances = {
        1: InstanceState(
            1,
            component_ids=[1],
            centroid_xyz=np.array([0.0, 0.0, 2.0]),
            bounds_min_xyz=np.array([-0.2, -0.1, 1.9]),
            bounds_max_xyz=np.array([0.0, 0.1, 2.1]),
        ),
        2: InstanceState(
            2,
            component_ids=[2],
            centroid_xyz=np.array([0.1, 0.0, 2.0]),
            bounds_min_xyz=np.array([0.0, -0.1, 1.9]),
            bounds_max_xyz=np.array([0.2, 0.1, 2.1]),
        ),
    }
    prediction = np.concatenate(
        (np.ones(100, np.uint32), np.full(100, 2, np.uint32))
    ).reshape(1, -1)
    entity_map = np.full(prediction.shape, 7, np.int32)

    for frame_id in range(2):
        output = backend._stabilize_raycast_tracks(
            SimpleNamespace(frame_id=frame_id, entity_masks=entity_map), prediction
        )
        assert set(np.unique(output)) == {1, 2}
    output = backend._stabilize_raycast_tracks(
        SimpleNamespace(frame_id=2, entity_masks=entity_map), prediction
    )

    assert set(np.unique(output)) == {1}
    assert backend._resolve_instance(2) == 1
    assert backend.statistics()["online_track_accepted_merges"] == 1


def test_online_track_raw_cropformer_boundary_blocks_geometry_union_merge():
    backend = GMMapInstanceBackend(
        SpatialNativeMap([]),
        AssociationConfig(
            online_track_stabilization=True,
            online_track_min_positive_frames=2,
            online_track_raw_boundary_constraints=True,
        ),
    )
    backend._instances = {
        1: InstanceState(
            1,
            component_ids=[1],
            centroid_xyz=np.array([0.0, 0.0, 2.0]),
            bounds_min_xyz=np.array([-0.2, -0.1, 1.9]),
            bounds_max_xyz=np.array([0.0, 0.1, 2.1]),
        ),
        2: InstanceState(
            2,
            component_ids=[2],
            centroid_xyz=np.array([0.1, 0.0, 2.0]),
            bounds_min_xyz=np.array([0.0, -0.1, 1.9]),
            bounds_max_xyz=np.array([0.2, 0.1, 2.1]),
        ),
    }
    prediction = np.concatenate(
        (np.ones(100, np.uint32), np.full(100, 2, np.uint32))
    ).reshape(1, -1)
    geometry_fused = np.full(prediction.shape, 7, np.int32)
    raw_cropformer = np.concatenate(
        (np.full(100, 10, np.int32), np.full(100, 11, np.int32))
    ).reshape(1, -1)
    frame = SimpleNamespace(
        frame_id=0,
        entity_masks=geometry_fused,
        constraint_masks=raw_cropformer,
    )
    backend._stabilize_raycast_tracks(frame, prediction)
    frame.frame_id = 1
    output = backend._stabilize_raycast_tracks(frame, prediction)

    assert set(np.unique(output)) == {1, 2}
    assert backend.statistics()["online_track_accepted_merges"] == 0


def test_delayed_multi_view_coassociation_merges_oversegmented_objects():
    components = [
        make_native_component(25, -0.03, {1: (10.0, 3)}, sigma=0.1),
        make_native_component(26, 0.03, {2: (10.0, 3)}, sigma=0.1),
    ]
    backend = GMMapInstanceBackend(
        SpatialNativeMap(components),
        AssociationConfig(
            relative_component_support=0.0,
            global_one_to_one=False,
            merge_min_score=0.20,
            merge_min_combined_score=0.80,
            merge_observations=2,
        ),
    )
    backend._instances[1] = InstanceState(1)
    backend._instances[2] = InstanceState(2)
    backend.update_semantics(1, np.array([1.0, 0.0], np.float32), 1.0)
    backend.update_semantics(2, np.array([0.0, 1.0], np.float32), 1.0)
    observation = ((1, np.array([[0.0, 0.0, 2.0]], dtype=np.float32)),)

    backend._associate_entities(observation)
    backend._associate_entities(observation)

    assert backend._resolve_instance(2) == 1
    assert sorted(backend.instances()) == [1]
    np.testing.assert_allclose(
        backend.instances()[1].semantic_embedding,
        np.array([1.0, 1.0]) / np.sqrt(2.0),
    )
    backend.update_semantics(2, np.array([1.0, 0.0], np.float32), 1.0)
    assert backend.instances()[1].semantic_weight == 3.0
    assert backend.statistics()["instance_merges"] == 1


def test_view_consensus_negative_evidence_blocks_adjacent_object_merge():
    backend = GMMapInstanceBackend(
        SpatialNativeMap([]),
        AssociationConfig(merge_observations=3, merge_consensus_ratio=0.75),
    )
    backend._instances[1] = InstanceState(1)
    backend._instances[2] = InstanceState(2)
    backend._merge_pair_counts[(1, 2)] = 3
    for _ in range(3):
        backend._observe_merge_conflicts([1, 2])
    backend._apply_consensus_merges()

    assert backend._resolve_instance(1) != backend._resolve_instance(2)
    assert backend.statistics()["merge_consensus_rejections"] == 1


def test_ambiguous_large_component_gets_no_cross_mask_evidence():
    component = make_native_component(31, 0.0, sigma=1.0)
    native = SpatialNativeMap([component])
    backend = GMMapInstanceBackend(
        native, AssociationConfig(component_ambiguity_ratio=1.25)
    )
    associations = backend._associate_entities(
        (
            (1, np.array([[-0.05, 0.0, 2.0]], dtype=np.float32)),
            (2, np.array([[0.05, 0.0, 2.0]], dtype=np.float32)),
        )
    )
    assert all(not item.component_votes for item in associations)
    assert component["instance_evidence"] == {}
    assert backend.statistics()["ambiguous_component_rejections"] == 2


def test_ambiguous_large_component_is_split_by_instance_spatial_anchors():
    native = FakeNativeMap()
    backend = GMMapInstanceBackend(
        native,
        AssociationConfig(
            component_ambiguity_ratio=1.25,
            spatial_anchors_enabled=True,
            spatial_anchor_voxel_m=0.06,
            spatial_anchor_min_points=4,
            spatial_anchor_min_decode_observations=1,
        ),
    )
    left = np.array(
        [[-0.16, 0.01, 2.0], [-0.16, 0.02, 2.0],
         [-0.15, 0.01, 2.0], [-0.15, 0.02, 2.0]],
        dtype=np.float32,
    )
    right = np.array(
        [[0.15, 0.01, 2.0], [0.15, 0.02, 2.0],
         [0.16, 0.01, 2.0], [0.16, 0.02, 2.0]],
        dtype=np.float32,
    )

    results = backend._associate_entities(((1, left), (2, right)))

    assert results[0].instance_id != results[1].instance_id
    assert native.component["instance_evidence"] == {}
    labels = backend.label_points(np.array([left[0], right[0]], dtype=np.float32))
    np.testing.assert_array_equal(
        labels, [results[0].instance_id, results[1].instance_id]
    )
    statistics = backend.statistics()
    assert statistics["spatial_anchor_count"] == 2
    assert statistics["spatial_anchor_ambiguous_components"] == 1


def test_ambiguous_large_component_creates_adaptive_native_detail_gaussians():
    native = FakeNativeMap()
    backend = GMMapInstanceBackend(
        native,
        AssociationConfig(
            component_ambiguity_ratio=1.25,
            conflict_detail_enabled=True,
            conflict_detail_min_points=4,
            conflict_detail_max_children_per_parent=2,
            conflict_detail_max_components_per_frame=8,
        ),
    )
    left = np.array(
        [[-0.30, -0.05, 2.0], [-0.25, 0.0, 2.0],
         [-0.20, 0.05, 2.0], [-0.15, 0.0, 2.0]], dtype=np.float32
    )
    right = np.array(
        [[0.15, -0.05, 2.0], [0.20, 0.0, 2.0],
         [0.25, 0.05, 2.0], [0.30, 0.0, 2.0]], dtype=np.float32
    )

    results = backend._associate_entities(((1, left), (2, right)))

    assert results[0].instance_id != results[1].instance_id
    inserted = native.added_instance_detail_components
    means, covariances, counts, ids, weights, observations, top_k = inserted
    assert means.shape == (2, 3)
    assert covariances.shape == (2, 3, 3)
    assert np.all(counts == 4)
    assert set(ids.tolist()) == {results[0].instance_id, results[1].instance_id}
    assert np.all(weights > 0)
    assert np.all(observations == 1)
    assert top_k == backend.config.top_k
    assert not backend._spatial_anchors
    assert backend.statistics()["conflict_detail_components_added"] == 2


def test_conflict_detail_requires_repeated_pair_confirmation():
    native = FakeNativeMap()
    backend = GMMapInstanceBackend(
        native,
        AssociationConfig(
            conflict_detail_enabled=True,
            conflict_detail_min_points=4,
            conflict_detail_max_children_per_parent=2,
            conflict_detail_min_confirmations=3,
            conflict_detail_min_instance_observations=2,
        ),
    )
    points = np.array(
        [[-0.30, -0.05, 2.0], [-0.25, 0.0, 2.0],
         [-0.20, 0.05, 2.0], [-0.15, 0.0, 2.0],
         [0.15, -0.05, 2.0], [0.20, 0.0, 2.0],
         [0.25, 0.05, 2.0], [0.30, 0.0, 2.0]], dtype=np.float32
    )
    component = backend._component_from_native(native.component)
    backend._instance_association_observations[7] = 1
    assert not backend._prepare_conflict_detail_components(7, points, [component])
    backend._instance_association_observations[7] = 2
    assert not backend._prepare_conflict_detail_components(7, points, [component])
    assert not backend._prepare_conflict_detail_components(7, points, [component])
    records = backend._prepare_conflict_detail_components(7, points, [component])
    assert len(records) == 2
    backend._insert_conflict_detail_components(records)
    assert not backend._prepare_conflict_detail_components(7, points, [component])


def test_spatial_anchor_locally_overrides_top1_without_shrinking_large_body(tmp_path):
    native = FakeNativeMap()
    native.evidence[1] = (20.0, 5)
    backend = GMMapInstanceBackend(
        native,
        AssociationConfig(
            spatial_anchors_enabled=True,
            spatial_anchor_voxel_m=0.06,
            spatial_anchor_min_points=4,
            spatial_anchor_min_decode_observations=1,
        ),
    )
    component = backend._component_from_native(native.component)
    detail = np.array(
        [[0.15, 0.01, 2.0], [0.15, 0.02, 2.0],
         [0.16, 0.01, 2.0], [0.16, 0.02, 2.0]],
        dtype=np.float32,
    )
    backend._upsert_spatial_anchors(2, detail, [component], frame_id=7)

    labels = backend.label_points(
        np.array([[0.0, 0.0, 2.0], [0.155, 0.015, 2.0]], dtype=np.float32)
    )
    np.testing.assert_array_equal(labels, [1, 2])
    assert np.allclose(native.component["covariance"], np.eye(3) * 0.04)

    artifacts = backend.save_artifacts(tmp_path)
    table = np.load(tmp_path / "object_table.npz")
    assert int(table["format_version"][0]) == 9
    assert table["anchor_ids"].shape == (1,)
    assert table["semantic_embeddings"].shape[1] == 0
    assert artifacts["object_table_serialized"] > 0
    assert backend.memory_breakdown()["spatial_instance_anchors"] > 0


def test_boundary_sigma_gate_is_scale_adaptive_not_global_shrink():
    backend = GMMapInstanceBackend(
        SpatialNativeMap([]),
        AssociationConfig(
            max_mahalanobis_squared=4.0,
            boundary_large_sigma_m=0.12,
            boundary_support_sigma_scale=0.75,
        ),
    )
    large = backend._component_from_native(
        make_native_component(41, 0.0, sigma=0.20, boundary=1.0)
    )
    small = backend._component_from_native(
        make_native_component(42, 0.0, sigma=0.05, boundary=1.0)
    )
    interior = backend._component_from_native(
        make_native_component(43, 0.0, sigma=0.20, boundary=0.0)
    )
    assert backend._support_mahalanobis_squared(large) == 2.25
    assert backend._support_mahalanobis_squared(small) == 4.0
    assert backend._support_mahalanobis_squared(interior) == 4.0


def test_surface_label_support_can_be_wider_than_association_gate():
    component = make_native_component(
        44, 0.0, {7: (10.0, 3)}, sigma=0.20, boundary=1.0
    )
    conservative = GMMapInstanceBackend(
        SpatialNativeMap([component]),
        AssociationConfig(
            max_mahalanobis_squared=4.0,
            boundary_large_sigma_m=0.12,
            boundary_support_sigma_scale=0.75,
            surface_label_boundary_support_sigma_scale=0.75,
        ),
    )
    wider_surface = GMMapInstanceBackend(
        SpatialNativeMap([component]),
        AssociationConfig(
            max_mahalanobis_squared=4.0,
            boundary_large_sigma_m=0.12,
            boundary_support_sigma_scale=0.75,
            surface_label_boundary_support_sigma_scale=1.0,
        ),
    )
    point_at_1_8_sigma = np.array([[0.36, 0.0, 2.0]], dtype=np.float32)

    np.testing.assert_array_equal(conservative.label_points(point_at_1_8_sigma), [0])
    np.testing.assert_array_equal(wider_surface.label_points(point_at_1_8_sigma), [7])
    assert wider_surface._support_mahalanobis_squared(
        wider_surface._component_from_native(component)
    ) == 2.25


def test_boundary_adaptive_cuts_only_native_depth_and_marks_occupied_component():
    native = FakeNativeMap()
    backend = GMMapInstanceBackend(
        native,
        AssociationConfig(
            boundary_adaptive=True,
            boundary_depth_absolute_m=1.0,
            boundary_depth_relative=1.0,
            boundary_normal_cosine=0.0,
            boundary_mark_radius_px=1,
        ),
    )
    frame = make_frame()
    labels = frame.entity_masks.copy()
    labels[:, 2] = 2
    frame = FrameInput(
        frame_id=frame.frame_id,
        rgb=frame.rgb,
        depth_m=frame.depth_m.copy(),
        world_from_camera=frame.world_from_camera,
        intrinsics=frame.intrinsics,
        entity_masks=labels,
        entities=frame.entities,
    )
    backend.integrate(frame)

    assert np.all(frame.depth_m == 2.0), "controlled RGB-D input was mutated"
    assert np.count_nonzero(native.last_depth == 0.0) == 6
    assert native.boundary_strength == {11: 1.0}
    statistics = backend.statistics()
    assert statistics["boundary_adaptive"] == 1
    assert statistics["boundary_pixels_total"] == 6
    assert statistics["boundary_component_marks"] == 1


def test_boundary_detail_total_cap_counts_components_not_mask_groups():
    native = FakeNativeMap()
    backend = GMMapInstanceBackend(
        native,
        AssociationConfig(
            boundary_adaptive=True,
            boundary_detail_voxel_m=10.0,
            boundary_detail_min_points=3,
            boundary_detail_max_components=8,
            boundary_detail_max_total_components=1,
        ),
    )
    source = make_frame()
    labels = source.entity_masks.copy()
    labels[:, 2] = 2
    pose = source.world_from_camera.copy()
    pose[:2, 3] = 1.0
    frame = FrameInput(
        frame_id=source.frame_id,
        rgb=source.rgb,
        depth_m=source.depth_m,
        world_from_camera=pose,
        intrinsics=source.intrinsics,
        entity_masks=labels,
        entities=source.entities,
    )

    backend._add_boundary_detail_components(
        frame, np.ones(frame.depth_m.shape, dtype=bool)
    )

    means, _, _ = native.added_boundary_components
    assert len(means) == 1
    assert backend.statistics()["boundary_detail_components_added"] == 1


def test_boundary_aware_graph_fills_holes_without_crossing_scale_or_label_edges():
    backend = GMMapInstanceBackend(
        GraphNativeMap(),
        AssociationConfig(
            graph_iterations=2,
            graph_k_neighbors=4,
            graph_radius_scale=4.0,
            graph_smoothness=1.0,
            graph_normal_cosine=0.9,
            graph_max_scale_ratio=4.0,
            graph_boundary_evidence=2.0,
        ),
    )
    backend._map_min = np.array([-1.0, -1.0, 1.0], dtype=np.float32)
    backend._map_max = np.array([1.0, 1.0, 3.0], dtype=np.float32)
    backend._refresh_graph_evidence()

    assert max(backend._graph_instance_evidence[2], key=backend._graph_instance_evidence[2].get) == 1
    assert max(backend._graph_instance_evidence[4], key=backend._graph_instance_evidence[4].get) == 2
    assert max(backend._graph_instance_evidence[5], key=backend._graph_instance_evidence[5].get) == 2
    assert backend._graph_filled_components == 1


def test_serialized_artifacts_account_native_and_object_table(tmp_path):
    native = FakeNativeMap()
    backend = GMMapInstanceBackend(native)
    backend.integrate(make_frame())
    backend.update_semantics(1, np.array([1.0, 0.0], dtype=np.float32), 1.0)
    sizes = backend.save_artifacts(tmp_path)
    assert sizes["native_map_serialized"] == 4
    assert sizes["object_table_serialized"] == (tmp_path / "object_table.npz").stat().st_size
    assert sizes["total_serialized"] == sum(
        sizes[key]
        for key in ("native_map_serialized", "object_table_serialized")
    )
    table = np.load(tmp_path / "object_table.npz")
    np.testing.assert_array_equal(table["instance_ids"], [1])
    np.testing.assert_array_equal(table["component_ids"], [11])


def test_raycast_uses_gaussian_evidence_without_tsdf_labels():
    native = FakeNativeMap()
    backend = GMMapInstanceBackend(native)
    frame = make_frame()
    backend.integrate(frame)
    labels = backend.raycast_instances(frame)
    assert labels.dtype == np.uint32
    assert labels.shape == frame.depth_m.shape
    assert np.all(labels == 1)
    surface_labels = backend.label_points(
        np.array([[0.0, 0.0, 2.0], [5.0, 5.0, 5.0]], dtype=np.float32)
    )
    np.testing.assert_array_equal(surface_labels, [1, 0])


def test_raycast_queries_only_current_depth_frustum_and_tight_support_box():
    native = SpatialNativeMap(
        [
            make_native_component(51, 0.0, {1: (10.0, 3)}, sigma=0.2),
            make_native_component(52, 10.0, {2: (10.0, 3)}, sigma=0.2),
        ]
    )
    backend = GMMapInstanceBackend(
        native,
        AssociationConfig(
            max_mahalanobis_squared=4.0,
            projection_sigma=0.0,
            projection_sigma_margin=0.05,
            raycast_frustum_margin_m=0.05,
        ),
    )
    backend._map_min = np.array([-1.0, -1.0, 1.0], dtype=np.float32)
    backend._map_max = np.array([11.0, 1.0, 3.0], dtype=np.float32)
    labels = backend.raycast_instances(make_frame())

    assert 2 not in labels
    assert native.last_query_bounds[1][0] < 1.0
    statistics = backend.statistics()
    assert statistics["raycast_candidates"] == 1
    assert statistics["raycast_labeled_candidates"] == 1
    assert statistics["raycast_bbox_pixels"] <= labels.size


def test_raycast_depth_gate_is_exact_and_skips_impossible_pixels():
    components = [
        make_native_component(61, 0.0, {1: (10.0, 3)}, sigma=0.1),
        make_native_component(62, 0.0, {2: (10.0, 3)}, sigma=0.1),
    ]
    components[1]["mean"][2] = 2.25
    components[1]["bounds_min"] = components[1]["mean"] - 0.3
    components[1]["bounds_max"] = components[1]["mean"] + 0.3
    frame = make_frame()
    without_gate = GMMapInstanceBackend(
        SpatialNativeMap(components),
        AssociationConfig(
            max_mahalanobis_squared=4.0,
            raycast_depth_gate=False,
        ),
    )
    with_gate = GMMapInstanceBackend(
        SpatialNativeMap(components),
        AssociationConfig(
            max_mahalanobis_squared=4.0,
            raycast_depth_gate=True,
        ),
    )
    for backend in (without_gate, with_gate):
        backend._map_min = np.array([-1.0, -1.0, 1.0], dtype=np.float32)
        backend._map_max = np.array([1.0, 1.0, 3.0], dtype=np.float32)
    expected = without_gate.raycast_instances(frame)
    actual = with_gate.raycast_instances(frame)
    np.testing.assert_array_equal(actual, expected)
    gated = with_gate.statistics()
    ungated = without_gate.statistics()
    assert gated["raycast_mahalanobis_pixels"] < ungated[
        "raycast_mahalanobis_pixels"
    ]


def test_full_gmmap_surface_and_fixed_knn_projection(tmp_path):
    native = FakeNativeMap()
    backend = GMMapInstanceBackend(native)
    backend.integrate(make_frame())
    points, labels = backend.sample_occupied_surface()
    assert points.shape == (FULL_SURFACE_SAMPLES_PER_COMPONENT, 3)
    np.testing.assert_array_equal(
        labels, np.ones(FULL_SURFACE_SAMPLES_PER_COMPONENT, dtype=np.uint32)
    )

    source_path = tmp_path / "instance_points.ply"
    backend.export_occupied_surface(source_path)
    target_vertices = np.empty(
        2, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")]
    )
    target_vertices["x"] = [points[0, 0], 5.0]
    target_vertices["y"] = [points[0, 1], 5.0]
    target_vertices["z"] = [points[0, 2], 5.0]
    target_path = tmp_path / "target.ply"
    PlyData([PlyElement.describe(target_vertices, "vertex")]).write(target_path)
    output_path = tmp_path / "projected.ply"
    statistics = project_instance_points_to_target(
        source_path, target_path, output_path, distance_threshold_m=0.05
    )
    output = PlyData.read(output_path)
    np.testing.assert_array_equal(output["vertex"]["label"], [1, 0])
    assert statistics["matched_vertices"] == 1


class FakeGsmNode:
    def __init__(self):
        self.inserted = []
        self.integrated = 0

    def insertSegmentsOpen(self, *args):
        self.inserted.append(args)

    def integrateFrame(self):
        self.integrated += 1

    def frameInstanceAssociations(self, count_threshold_factor=0.1):
        assert count_threshold_factor == 0.1
        return {
            "schema_version": 2,
            "segment_superpoint_labels": [5],
            "segment_global_instance_ids": [9],
            "label_instance_assignments": [(5, 9)],
            "valid_label_instance_assignments": [(5, 9)],
            "superpoint_merges": [],
            "instance_redirects": [],
            "instance_split_conflicts": [],
        }

    def raycastInstancePredictions(self, pose, entity_masks, depth):
        return np.where(entity_masks > 0, 9, 0).astype(np.uint16)

    def mapStatistics(self):
        return {
            "tsdf_blocks": 2,
            "label_blocks": 2,
            "total_accounted_bytes": 4096,
        }

    def saveMapState(self, path):
        with open(path, "wb") as output:
            output.write(b"ovi-state")
        return {
            "map_state_bytes": 9,
            "map_state_format": "ovi_tsdf_label_v1_full_votes",
            "map_state_path": str(path),
        }


def test_ovi_reference_adapter_preserves_official_segment_call():
    frame = make_frame()
    segment = SimpleNamespace(
        points=np.zeros((1, 3), dtype=np.float32),
        box_points=np.zeros((1, 3), dtype=np.float32),
        instance_label=1,
        class_label=0,
        sem_feat=np.zeros(1, dtype=np.float32),
        inst_confidence=1.0,
        overlap_ratio=1.0,
        is_thing=True,
        segment_label=1,
    )
    frame = FrameInput(
        frame_id=frame.frame_id,
        rgb=frame.rgb,
        depth_m=frame.depth_m,
        world_from_camera=frame.world_from_camera,
        intrinsics=frame.intrinsics,
        entity_masks=frame.entity_masks,
        entities=(
            LiftedEntity(
                1,
                frame.entity_masks > 0,
                segment.points,
                upstream_segment=segment,
            ),
        ),
    )
    node = FakeGsmNode()
    backend = OviTsdfBackend(node)
    backend.integrate(frame)
    labels = backend.raycast_instances(frame)
    assert node.integrated == 1
    assert len(node.inserted) == 1
    assert np.all(labels == 9)
    assert 9 in backend.instances()
    assert backend.frame_instance_associations()["segment_global_instance_ids"] == [9]


def test_ovi_reference_adapter_accounts_and_serializes_map(tmp_path):
    backend = OviTsdfBackend(FakeGsmNode())
    backend._instances[9] = InstanceState(9)
    backend.update_semantics(9, np.array([1.0, 0.0], np.float32), 2.0)
    statistics = backend.statistics()
    assert statistics["tsdf_blocks"] == 2
    assert statistics["objects"] == 1
    assert backend.memory_breakdown()["tsdf_label_layers"] == 4096
    sizes = backend.save_artifacts(tmp_path)
    assert sizes["native_map_serialized"] == 9
    assert sizes["total_serialized"] == (
        (tmp_path / "map.ovi_tsdf").stat().st_size
        + (tmp_path / "object_table.npz").stat().st_size
    )
    table = np.load(tmp_path / "object_table.npz")
    np.testing.assert_array_equal(table["instance_ids"], [9])
    np.testing.assert_allclose(table["semantic_embeddings"], [[1.0, 0.0]])


def test_reversible_partition_activates_rolls_back_and_revises_without_geometry_change(
    tmp_path,
):
    native = FakeNativeMap()
    native.evidence[1] = (20.0, 5)
    backend = GMMapInstanceBackend(
        native,
        AssociationConfig(
            reversible_partitions_enabled=True,
            partition_min_points=4,
            partition_activation_observations=2,
            partition_rollback_contradictions=2,
        ),
    )
    component = backend._component_from_native(native.component)
    detail = np.array(
        [[0.15, 0.01, 2.0], [0.15, 0.02, 2.0],
         [0.16, 0.01, 2.0], [0.16, 0.02, 2.0]], np.float32
    )
    for frame_id in (0, 1):
        backend._current_partition_view_key = frame_id
        observed = {}
        backend._observe_evidence_partition(2, detail, [component], frame_id, observed)
        backend._finalize_partition_observations(frame_id, observed)

    active = backend._active_partition_children()
    assert len(active) == 1
    first_child_id = active[0].child_id
    np.testing.assert_array_equal(
        backend.label_points(
            np.array([[0.0, 0.0, 2.0], [0.155, 0.015, 2.0]], np.float32)
        ),
        [1, 2],
    )
    np.testing.assert_allclose(native.component["covariance"], np.eye(3) * 0.04)

    for frame_id in (2, 3):
        observed = {}
        backend._observe_existing_partition_support(
            1, detail, [(component, 1.0)], observed
        )
        backend._finalize_partition_observations(frame_id, observed)
    assert not backend._active_partition_children()
    assert backend._evidence_partition_children[first_child_id].state == "rolled_back"

    for frame_id in (4, 5):
        backend._current_partition_view_key = frame_id
        observed = {}
        backend._observe_evidence_partition(2, detail, [component], frame_id, observed)
        backend._finalize_partition_observations(frame_id, observed)
    revised = backend._active_partition_children()
    assert len(revised) == 1
    assert revised[0].child_id != first_child_id
    assert revised[0].revision == 2
    backend.save_artifacts(tmp_path)
    table = np.load(tmp_path / "object_table.npz")
    np.testing.assert_array_equal(table["partition_revisions"], [1, 2])
    np.testing.assert_array_equal(table["partition_states"], [2, 1])
    assert table["semantic_embeddings"].shape[1] == 0


def test_reversible_partition_follows_native_fuse_and_remove_lineage():
    native = FakeNativeMap()
    native.evidence[1] = (10.0, 2)
    backend = GMMapInstanceBackend(
        native,
        AssociationConfig(
            reversible_partitions_enabled=True,
            partition_min_points=4,
            partition_activation_observations=1,
        ),
    )
    component = backend._component_from_native(backend._map.component)
    points = np.array(
        [[0.01, 0.01, 2.0], [0.01, 0.02, 2.0],
         [0.02, 0.01, 2.0], [0.02, 0.02, 2.0]], np.float32
    )
    observed = {}
    backend._current_partition_view_key = 0
    backend._observe_evidence_partition(3, points, [component], 0, observed)
    backend._map.component["component_id"] = 21
    backend._apply_partition_lineage_events(
        [{"operation": 1, "kind": 0, "result_id": 21, "sources": ((11, 1.0),)}]
    )
    child = backend._active_partition_children()[0]
    assert child.parent_component_id == 21
    backend._apply_partition_lineage_events(
        [{"operation": 2, "kind": 0, "result_id": 0, "sources": ((21, 1.0),)}]
    )
    assert child.state == "rolled_back"
    assert backend.statistics()["partition_lineage_migrations"] == 1
    assert backend.statistics()["partition_lineage_rollbacks"] == 1


def test_free_gaussian_cannot_own_reversible_instance_partition():
    backend = GMMapInstanceBackend(
        FakeNativeMap(),
        AssociationConfig(
            reversible_partitions_enabled=True,
            partition_min_points=4,
        ),
    )
    raw = dict(backend._map.component)
    raw["is_free"] = True
    component = backend._component_from_native(raw)
    points = np.zeros((4, 3), dtype=np.float32)
    try:
        backend._observe_evidence_partition(1, points, [component], 0, {})
    except RuntimeError as error:
        assert "free Gaussian" in str(error)
    else:
        raise AssertionError("free Gaussian accepted instance evidence partition")


def test_partition_is_decode_only_and_keeps_track_identity_stable():
    native = FakeNativeMap()
    backend = GMMapInstanceBackend(
        native,
        AssociationConfig(
            lock_threshold=.2, track_first_enabled=True,
            track_first_window=2, reversible_partitions_enabled=True,
            partition_min_points=3, partition_activation_observations=1,
        ),
    )
    first = make_frame()
    second = FrameInput(1, first.rgb, first.depth_m, first.world_from_camera,
                        first.intrinsics, first.entity_masks, first.entities)
    assert backend.integrate(first)[0].instance_id == 1
    assert native.evidence == {}, "tentative track polluted native Gaussian evidence"
    assert backend.integrate(second)[0].instance_id == 1
    assert 1 in native.evidence, "committed track did not flush buffered evidence"
    # A malicious active decoder child for another ID must not enter
    # association and cannot change the causal track identity.
    backend._evidence_partition_children[99] = _active_partition(99, 2, [0., 0., 2.])
    backend._invalidate_partition_index()
    third = FrameInput(2, first.rgb, first.depth_m, first.world_from_camera,
                       first.intrinsics, first.entity_masks, first.entities)
    assert backend.integrate(third)[0].instance_id == 1
    native_only = backend.prepare_association_prediction(third)
    assert not np.any(native_only == 2), "decode-only partition leaked into native projection"


def test_partition_pair_retains_spatially_disjoint_modes():
    backend = GMMapInstanceBackend(
        FakeNativeMap(),
        AssociationConfig(reversible_partitions_enabled=True, partition_min_points=3),
    )
    backend._evidence_partition_children = {
        1: _active_partition(1, 4, [0., 0., 2.]),
        2: _active_partition(2, 4, [1., 0., 2.]),
    }
    for child in backend._evidence_partition_children.values():
        child.parent_component_id = 11
    backend._rebuild_partition_pair_index()
    assert backend._partition_modes[(11, 4)] == [1, 2]


def _active_partition(child_id, instance_id, mean):
    return EvidencePartitionChild(
        child_id=child_id,
        parent_component_id=child_id,
        instance_id=instance_id,
        mean_xyz=np.asarray(mean, dtype=np.float64),
        covariance_xyz=np.eye(3, dtype=np.float64) * 0.0025,
        evidence_weight=10.0,
        positive_observations=3,
        contradiction_observations=0,
        consecutive_positive=3,
        consecutive_contradictions=0,
        revision=1,
        state="active",
        last_observed_frame=0,
    )


@pytest.mark.parametrize("child_count", [500, 1100])
def test_partition_index_matches_bruteforce_without_decoder_gates(child_count):
    backend = GMMapInstanceBackend(
        FakeNativeMap(),
        AssociationConfig(
            reversible_partitions_enabled=True,
            partition_decode_min_likelihood=0.0,
            partition_override_margin=0.0,
        ),
    )
    for child_id in range(1, child_count + 1):
        backend._evidence_partition_children[child_id] = _active_partition(
            child_id, (child_id % 7) + 1,
            ((child_id % 35) * 0.08, (child_id // 35) * 0.08, 2.0),
        )
    backend._invalidate_partition_index()
    grid = np.stack(np.meshgrid(
        np.linspace(-0.1, 2.8, 141), np.linspace(-0.1, 2.6, 113), [2.0],
        indexing="ij",
    ), axis=-1).reshape(-1, 3)
    initial = np.full(len(grid), 99, dtype=np.uint32)
    indexed = backend._label_with_evidence_partitions(grid, initial)
    brute_scores = np.zeros(len(grid), dtype=np.float64)
    brute_labels = initial.copy()
    for child in sorted(backend._evidence_partition_children.values(), key=lambda x: x.child_id):
        score = backend._partition_likelihood(child, grid)
        update = score > brute_scores
        brute_scores[update] = score[update]
        brute_labels[update] = child.instance_id
    np.testing.assert_array_equal(indexed, brute_labels)


def test_partition_index_invalidates_after_lineage_and_excludes_rolled_back_children():
    backend = GMMapInstanceBackend(
        FakeNativeMap(), AssociationConfig(
            reversible_partitions_enabled=True,
            partition_world_reparent=True,
        )
    )
    first = _active_partition(1, 1, [0.0, 0.0, 2.0])
    second = _active_partition(2, 2, [3.0, 0.0, 2.0])
    backend._evidence_partition_children = {1: first, 2: second}
    assert [child.child_id for child in backend._active_partition_children()] == [1, 2]
    backend._apply_partition_lineage_events([
        {"operation": 1, "kind": 0, "result_id": 11, "sources": ((1, 1.0),)},
        {"operation": 2, "kind": 0, "result_id": 0, "sources": ((2, 1.0),)},
    ])
    active = backend._active_partition_children()
    assert [child.child_id for child in active] == [1]
    assert active[0].parent_component_id == 11
    assert second.state == "rolled_back"


def test_partition_remove_reparents_to_surviving_world_support():
    backend = GMMapInstanceBackend(
        FakeNativeMap(), AssociationConfig(
            reversible_partitions_enabled=True,
            partition_world_reparent=True,
        )
    )
    child = _active_partition(2, 2, [0.03, 0.0, 2.0])
    backend._evidence_partition_children = {2: child}
    backend._apply_partition_lineage_events([
        {"operation": 2, "kind": 0, "result_id": 0, "sources": ((2, 1.0),)},
    ])
    assert child.state == "active"
    assert child.parent_component_id == 11
    assert backend.statistics()["partition_lineage_reparents"] == 1


def test_sparse_semantic_modes_are_decode_only_and_reject_free_support():
    backend = GMMapInstanceBackend(
        FakeNativeMap(), AssociationConfig(
            sparse_semantic_modes=True,
            sparse_semantic_minimum_views=1,
            sparse_semantic_maximum_modes_per_object_class=2,
            sparse_semantic_override_minimum_score=0.4,
            sparse_semantic_override_margin=0.1,
        )
    )
    points = np.asarray([
        [0.95, -0.03, 0.0], [0.95, 0.03, 0.0],
        [1.05, -0.03, 0.0], [1.05, 0.03, 0.0],
    ], np.float32)
    objects = np.ones(4, np.uint32)
    backend.observe_sparse_semantic_modes(
        points, objects, np.full((4, 1), 3, np.uint16),
        np.full((4, 1), 0.9, np.float32), np.ones(4, bool), view_key=1,
    )
    # Free samples are counted and cannot create a second local class mode.
    backend.observe_sparse_semantic_modes(
        points, objects, np.full((4, 1), 4, np.uint16),
        np.full((4, 1), 0.9, np.float32), np.zeros(4, bool), view_key=2,
    )
    query = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], np.float32)
    decoded = backend.decode_sparse_semantic_modes(
        query, np.ones(2, np.uint32), {1: 2}
    )
    assert decoded.tolist() == [2, 3]
    stats = backend.statistics()
    assert stats["semantic_mode_free_rejections"] == 4
    assert stats["semantic_mode_components"] > 0
