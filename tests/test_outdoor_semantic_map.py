import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial import cKDTree

from gmmapro.outdoor import (
    GeometryView,
    GaussianSemanticConfig,
    GaussianSemanticMap,
    SemanticFrame,
    SemanticPrediction,
    SparseVoxelSemanticMap,
    TartanGroundDataset,
    TartanGroundDatasetConfig,
    aggregate_rayfronts_voxel_labels,
    align_prediction_knn,
    semantic_metrics,
)
from gmmapro.outdoor.semantic_map import _LocalSemanticMode, depth_to_world
from gmmapro.outdoor.proposals import OutdoorProposalFrame, save_proposal_frame
from gmmapro.outdoor.segmentation import (
    HybridLightweightSemanticProvider,
    KeyframeSemanticProvider,
    ProposalCLIPSemanticProvider,
)


def _load_radseg_cache_helper():
    import importlib.util

    path = (
        Path(__file__).parents[1] / "scripts" / "generate-tartanground-radseg-cache.py"
    )
    spec = importlib.util.spec_from_file_location("radseg_cache_generator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.radseg_prediction


def test_radseg_cache_output_is_low_dimensional_and_ignore_is_zero_confidence():
    convert = _load_radseg_cache_helper()
    probability = np.asarray(
        [
            [[0.0, 0.0], [0.0, 0.0]],
            [[0.8, 0.1], [0.2, 0.4]],
            [[0.2, 0.9], [0.8, 0.6]],
        ],
        np.float32,
    )
    labels, confidence, topk_labels, topk_confidence = convert(
        probability, np.asarray([[1, 2], [0, 2]], np.int64), 2
    )
    assert labels.dtype == np.uint16
    assert confidence.dtype == np.float32
    assert np.array_equal(labels, [[1, 2], [0, 2]])
    assert np.allclose(confidence, [[0.8, 0.9], [0.0, 0.6]])
    assert np.array_equal(topk_labels[0, 0], [1, 2])
    assert np.allclose(topk_confidence[0, 0], [0.8, 0.2])
    assert np.allclose(topk_confidence[1, 0], [0.0, 0.0])


def test_radseg_cache_output_rejects_invalid_class_id():
    convert = _load_radseg_cache_helper()
    with pytest.raises(ValueError, match="out-of-range"):
        convert(np.ones((2, 1, 1), np.float32), np.asarray([[2]]), 1)


def test_topk_semantic_evidence_is_fused_without_replacing_causal_top1():
    labels = np.ones((4, 4), np.uint16)
    confidence = np.full((4, 4), 0.6, np.float32)
    topk_labels = np.stack((labels, np.full_like(labels, 2)), axis=-1)
    topk_confidence = np.stack((confidence, np.full_like(confidence, 0.4)), axis=-1)
    prediction = SemanticPrediction(labels, confidence, topk_labels, topk_confidence)
    selected_labels, selected_confidence = prediction.evidence(np.ones((4, 4), bool))
    assert selected_labels.shape == (16, 2)
    assert np.all(selected_labels[:, 0] == 1)
    assert np.all(selected_labels[:, 1] == 2)
    assert np.allclose(selected_confidence[0], [0.6, 0.4])

    voxel = SparseVoxelSemanticMap(voxel_m=10.0, semantic_stride=1)
    voxel.integrate(frame(labels), prediction)
    table = next(iter(voxel._evidence.values()))
    assert table[1] > table[2] > 0.0


def test_top1_semantic_evidence_preserves_boolean_pixel_order_and_shape():
    labels = np.asarray([[1, 2, 3], [4, 5, 6]], np.uint16)
    confidence = labels.astype(np.float32) / 10.0
    valid = np.asarray([[True, False, True], [False, True, False]])
    selected_labels, selected_confidence = SemanticPrediction(
        labels, confidence
    ).evidence(valid)
    assert selected_labels.shape == (3, 1)
    assert selected_confidence.shape == (3, 1)
    assert selected_labels[:, 0].tolist() == [1, 3, 5]
    assert np.allclose(selected_confidence[:, 0], [0.1, 0.3, 0.5])


def test_rayfronts_protocol_voxelization_rounds_and_breaks_ties_by_class_id():
    xyz, labels, confidence = aggregate_rayfronts_voxel_labels(
        np.asarray([[0.10, 0.0, 0.0], [0.20, 0.0, 0.0], [0.51, 0.0, 0.0]]),
        np.asarray([2, 1, 3], np.uint16),
        np.ones(3),
        1.0,
    )
    assert np.array_equal(xyz, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert labels.tolist() == [1, 3]
    assert np.allclose(confidence, [0.5, 1.0])


def test_topk_semantic_prediction_rejects_misaligned_arrays():
    with pytest.raises(ValueError, match="invalid shape"):
        SemanticPrediction(
            np.ones((2, 2), np.uint16),
            np.ones((2, 2), np.float32),
            np.ones((2, 2), np.uint16),
            np.ones((2, 2), np.float32),
        )


def frame(labels=None):
    depth = np.full((4, 4), 2.0, np.float32)
    return SemanticFrame(
        frame_id=0,
        rgb=np.zeros((4, 4, 3), np.uint8),
        depth_m=depth,
        world_from_camera=np.eye(4, dtype=np.float32),
        intrinsics=np.asarray(
            [[4.0, 0.0, 1.5], [0.0, 4.0, 1.5], [0.0, 0.0, 1.0]],
            np.float32,
        ),
        ground_truth_labels=labels,
    )


class FakeNativeMap:
    def __init__(self):
        self.events = []
        self.integrations = 0
        self.query_calls = 0
        self.components = [
            {
                "component_id": 10,
                "mean": np.asarray([0.0, 0.0, 2.0], np.float32),
                "covariance": np.eye(3, dtype=np.float32) * 0.25,
                "is_free": False,
            }
        ]
        self.free = [
            {
                "component_id": 99,
                "mean": np.asarray([0.0, 0.0, 1.0], np.float32),
                "covariance": np.eye(3, dtype=np.float32),
                "is_free": True,
            }
        ]

    def integrate_depth(self, depth, pose):
        self.integrations += 1

    def query_components(self, lower, upper, occupied):
        self.query_calls += 1
        return list(self.components if occupied else self.free)

    def drain_lineage_events(self):
        events, self.events = self.events, []
        return events

    def component_statistics(self):
        return {"occupied_components": len(self.components), "free_components": 1}

    def byte_accounting(self):
        return {"total_accounted": 123}

    def save(self, path):
        Path(path).write_bytes(b"native")


def test_gaussian_semantics_are_external_occupied_only_and_lineage_migrates(tmp_path):
    native = FakeNativeMap()
    mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            semantic_stride=1,
            candidate_components=1,
            support_sigma=3.0,
            top_k_classes=2,
        ),
    )
    labels = np.full((4, 4), 2, np.uint16)
    mapper.integrate(frame(labels), SemanticPrediction(labels, np.ones((4, 4))))
    assert native.integrations == 1
    assert 10 in mapper._evidence
    assert 99 not in mapper._evidence
    assert 99 in mapper.ellipsoids()["component_ids"]
    assert np.all(np.isfinite(mapper._semantic_sums[10][2]))
    assert np.all(np.isfinite(mapper._semantic_outer_sums[10][2]))
    surface_xyz, surface_labels, _ = mapper.surface()
    assert len(surface_xyz) == len(surface_labels) > 1
    occupied_xyz, occupied_parent_ids = mapper.occupied_surface()
    assert len(occupied_xyz) == len(occupied_parent_ids) > 1
    assert set(occupied_parent_ids.tolist()) == {10}
    filtered_xyz, filtered_parent_ids = mapper.occupied_surface((999,))
    assert filtered_xyz.shape == (0, 3)
    assert filtered_parent_ids.shape == (0,)

    native.components[0] = dict(native.components[0], component_id=20)
    native.events.append(
        {
            "kind": "occupied",
            "op": "fuse",
            "result_id": 20,
            "sources": ({"component_id": 10},),
        }
    )
    mapper.integrate(frame(labels), SemanticPrediction(labels, np.ones((4, 4))))
    assert 10 not in mapper._evidence
    assert mapper._evidence[20][2] > 0.0
    assert 2 in mapper._semantic_sums[20]
    assert 2 in mapper._semantic_outer_sums[20]
    assert mapper.statistics()["semantic_lineage_events"] == 1
    serialized = mapper.save(tmp_path)
    assert serialized["total_serialized"] > 0


def test_gaussian_geometry_views_do_not_change_rgb_semantic_lifting():
    reference_native = FakeNativeMap()
    reference = GaussianSemanticMap(
        reference_native,
        GaussianSemanticConfig(
            semantic_stride=1, candidate_components=1, support_sigma=3.0
        ),
    )
    labels = np.full((4, 4), 2, np.uint16)
    reference.integrate(frame(), SemanticPrediction(labels, np.ones((4, 4))))
    native = FakeNativeMap()
    mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            semantic_stride=1, candidate_components=1, support_sigma=3.0
        ),
    )
    current = frame()
    geometry_intrinsics = np.asarray(
        [[8.0, 0.0, 1.5], [0.0, 8.0, 1.5], [0.0, 0.0, 1.0]],
        np.float32,
    )
    current = SemanticFrame(
        frame_id=current.frame_id,
        rgb=current.rgb,
        depth_m=current.depth_m,
        world_from_camera=current.world_from_camera,
        intrinsics=current.intrinsics,
        geometry_views=tuple(
            GeometryView(
                depth_m=np.full((4, 4), float(index + 1), np.float32),
                world_from_camera=np.eye(4, dtype=np.float32),
                intrinsics=geometry_intrinsics,
            )
            for index in range(4)
        ),
    )
    mapper.integrate(current, SemanticPrediction(labels, np.ones((4, 4))))
    assert native.integrations == 4
    # Evidence is generated once from the RGB-camera depth, not four times
    # from the geometry atlas.
    assert mapper._evidence[10][2] == pytest.approx(reference._evidence[10][2])


def test_geometry_view_batch_fuses_once_without_duplicating_semantics():
    class BatchNativeMap(FakeNativeMap):
        def __init__(self):
            super().__init__()
            self.batch_shapes = []

        def integrate_depth_batch(self, depths, poses):
            self.batch_shapes.append((depths.shape, poses.shape))
            self.integrations += 1

    native = BatchNativeMap()
    mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            semantic_stride=1,
            candidate_components=1,
            support_sigma=3.0,
            geometry_view_batch_fusion=True,
        ),
    )
    current = frame()
    current = SemanticFrame(
        frame_id=current.frame_id,
        rgb=current.rgb,
        depth_m=current.depth_m,
        world_from_camera=current.world_from_camera,
        intrinsics=current.intrinsics,
        geometry_views=tuple(
            GeometryView(
                np.full((4, 4), index + 1, np.float32),
                np.eye(4, dtype=np.float32),
                current.intrinsics,
            )
            for index in range(4)
        ),
    )
    labels = np.full((4, 4), 2, np.uint16)
    mapper.integrate(current, SemanticPrediction(labels, np.ones((4, 4))))
    assert native.integrations == 1
    assert native.batch_shapes == [((4, 4, 4), (4, 4, 4))]
    assert mapper._evidence[10][2] > 0.0


@pytest.mark.parametrize("persist_region_features", [False, True])
def test_lightweight_proposal_clip_emits_only_low_dimensional_evidence(
    tmp_path, monkeypatch, persist_region_features
):
    import open_clip
    import torch

    class FakeModel:
        def eval(self):
            return self

        def encode_text(self, tokens):
            return torch.eye(2, dtype=torch.float32)

        def encode_image(self, batch):
            return torch.tensor([[1.0, 0.0]], dtype=torch.float32).repeat(
                len(batch), 1
            )

    monkeypatch.setattr(
        open_clip,
        "create_model_and_transforms",
        lambda *args, **kwargs: (
            FakeModel(), None,
            lambda image: torch.ones((3, 4, 4), dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(
        open_clip, "get_tokenizer", lambda *args, **kwargs: lambda text: torch.zeros((len(text), 4), dtype=torch.long)
    )
    masks = np.zeros((1, 4, 4), bool)
    masks[0, 1:3, 1:3] = True
    save_proposal_frame(
        tmp_path / "000000.npz",
        OutdoorProposalFrame(
            masks=masks,
            scores=np.ones(1, np.float32),
            boxes_xyxy=np.asarray([[1, 1, 3, 3]], np.float32),
            source_categories=np.asarray([-1], np.int16),
            source="unit-test",
        ),
    )
    provider = ProposalCLIPSemanticProvider(
        ("car", "road"), tmp_path, (10, 40), device="cpu",
        cache_dir=tmp_path / "weights",
        persist_region_features=persist_region_features,
    )
    assert provider.feature_provenance["feature_dimension"] == 2
    assert provider.feature_provenance["crop_box_policy"] == "metadata"
    assert provider.last_region_features == ()
    prediction = provider.predict(frame())
    assert np.all(prediction.labels[masks[0]] == 10)
    assert np.all(prediction.labels[~masks[0]] == 0)
    assert prediction.topk_labels is None
    assert len(provider.last_region_features) == int(persist_region_features)
    if persist_region_features:
        assert provider.last_region_features[0].entity_id == 1


def test_proposal_clip_mask_support_crop_ignores_half_size_metadata_box():
    rgb = np.full((10, 20, 3), [5, 6, 7], np.uint8)
    mask = np.zeros((10, 20), bool)
    mask[6:9, 12:16] = True
    rgb[mask] = [250, 10, 20]
    half_size_box = np.asarray([6, 3, 8, 5], np.float32)

    provider = object.__new__(ProposalCLIPSemanticProvider)
    provider.mask_background_value = 0.45
    provider.preprocess = lambda image: np.asarray(image).copy()

    provider.crop_box_policy = "metadata"
    metadata_crop = provider._region_tensor(rgb, mask, half_size_box)
    assert metadata_crop.shape == (2, 2, 3)
    assert np.all(metadata_crop == int(255 * provider.mask_background_value))

    provider.crop_box_policy = "mask_support"
    support_crop = provider._region_tensor(rgb, mask, half_size_box)
    assert support_crop.shape == (3, 4, 3)
    np.testing.assert_array_equal(
        support_crop, np.broadcast_to([250, 10, 20], support_crop.shape)
    )


def test_proposal_clip_mask_support_box_handles_full_and_empty_masks():
    full = np.ones((7, 11), bool)
    np.testing.assert_array_equal(
        ProposalCLIPSemanticProvider._mask_support_box(full), [0, 0, 11, 7]
    )
    provider = object.__new__(ProposalCLIPSemanticProvider)
    provider.mask_background_value = 0.45
    provider.crop_box_policy = "mask_support"
    provider.preprocess = lambda image: np.asarray(image).copy()
    rgb = np.arange(7 * 11 * 3, dtype=np.uint8).reshape(7, 11, 3)
    np.testing.assert_array_equal(
        provider._region_tensor(rgb, full, [0, 0, 1, 1]), rgb
    )
    with pytest.raises(ValueError, match="empty proposal mask"):
        ProposalCLIPSemanticProvider._mask_support_box(np.zeros((7, 11), bool))


def test_keyframe_semantic_provider_skips_without_reusing_stale_pixels():
    class Provider:
        def predict(self, current):
            return SemanticPrediction(
                np.ones(current.depth_m.shape, np.uint16),
                np.ones(current.depth_m.shape, np.float32),
            )

    provider = KeyframeSemanticProvider(Provider(), stride=2)
    first = provider.predict(frame())
    skipped = provider.predict(frame())
    third = provider.predict(frame())
    assert np.all(first.labels == 1)
    assert np.all(skipped.labels == 0)
    assert np.all(third.labels == 1)
    assert provider.keyframes == 2


def test_hybrid_lightweight_frontend_only_overrides_allowed_confident_things():
    class Provider:
        def __init__(self, labels, confidence):
            self.labels = np.asarray(labels, np.uint16)
            self.confidence = np.asarray(confidence, np.float32)

        def predict(self, _current):
            return SemanticPrediction(self.labels, self.confidence)

    structure = Provider(
        [[40, 40, 70, 0]],
        [[0.80, 0.80, 0.60, 0.00]],
    )
    proposals = Provider(
        [[10, 10, 71, 30]],
        [[0.95, 0.85, 0.99, 0.25]],
    )
    provider = HybridLightweightSemanticProvider(
        structure,
        proposals,
        proposal_label_ids=(10, 30),
        override_margin=0.10,
    )
    prediction = provider.predict(None)

    # Confident allowed thing, insufficient-margin thing, disallowed stuff,
    # and previously-unlabelled allowed thing respectively.
    np.testing.assert_array_equal(prediction.labels, [[10, 40, 70, 30]])
    np.testing.assert_allclose(
        prediction.confidence,
        [[0.95, 0.80, 0.60, 0.25]],
    )


def test_low_dimensional_instance_appearance_is_occupied_only_and_lineage_aware(
    tmp_path,
):
    native = FakeNativeMap()
    mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            semantic_stride=1,
            candidate_components=1,
            support_sigma=3.0,
            instance_appearance_evidence=True,
            instance_appearance_label_ids=(11,),
        ),
    )
    labels = np.full((4, 4), 11, np.uint16)
    current = frame(labels)
    current = SemanticFrame(
        frame_id=current.frame_id,
        rgb=np.broadcast_to(np.asarray([192, 48, 16], np.uint8), (4, 4, 3)).copy(),
        depth_m=current.depth_m,
        world_from_camera=current.world_from_camera,
        intrinsics=current.intrinsics,
    )
    mapper.integrate(current, SemanticPrediction(labels, np.ones((4, 4))))
    payload = mapper.ellipsoids()
    occupied_index = int(np.flatnonzero(payload["component_ids"] == 10)[0])
    free_index = int(np.flatnonzero(payload["component_ids"] == 99)[0])
    assert payload["appearance_weight"][occupied_index] > 0.0
    assert np.allclose(
        payload["appearance_mean"][occupied_index], [0.75, 0.1875, 0.0625]
    )
    assert payload["appearance_weight"][free_index] == 0.0

    native.components[0] = dict(native.components[0], component_id=20)
    native.events.append(
        {
            "kind": "occupied",
            "op": "fuse",
            "result_id": 20,
            "sources": ({"component_id": 10},),
        }
    )
    mapper.integrate(current, SemanticPrediction(labels, np.ones((4, 4))))
    assert 10 not in mapper._appearance_weights
    assert mapper._appearance_weights[20] > 0.0
    serialized = mapper.save(tmp_path)
    assert serialized["instance_appearance_serialized"] > 0
    saved = np.load(tmp_path / "instance_appearance.npz")
    assert saved["chromaticity_mean"].shape[1] == 3


def test_entity_evidence_reuses_current_frame_component_assignment():
    native = FakeNativeMap()
    mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            semantic_stride=1,
            candidate_components=1,
            support_sigma=3.0,
        ),
    )
    labels = np.full((4, 4), 2, np.uint16)
    current = frame(labels)
    mapper.integrate(current, SemanticPrediction(labels, np.ones((4, 4))))
    calls_after_integration = native.query_calls
    entity_ids = np.zeros((4, 4), np.uint16)
    entity_ids[:, :2] = 7
    evidence, occupied = mapper.component_entity_evidence(current, entity_ids)
    assert native.query_calls == calls_after_integration
    assert occupied == (10,)
    assert len(evidence) == 1
    assert evidence[0].entity_id == 7
    assert evidence[0].component_weights[0][0] == 10


def test_entity_spatial_evidence_reuses_assignment_and_retains_real_world_points():
    native = FakeNativeMap()
    mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            semantic_stride=1, candidate_components=1, support_sigma=3.0
        ),
    )
    labels = np.full((4, 4), 2, np.uint16)
    current = frame(labels)
    mapper.integrate(current, SemanticPrediction(labels, np.ones((4, 4))))
    calls_after_integration = native.query_calls
    entity_ids = np.zeros((4, 4), np.uint16)
    entity_ids[0, :2] = 7
    evidence = mapper.component_entity_spatial_evidence(
        current, entity_ids, maximum_points_per_pair=1
    )
    assert native.query_calls == calls_after_integration
    assert len(evidence) == 1
    assert (evidence[0].component_id, evidence[0].entity_id) == (10, 7)
    assert evidence[0].points_world.shape == (1, 3)
    # First selected pixel: ((column-cx)/fx*z, (row-cy)/fy*z, z).
    assert np.allclose(evidence[0].points_world[0], [-0.75, -0.75, 2.0])


def test_entity_spatial_evidence_grouped_path_is_exact_to_pair_mask_reference():
    mapper = GaussianSemanticMap(
        FakeNativeMap(),
        GaussianSemanticConfig(
            semantic_stride=1, candidate_components=1, support_sigma=3.0
        ),
    )
    current = frame(np.full((4, 4), 2, np.uint16))
    mapper.integrate(
        current,
        SemanticPrediction(np.full((4, 4), 2, np.uint16), np.ones((4, 4))),
    )
    entities = np.asarray(
        [[8, 7, 8, 7], [7, 8, 7, 8], [9, 9, 7, 7], [8, 9, 8, 9]],
        np.int64,
    )
    components = np.asarray(
        [20, 10, 20, 10, 10, 20, 10, 20, 20, 20, 10, 10, 10, 20, 10, 20],
        np.uint64,
    )
    mapper._last_assignment_component_ids = components
    points = depth_to_world(current)[mapper._last_assignment_valid]
    actual = mapper.component_entity_spatial_evidence(
        current, entities, maximum_points_per_pair=2
    )
    reference = []
    flat_entities = entities[mapper._last_assignment_valid]
    for component, entity in sorted(set(zip(components.tolist(), flat_entities.tolist()))):
        selected = points[(components == component) & (flat_entities == entity)]
        if len(selected) > 2:
            selected = selected[np.linspace(0, len(selected) - 1, 2, dtype=np.int64)]
        reference.append((component, entity, selected))
    assert [(item.component_id, item.entity_id) for item in actual] == [
        item[:2] for item in reference
    ]
    for item, expected in zip(actual, reference):
        assert np.array_equal(item.points_world, expected[2])


def test_per_frame_correlated_semantic_evidence_uses_exact_power_law():
    labels = np.full((4, 4), 2, np.uint16)
    prediction = SemanticPrediction(labels, np.ones((4, 4), np.float32))
    maps = []
    for power in (1.0, 0.5):
        mapper = GaussianSemanticMap(
            FakeNativeMap(),
            GaussianSemanticConfig(
                semantic_stride=1,
                candidate_components=1,
                support_sigma=3.0,
                semantic_frame_evidence_power=power,
            ),
        )
        mapper.integrate(frame(labels), prediction)
        maps.append(mapper)
    full = maps[0]._evidence[10][2]
    compressed = maps[1]._evidence[10][2]
    assert compressed == pytest.approx(np.sqrt(full))


def test_local_mode_cell_evidence_power_preserves_spatial_moments():
    points = np.asarray([[0.10, 0.0, 2.0], [0.20, 0.0, 2.0]], np.float64)
    snapshots = []
    for power in (1.0, 0.5):
        mapper = GaussianSemanticMap(
            FakeNativeMap(),
            GaussianSemanticConfig(
                adaptive_spatial_modes=True,
                mode_batch_cell_m=0.5,
                mode_frame_evidence_power=power,
                mode_activation_observations=1,
                mode_activation_view_bins=1,
            ),
        )
        mapper._integrate_local_modes(
            _mode_test_frame(0, -3.0),
            points,
            np.full(2, 10, np.uint64),
            np.ones(2, np.uint16),
            np.ones(2, np.float64),
        )
        mode = next(iter(mapper._local_modes.values()))
        snapshots.append((mode.weight, mode.center.copy(), mode.covariance()))
    assert snapshots[0][0] == pytest.approx(2.0)
    assert snapshots[1][0] == pytest.approx(np.sqrt(2.0))
    assert np.allclose(snapshots[0][1], snapshots[1][1])
    assert np.allclose(snapshots[0][2], snapshots[1][2])


def test_local_mode_decode_mass_separates_area_from_observation_consistency():
    mapper = GaussianSemanticMap(
        FakeNativeMap(),
        GaussianSemanticConfig(mode_prior_observation_power=0.5),
    )
    mode = _LocalSemanticMode(
        mode_id=1,
        parent_component_id=10,
        class_id=1,
        weight=8.0,
        coordinate_sum=np.zeros(3),
        outer_sum=np.eye(3),
        observations=4,
        last_frame_id=3,
        last_update_step=4,
        view_mask=3,
        camera_min=np.zeros(3),
        camera_max=np.ones(3),
    )
    assert mapper._mode_effective_weight(mode) == pytest.approx(4.0)
    with pytest.raises(ValueError, match="per-frame evidence"):
        GaussianSemanticConfig(mode_frame_evidence_power=0.0)
    with pytest.raises(ValueError, match="observation prior"):
        GaussianSemanticConfig(mode_prior_observation_power=1.1)
    with pytest.raises(ValueError, match="secondary update"):
        GaussianSemanticConfig(mode_secondary_update_scale=1.1)


def test_secondary_local_mode_evidence_can_update_but_never_create_support():
    mapper = GaussianSemanticMap(
        FakeNativeMap(),
        GaussianSemanticConfig(
            adaptive_spatial_modes=True,
            mode_activation_observations=2,
            mode_activation_view_bins=2,
        ),
    )
    points = np.asarray([[0.10, 0.0, 2.0]], np.float64)
    component_ids = np.asarray([10], np.uint64)
    labels = np.asarray([2], np.uint16)
    weights = np.asarray([1.0], np.float64)
    mapper._integrate_local_modes(
        _mode_test_frame(0, -3.0),
        points,
        component_ids,
        labels,
        weights,
        allow_create=False,
    )
    assert not mapper._local_modes
    mapper._integrate_local_modes(
        _mode_test_frame(0, -3.0), points, component_ids, labels, weights
    )
    mode = next(iter(mapper._local_modes.values()))
    initial_weight = mode.weight
    mapper._integrate_local_modes(
        _mode_test_frame(1, 3.0),
        points,
        component_ids,
        labels,
        weights * 0.1,
        allow_create=False,
    )
    assert len(mapper._local_modes) == 1
    assert mode.weight == pytest.approx(initial_weight + 0.1)
    assert mode.observations == 2
    assert mode.state == "active"
    mapper._integrate_local_modes(
        _mode_test_frame(2, 3.0),
        points,
        component_ids,
        np.asarray([3], np.uint16),
        weights,
        allow_create=False,
    )
    assert {item.class_id for item in mapper._local_modes.values()} == {2}


def test_secondary_semantic_evidence_has_explicit_bounded_scale():
    labels = np.ones((4, 4), np.uint16)
    confidence = np.ones((4, 4), np.float32)
    topk_labels = np.stack((labels, np.full_like(labels, 2)), axis=-1)
    prediction = SemanticPrediction(
        labels,
        confidence,
        topk_labels,
        np.ones_like(topk_labels, np.float32),
    )
    mapper = GaussianSemanticMap(
        FakeNativeMap(),
        GaussianSemanticConfig(
            semantic_stride=1,
            candidate_components=1,
            support_sigma=3.0,
            semantic_secondary_evidence_scale=0.1,
        ),
    )
    mapper.integrate(frame(labels), prediction)
    assert mapper._evidence[10][2] == pytest.approx(0.1 * mapper._evidence[10][1])
    with pytest.raises(ValueError, match="secondary"):
        GaussianSemanticConfig(semantic_secondary_evidence_scale=1.1)


def test_sparse_voxel_control_and_metrics_are_deterministic():
    labels = np.asarray(
        [[1, 1, 2, 2], [1, 1, 2, 2], [1, 1, 2, 2], [1, 1, 2, 2]],
        np.uint16,
    )
    mapper = SparseVoxelSemanticMap(voxel_m=1.0)
    mapper.integrate(frame(labels), SemanticPrediction(labels, np.ones_like(labels)))
    xyz, prediction = mapper.surface()
    assert len(xyz) == len(prediction) > 0
    metrics = semantic_metrics(np.asarray([1, 2, 2, 1]), np.asarray([1, 2, 0, 2]), 3)
    assert metrics["accuracy"] == 0.5
    assert metrics["unlabeled_fraction"] == 0.25
    aligned = align_prediction_knn(
        np.asarray([[0, 0, 0], [10, 0, 0]], np.float32),
        np.asarray([[0, 0, 0], [9, 0, 0], [11, 0, 0]], np.float32),
        np.asarray([1, 2, 2], np.uint16),
        k=2,
    )
    assert aligned.tolist() == [1, 2]


def test_sparse_voxel_control_ignores_zero_weight_cells():
    labels = np.full((4, 4), 2, np.uint16)
    prediction = SemanticPrediction(
        labels,
        np.zeros_like(labels, dtype=np.float32),
        np.stack((labels, np.full_like(labels, 3)), axis=-1),
        np.zeros((4, 4, 2), np.float32),
    )
    mapper = SparseVoxelSemanticMap(voxel_m=1.0)
    mapper.integrate(frame(labels), prediction)

    xyz, surface_labels = mapper.surface()
    assert xyz.shape == (0, 3)
    assert surface_labels.shape == (0,)


def test_vectorized_knn_vote_matches_sorted_unique_reference_with_ties():
    rng = np.random.default_rng(91)
    prediction_xyz = rng.normal(size=(80, 3))
    prediction_labels = rng.integers(1, 9, size=80, dtype=np.uint16)
    query_xyz = rng.normal(size=(120, 3))
    for k in (1, 2, 5, 8):
        neighbors = cKDTree(prediction_xyz).query(query_xyz, k=k)[1]
        if neighbors.ndim == 1:
            neighbors = neighbors[:, None]
        reference = []
        for row in prediction_labels[neighbors]:
            values, counts = np.unique(row, return_counts=True)
            reference.append(values[np.flatnonzero(counts == counts.max())[0]])
        actual = align_prediction_knn(query_xyz, prediction_xyz, prediction_labels, k=k)
        assert actual.tolist() == reference


def test_component_inverse_cache_matches_pointwise_reference():
    native = FakeNativeMap()
    native.components = [
        {
            "component_id": component_id,
            "mean": np.asarray(mean, np.float32),
            "covariance": np.asarray(covariance, np.float32),
            "is_free": False,
        }
        for component_id, mean, covariance in (
            (7, [0, 0, 0], np.diag([0.2, 0.4, 0.1])),
            (3, [1, 0, 0], [[0.3, 0.05, 0], [0.05, 0.2, 0], [0, 0, 0.1]]),
            (11, [0, 1, 0], np.diag([0.4, 0.2, 0.1])),
        )
    ]
    config = GaussianSemanticConfig(candidate_components=3, support_sigma=4.0)
    mapper = GaussianSemanticMap(native, config)
    points = np.random.default_rng(5).normal(0.0, 0.4, size=(32, 3))
    cached_ids, cached_scores = mapper._assign(points, native.components)

    ids, means, covariance = mapper._component_arrays(native.components)
    candidates = cKDTree(means).query(points, k=3)[1]
    reference_ids = np.zeros(len(points), np.uint64)
    reference_scores = np.zeros(len(points), np.float64)
    eye = np.eye(3) * config.covariance_regularizer
    for rank in range(3):
        indices = candidates[:, rank]
        delta = points - means[indices]
        inverse = np.linalg.inv(covariance[indices] + eye)
        mahalanobis = np.einsum("ni,nij,nj->n", delta, inverse, delta)
        score = np.exp(-0.5 * mahalanobis)
        accepted = (mahalanobis <= config.support_sigma**2) & (
            score >= config.minimum_likelihood
        )
        better = accepted & (
            (score > reference_scores)
            | ((score == reference_scores) & (ids[indices] < reference_ids))
        )
        reference_ids[better] = ids[indices[better]]
        reference_scores[better] = score[better]
    assert np.array_equal(cached_ids, reference_ids)
    assert np.allclose(cached_scores, reference_scores, rtol=1.0e-13, atol=1.0e-15)


def test_support_aabb_candidates_recover_long_anisotropic_component():
    native = FakeNativeMap()
    components = []
    # Eight compact means are closer in Euclidean distance, but none supports
    # the query.  The long x-axis component is a valid 3-sigma candidate and
    # must be recovered from its native support bounds.
    for component_id in range(1, 9):
        mean = np.asarray([4.0, component_id * 0.01, 0.0], np.float32)
        components.append(
            {
                "component_id": component_id,
                "mean": mean,
                "covariance": np.eye(3, dtype=np.float32) * 0.01,
                "bounds_min": mean - 0.3,
                "bounds_max": mean + 0.3,
                "is_free": False,
            }
        )
    components.append(
        {
            "component_id": 99,
            "mean": np.asarray([10.0, 0.0, 0.0], np.float32),
            "covariance": np.diag([16.0, 0.01, 0.01]).astype(np.float32),
            "bounds_min": np.asarray([-2.0, -0.3, -0.3], np.float32),
            "bounds_max": np.asarray([22.0, 0.3, 0.3], np.float32),
            "is_free": False,
        }
    )
    point = np.asarray([[0.0, 0.0, 0.0]], np.float64)
    mean_only = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            candidate_components=8,
            support_sigma=3.0,
            semantic_candidate_strategy="mean_knn",
        ),
    )
    support = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            candidate_components=8,
            support_sigma=3.0,
            semantic_candidate_strategy="support_aabb",
            semantic_candidate_cell_m=1.0,
            semantic_candidate_max_cells_per_component=8,
        ),
    )
    assert mean_only._assign(point, components)[0].tolist() == [0]
    ids, scores = support._assign(point, components)
    assert ids.tolist() == [99]
    assert scores[0] > 0.0
    stats = support.statistics()
    assert stats["semantic_candidate_support_recovered"] == 1


def test_semantic_candidate_config_is_strict():
    with pytest.raises(ValueError, match="candidate strategy"):
        GaussianSemanticConfig(semantic_candidate_strategy="nearest_bbox")
    with pytest.raises(ValueError, match="spatial index"):
        GaussianSemanticConfig(semantic_candidate_cell_m=0.0)


def test_native_parent_dominant_surface_does_not_collapse_without_class_moment():
    native = FakeNativeMap()
    mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            semantic_stride=1,
            surface_dominant_support="native_parent",
            surface_sample_spacing_m=0.25,
            surface_extent_sigma=2.0,
            surface_max_samples_per_mode=25,
        ),
    )
    mapper._map_min = np.asarray([-1.0, -1.0, 1.0])
    mapper._map_max = np.asarray([1.0, 1.0, 3.0])
    # This is the state produced when context selects class 2 for a parent but
    # direct class-2 point moments are absent.  The default class-moment export
    # would publish only the component center.
    mapper._evidence[10] = {2: 1.0}
    xyz, labels, confidence = mapper.surface()
    assert len(xyz) > 1
    assert set(labels.tolist()) == {2}
    assert np.all(confidence > 0.0)

    collapsed = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            semantic_stride=1,
            surface_dominant_support="class_moment",
            surface_sample_spacing_m=0.25,
        ),
    )
    collapsed._map_min = mapper._map_min.copy()
    collapsed._map_max = mapper._map_max.copy()
    collapsed._evidence[10] = {2: 1.0}
    assert len(collapsed.surface()[0]) == 1


def test_dominant_surface_support_config_is_strict():
    with pytest.raises(ValueError, match="dominant semantic"):
        GaussianSemanticConfig(surface_dominant_support="context_only")


def test_component_competition_returns_deterministic_runner_up():
    native = FakeNativeMap()
    native.components = [
        {
            "component_id": component_id,
            "mean": np.asarray(mean, np.float32),
            "covariance": np.eye(3, dtype=np.float32),
            "is_free": False,
        }
        for component_id, mean in ((7, [-1.0, 0.0, 0.0]), (3, [1.0, 0.0, 0.0]))
    ]
    mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(candidate_components=2, support_sigma=4.0),
    )
    component_ids, best, second = mapper._assign(
        np.asarray([[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
        native.components,
        return_second=True,
    )
    assert component_ids.tolist() == [3, 7]
    assert best[0] == pytest.approx(second[0])
    assert best[1] > second[1] > 0.0


def test_component_competition_is_default_off_and_rejects_negative_power():
    assert GaussianSemanticConfig().semantic_component_competition_power == 0.0
    assert GaussianSemanticConfig().semantic_component_competition_scope == "all"
    with pytest.raises(ValueError, match="competition"):
        GaussianSemanticConfig(semantic_component_competition_power=-0.1)
    with pytest.raises(ValueError, match="scope"):
        GaussianSemanticConfig(semantic_component_competition_scope="invalid")


def test_sparse_component_responsibilities_are_deterministic_and_mass_preserving():
    native = FakeNativeMap()
    native.components = [
        {
            "component_id": component_id,
            "mean": np.zeros(3, np.float32),
            "covariance": np.eye(3, dtype=np.float32),
            "is_free": False,
        }
        for component_id in (7, 3)
    ]
    mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            candidate_components=2,
            semantic_assignment_components=2,
            semantic_assignment_min_responsibility=0.0,
        ),
    )
    ids, support = mapper._assign_sparse_responsibilities(
        np.asarray([[0.0, 0.0, 0.0]]), native.components
    )
    assert ids.tolist() == [[3, 7]]
    assert np.allclose(support, [[0.5, 0.5]])
    assert support.sum() == pytest.approx(1.0)

    top1 = GaussianSemanticMap(native, GaussianSemanticConfig())
    sparse_ids, sparse_support = top1._assign_sparse_responsibilities(
        np.asarray([[0.0, 0.0, 0.0]]), native.components
    )
    hard_ids, hard_support = top1._assign(
        np.asarray([[0.0, 0.0, 0.0]]), native.components
    )
    assert np.array_equal(sparse_ids[:, 0], hard_ids)
    assert np.array_equal(sparse_support[:, 0], hard_support)


def test_sparse_component_responsibility_configuration_is_validated():
    with pytest.raises(ValueError, match="sparse semantic assignment"):
        GaussianSemanticConfig(semantic_assignment_components=0)
    with pytest.raises(ValueError, match="sparse semantic assignment"):
        GaussianSemanticConfig(semantic_assignment_temperature=0.0)
    with pytest.raises(ValueError, match="sparse semantic assignment"):
        GaussianSemanticConfig(semantic_assignment_min_responsibility=1.0)


def test_sparse_responsibility_integration_reuses_the_single_frame_query(monkeypatch):
    native = FakeNativeMap()
    native.components.append(
        {
            "component_id": 11,
            "mean": np.asarray([0.2, 0.0, 2.0], np.float32),
            "covariance": np.eye(3, dtype=np.float32) * 0.25,
            "is_free": False,
        }
    )
    mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            semantic_stride=1,
            candidate_components=2,
            semantic_assignment_components=2,
            semantic_component_competition_power=0.0,
        ),
    )
    calls = 0
    original = mapper._assign_sparse_responsibilities

    def counted(points, components):
        nonlocal calls
        calls += 1
        return original(points, components)

    monkeypatch.setattr(mapper, "_assign_sparse_responsibilities", counted)
    labels = np.full((4, 4), 2, np.uint16)
    mapper.integrate(frame(labels), SemanticPrediction(labels, np.ones((4, 4))))
    assert calls == 1
    assert mapper.statistics()["semantic_components"] > 0


def test_sparse_cosine_prototype_uses_deterministic_tangent_update_and_blend():
    mapper = GaussianSemanticMap(
        FakeNativeMap(),
        GaussianSemanticConfig(
            top_k_classes=4,
            semantic_cosine_prototype_blend=0.5,
            semantic_cosine_prototype_min_views=2,
        ),
    )
    mapper._update_cosine_prototype(10, {1: 1.0}, 1.0)
    mapper._update_cosine_prototype(10, {2: 1.0}, 1.0)
    prototype = mapper._cosine_prototypes[10]
    assert prototype[1] == pytest.approx(2.0 / np.sqrt(5.0))
    assert prototype[2] == pytest.approx(1.0 / np.sqrt(5.0))
    assert mapper._cosine_prototype_views[10] == 2
    adjusted = mapper._prototype_adjusted_evidence({10: {1: 10.0, 2: 10.0}})
    assert adjusted[10][1] == pytest.approx(10.0)
    assert adjusted[10][2] == pytest.approx(7.5)


def test_cosine_prototype_lineage_is_occupied_only_and_serialized(tmp_path):
    native = FakeNativeMap()
    mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            semantic_cosine_prototype_blend=0.25,
            semantic_cosine_prototype_min_views=1,
        ),
    )
    mapper._update_cosine_prototype(10, {2: 0.8, 3: 0.2}, 1.0)
    mapper._update_cosine_prototype(20, {2: 1.0}, 1.0)
    native.events.append(
        {
            "kind": "occupied",
            "op": "fuse",
            "result_id": 20,
            "sources": ({"component_id": 10},),
        }
    )
    mapper._consume_lineage()
    assert 10 not in mapper._cosine_prototypes
    assert 20 in mapper._cosine_prototypes
    assert mapper._cosine_prototype_views[20] == 1
    assert 99 not in mapper._cosine_prototypes
    mapper._evidence[20] = {2: 1.0}
    mapper._semantic_sums[20] = {2: np.asarray([0.0, 0.0, 2.0])}
    mapper._semantic_outer_sums[20] = {2: np.eye(3)}
    serialized = mapper.save(tmp_path)
    assert serialized["semantic_cosine_prototypes_serialized"] > 0
    archive = np.load(tmp_path / "semantic_cosine_prototypes.npz")
    assert set(archive["component_ids"].tolist()) == {20}
    native.events.append(
        {
            "kind": "occupied",
            "op": "remove",
            "sources": ({"component_id": 20},),
        }
    )
    mapper._consume_lineage()
    assert not mapper._cosine_prototypes


def test_cosine_prototype_configuration_is_default_off_and_validated():
    config = GaussianSemanticConfig()
    assert config.semantic_cosine_prototype_blend == 0.0
    assert config.semantic_cosine_prototype_view_power == 0.0
    assert config.semantic_cosine_prototype_min_views == 2
    with pytest.raises(ValueError, match="cosine prototype blend"):
        GaussianSemanticConfig(semantic_cosine_prototype_blend=1.1)
    with pytest.raises(ValueError, match="cosine prototype view power"):
        GaussianSemanticConfig(semantic_cosine_prototype_view_power=-0.1)
    with pytest.raises(ValueError, match="cosine prototype minimum"):
        GaussianSemanticConfig(semantic_cosine_prototype_min_views=0)


def test_view_consensus_discount_is_low_dimensional_and_default_off():
    base = {10: {1: 10.0, 2: 10.0}}
    mapper = GaussianSemanticMap(FakeNativeMap(), GaussianSemanticConfig())
    assert mapper._view_consensus_adjusted_evidence(base) is base

    mapper = GaussianSemanticMap(
        FakeNativeMap(),
        GaussianSemanticConfig(semantic_view_consensus_power=0.5),
    )
    for class_id, view_mask in ((1, 0b1111), (2, 0b0001)):
        mode = mapper._create_local_mode(
            10,
            class_id,
            1.0,
            np.zeros(3),
            np.eye(3),
            0,
            np.asarray([0.0, 0.0, -1.0]),
        )
        mode.state = "active"
        mode.view_mask = view_mask
    adjusted = mapper._view_consensus_adjusted_evidence(base)
    assert adjusted[10][1] == pytest.approx(10.0)
    assert adjusted[10][2] == pytest.approx(5.0)
    assert set(vars(mapper._local_modes[1])).isdisjoint(
        {"features", "embeddings", "radio", "siglip"}
    )
    with pytest.raises(ValueError, match="view consensus"):
        GaussianSemanticConfig(semantic_view_consensus_power=-0.1)


def test_local_mode_conflict_consensus_only_relabels_overlapping_weak_mode():
    mapper = GaussianSemanticMap(
        FakeNativeMap(),
        GaussianSemanticConfig(
            mode_conflict_consensus_enabled=True,
            mode_conflict_consensus_radius_m=0.5,
            mode_conflict_consensus_hellinger_max=0.25,
            mode_conflict_consensus_min_ratio=2.0,
            mode_conflict_consensus_min_view_bins=2,
        ),
    )

    def add_mode(class_id, weight, center, view_mask):
        center = np.asarray(center, np.float64)
        mode = mapper._create_local_mode(
            10,
            class_id,
            weight,
            center * weight,
            (np.eye(3) * 0.02 + np.outer(center, center)) * weight,
            0,
            np.asarray([0.0, 0.0, -1.0]),
        )
        mode.state = "active"
        mode.view_mask = view_mask
        mode.observations = 2
        return mode

    strong = add_mode(1, 10.0, [0.0, 0.0, 0.0], 0b0011)
    weak_overlap = add_mode(2, 2.0, [0.05, 0.0, 0.0], 0b0100)
    separated = add_mode(2, 2.0, [2.0, 0.0, 0.0], 0b0100)
    labels = mapper._local_mode_consensus_labels([separated, weak_overlap, strong])
    assert labels == {
        strong.mode_id: 1,
        weak_overlap.mode_id: 1,
        separated.mode_id: 2,
    }
    assert [mode.class_id for mode in (strong, weak_overlap, separated)] == [1, 2, 2]


def test_local_mode_conflict_consensus_configuration_is_validated():
    with pytest.raises(ValueError, match="adaptive spatial mode lifecycle"):
        GaussianSemanticConfig(mode_conflict_consensus_min_ratio=0.9)
    with pytest.raises(ValueError, match="adaptive spatial mode lifecycle"):
        GaussianSemanticConfig(mode_conflict_consensus_hellinger_max=1.1)


def _mode_test_frame(frame_id, camera_y):
    value = frame()
    pose = value.world_from_camera.copy()
    pose[1, 3] = camera_y
    return SemanticFrame(
        frame_id=frame_id,
        rgb=value.rgb,
        depth_m=value.depth_m,
        world_from_camera=pose,
        intrinsics=value.intrinsics,
    )


def test_adaptive_modes_localize_minority_class_and_preserve_stable_lineage(tmp_path):
    native = FakeNativeMap()
    native.components[0]["mean"] = np.zeros(3, np.float32)
    native.components[0]["covariance"] = np.eye(3, dtype=np.float32) * 4.0
    config = GaussianSemanticConfig(
        candidate_components=1,
        support_sigma=3.0,
        adaptive_spatial_modes=True,
        mode_batch_cell_m=0.5,
        mode_match_max_distance_m=0.8,
        mode_activation_observations=2,
        mode_activation_view_bins=2,
    )
    mapper = GaussianSemanticMap(native, config)
    points = np.asarray(
        [[-1.10, 0.0, 0.0], [-0.90, 0.0, 0.0], [0.90, 0.0, 0.0], [1.10, 0.0, 0.0]],
        np.float64,
    )
    component_ids = np.full(4, 10, np.uint64)
    labels = np.asarray([1, 1, 2, 2], np.uint16)
    weights = np.ones(4, np.float64)
    for frame_id, camera_y in ((0, -3.0), (1, 3.0)):
        mapper._integrate_local_modes(
            _mode_test_frame(frame_id, camera_y),
            points,
            component_ids,
            labels,
            weights,
        )
    mapper._evidence[10] = {1: 10.0, 2: 2.0}
    mapper._semantic_sums[10] = {
        1: np.asarray([-10.0, 0.0, 0.0]),
        2: np.asarray([2.0, 0.0, 0.0]),
    }
    mapper._semantic_outer_sums[10] = {
        1: np.diag([10.0, 0.0, 0.0]),
        2: np.diag([2.0, 0.0, 0.0]),
    }
    active = [mode for mode in mapper._local_modes.values() if mode.state == "active"]
    assert {mode.class_id for mode in active} == {1, 2}
    predicted, _ = mapper.predict(np.asarray([[-1, 0, 0], [1, 0, 0]], np.float32))
    assert predicted.tolist() == [1, 2]

    original_mode_ids = sorted(mapper._local_modes)
    native.components[0] = dict(native.components[0], component_id=20)
    native.events.append(
        {
            "kind": "occupied",
            "op": "fuse",
            "result_id": 20,
            "sources": ({"component_id": 10},),
        }
    )
    mapper._consume_lineage()
    assert sorted(mapper._local_modes) == original_mode_ids
    assert {mode.parent_component_id for mode in mapper._local_modes.values()} == {20}
    serialized = mapper.save(tmp_path)
    payload = np.load(tmp_path / "semantic_local_modes.npz")
    assert set(payload.files).isdisjoint({"features", "embeddings", "siglip"})
    assert serialized["semantic_local_modes_serialized"] > 0

    native.events.append(
        {
            "kind": "occupied",
            "op": "remove",
            "sources": ({"component_id": 20},),
        }
    )
    mapper._consume_lineage()
    assert all(mode.state == "rolled_back" for mode in mapper._local_modes.values())
    assert not mapper._parent_mode_ids


def test_adaptive_mode_updates_are_input_order_deterministic():
    points = np.asarray(
        [
            [-1.1, 0.0, 0.0],
            [-0.9, 0.1, 0.0],
            [0.9, 0.0, 0.0],
            [1.1, -0.1, 0.0],
        ],
        np.float64,
    )
    component_ids = np.full(4, 10, np.uint64)
    labels = np.asarray([1, 1, 2, 2], np.uint16)
    weights = np.asarray([0.7, 0.8, 0.9, 1.0], np.float64)
    snapshots = []
    for order in (np.arange(4), np.asarray([3, 1, 0, 2])):
        mapper = GaussianSemanticMap(
            FakeNativeMap(),
            GaussianSemanticConfig(
                adaptive_spatial_modes=True,
                mode_batch_cell_m=0.5,
                mode_activation_observations=1,
                mode_activation_view_bins=1,
            ),
        )
        mapper._integrate_local_modes(
            _mode_test_frame(0, -3.0),
            points[order],
            component_ids[order],
            labels[order],
            weights[order],
        )
        snapshots.append(
            [
                (
                    mode.mode_id,
                    mode.parent_component_id,
                    mode.class_id,
                    mode.weight,
                    mode.coordinate_sum.copy(),
                    mode.outer_sum.copy(),
                    mode.state,
                )
                for mode in mapper._local_modes.values()
            ]
        )
    assert len(snapshots[0]) == len(snapshots[1])
    for first, second in zip(snapshots[0], snapshots[1]):
        assert first[:3] == second[:3]
        assert first[3] == second[3]
        assert np.array_equal(first[4], second[4])
        assert np.array_equal(first[5], second[5])
        assert first[6] == second[6]


def test_same_azimuth_observations_activate_only_with_camera_baseline():
    mapper = GaussianSemanticMap(
        FakeNativeMap(),
        GaussianSemanticConfig(
            adaptive_spatial_modes=True,
            mode_activation_observations=2,
            mode_activation_view_bins=2,
            mode_activation_use_baseline=True,
            mode_activation_baseline_m=0.75,
        ),
    )
    points = np.asarray([[0.1, 0.0, 2.0], [0.2, 0.0, 2.0]], np.float64)
    ids = np.asarray([10, 10], np.uint64)
    labels = np.asarray([1, 1], np.uint16)
    weights = np.ones(2, np.float64)
    mapper._integrate_local_modes(
        _mode_test_frame(0, -3.0), points, ids, labels, weights
    )
    assert all(mode.state == "tentative" for mode in mapper._local_modes.values())
    mapper._integrate_local_modes(
        _mode_test_frame(1, -4.0), points, ids, labels, weights
    )
    assert all(mode.state == "active" for mode in mapper._local_modes.values())


def test_stale_tentative_mode_is_archived_without_spatial_payload(tmp_path):
    mapper = GaussianSemanticMap(
        FakeNativeMap(),
        GaussianSemanticConfig(
            adaptive_spatial_modes=True,
            mode_activation_observations=3,
            mode_tentative_max_age_frames=2,
            mode_retain_rolled_back=False,
        ),
    )
    mapper._integrate_local_modes(
        _mode_test_frame(0, -3.0),
        np.asarray([[0.1, 0.0, 2.0]], np.float64),
        np.asarray([10], np.uint64),
        np.asarray([1], np.uint16),
        np.asarray([1.0]),
    )
    mode_id = next(iter(mapper._local_modes))
    mapper._expire_tentative_modes(3)
    assert mode_id not in mapper._local_modes
    assert mapper._mode_rollback_events[-1][0] == mode_id
    assert mapper._mode_rollback_events[-1][-1] == "tentative_window_expired"
    mapper.save(tmp_path)
    payload = np.load(tmp_path / "semantic_local_modes.npz")
    assert mode_id in payload["rollback_mode_ids"]
    assert len(payload["spatial_mode_means"]) == 0


def test_local_mode_spatial_index_matches_bruteforce_and_tracks_lineage():
    native = FakeNativeMap()
    mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            adaptive_spatial_modes=True,
            mode_index_cell_m=0.5,
            mode_match_max_distance_m=0.8,
            mode_activation_observations=1,
            mode_activation_view_bins=1,
            mode_max_per_component_class=64,
        ),
    )
    camera = np.asarray([0.0, -3.0, 0.0])
    for parent_id, class_id, center in (
        (10, 1, [-1.0, 0.0, 0.0]),
        (10, 1, [-0.2, 0.0, 0.0]),
        (10, 1, [0.6, 0.0, 0.0]),
        (10, 2, [0.0, 0.0, 0.0]),
        (20, 1, [0.0, 0.0, 0.0]),
    ):
        value = np.asarray(center, np.float64)
        mapper._create_local_mode(
            parent_id,
            class_id,
            1.0,
            value,
            np.outer(value, value),
            0,
            camera,
        )

    for query in (
        np.asarray([-0.5, 0.0, 0.0]),
        np.asarray([0.5, 0.0, 0.0]),
        np.asarray([4.0, 0.0, 0.0]),
    ):
        indexed = mapper._candidate_local_modes(10, 1, query)
        brute = [
            mode
            for mode in mapper._local_modes.values()
            if mode.parent_component_id == 10
            and mode.class_id == 1
            and mode.state != "rolled_back"
            and np.linalg.norm(mode.center - query) <= 0.8
        ]
        assert [mode.mode_id for mode in indexed] == sorted(
            mode.mode_id for mode in brute
        )

    moving = mapper._local_modes[1]
    mapper._update_local_mode(
        moving,
        9.0,
        np.asarray([18.0, 0.0, 0.0]),
        np.diag([36.0, 0.0, 0.0]),
        1,
        camera,
    )
    assert moving.mode_id not in {
        mode.mode_id for mode in mapper._candidate_local_modes(10, 1, [-1.0, 0.0, 0.0])
    }
    assert moving.mode_id in {
        mode.mode_id for mode in mapper._candidate_local_modes(10, 1, moving.center)
    }

    native.events.append(
        {
            "kind": "occupied",
            "op": "fuse",
            "result_id": 30,
            "sources": ({"component_id": 10},),
        }
    )
    mapper._consume_lineage()
    assert mapper.statistics()["semantic_local_mode_index_rebuilds"] == 0
    assert not mapper._candidate_local_modes(10, 1, moving.center)
    migrated = mapper._candidate_local_modes(30, 1, moving.center)
    assert moving.mode_id in {mode.mode_id for mode in migrated}
    mapper._rollback_mode(moving.mode_id, "test")
    assert moving.mode_id not in {
        mode.mode_id for mode in mapper._candidate_local_modes(30, 1, moving.center)
    }
    assert all(key[0] != 99 for key in mapper._mode_spatial_index)


def test_tangent_area_budget_preserves_large_parent_modes_without_gap_merge():
    mapper = GaussianSemanticMap(
        FakeNativeMap(),
        GaussianSemanticConfig(
            adaptive_spatial_modes=True,
            surface_extent_sigma=2.0,
            mode_index_cell_m=0.25,
            mode_match_max_distance_m=0.25,
            mode_min_per_component_class=2,
            mode_max_per_component_class=8,
            mode_budget_area_m2=1.0,
            mode_merge_max_distance_m=0.25,
            mode_merge_max_hellinger=0.5,
            mode_activation_observations=1,
            mode_activation_view_bins=1,
        ),
    )
    small = {"covariance": np.diag([0.01, 0.01, 0.001])}
    large = {"covariance": np.diag([4.0, 4.0, 0.001])}
    assert mapper._local_mode_budget(small) == 2
    assert mapper._local_mode_budget(large) == 8

    camera = np.asarray([0.0, -3.0, 0.0])
    for index in range(3):
        center = np.asarray([float(index), 0.0, 0.0])
        mapper._create_local_mode(
            10,
            1,
            float(index + 1),
            center * float(index + 1),
            np.outer(center, center) * float(index + 1),
            index,
            camera,
        )
    mapper._enforce_local_mode_budget(10, 1, small)
    retained = [
        mode for mode in mapper._local_modes.values() if mode.state != "rolled_back"
    ]
    assert len(retained) == 2
    assert mapper.statistics()["semantic_local_modes_merged"] == 0
    assert any(
        event[-1] == "adaptive_budget_evict" for event in mapper._mode_rollback_events
    )


def test_native_partition_samples_parent_surface_once_and_keeps_local_minority():
    native = FakeNativeMap()
    native.components[0]["mean"] = np.zeros(3, np.float32)
    native.components[0]["covariance"] = np.diag([4.0, 4.0, 0.01]).astype(np.float32)
    mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            adaptive_spatial_modes=True,
            surface_decode_strategy="native_partition",
            surface_max_samples_per_mode=49,
            mode_surface_min_parent_evidence=0.02,
            mode_surface_parent_prior_power=0.1,
            mode_surface_minority_min_observations=2,
            mode_activation_observations=2,
            mode_activation_view_bins=2,
            mode_max_per_component_class=64,
        ),
    )
    points = np.asarray(
        [[-1.4, 0.0, 0.0], [-1.2, 0.0, 0.0], [1.2, 0.0, 0.0], [1.4, 0.0, 0.0]],
        np.float64,
    )
    ids = np.full(4, 10, np.uint64)
    labels = np.asarray([1, 1, 2, 2], np.uint16)
    for frame_id, camera_y in ((0, -3.0), (1, 3.0)):
        mapper._integrate_local_modes(
            _mode_test_frame(frame_id, camera_y),
            points,
            ids,
            labels,
            np.ones(4),
        )
    mapper._evidence[10] = {1: 10.0, 2: 1.0}
    mapper._semantic_sums[10] = {
        1: np.asarray([-13.0, 0.0, 0.0]),
        2: np.asarray([1.3, 0.0, 0.0]),
    }
    mapper._semantic_outer_sums[10] = {
        1: np.diag([17.0, 0.0, 0.0]),
        2: np.diag([1.7, 0.0, 0.0]),
    }
    mapper._map_min = np.asarray([-2.0, -2.0, -1.0])
    mapper._map_max = np.asarray([2.0, 2.0, 1.0])
    expected = mapper._sample_native_component(native.components[0])
    xyz, surface_labels, _ = mapper.surface()
    assert len(xyz) == len(expected) <= 49
    assert set(surface_labels) == {1, 2}


def test_native_partition_parent_competition_rejects_weak_local_override():
    native = FakeNativeMap()
    native.components[0]["mean"] = np.zeros(3, np.float32)
    native.components[0]["covariance"] = np.diag([4.0, 4.0, 0.01]).astype(np.float32)
    mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            adaptive_spatial_modes=True,
            surface_decode_strategy="native_partition",
            native_partition_compete_with_parent=True,
            native_partition_override_margin=0.05,
            surface_max_samples_per_mode=49,
            mode_surface_min_parent_evidence=0.02,
            mode_surface_parent_prior_power=0.1,
            mode_surface_minority_min_observations=2,
            mode_activation_observations=2,
            mode_activation_view_bins=2,
            mode_max_per_component_class=64,
        ),
    )
    points = np.asarray(
        [[-1.4, 0.0, 0.0], [-1.2, 0.0, 0.0], [1.2, 0.0, 0.0], [1.4, 0.0, 0.0]],
        np.float64,
    )
    ids = np.full(4, 10, np.uint64)
    labels = np.asarray([1, 1, 2, 2], np.uint16)
    for frame_id, camera_y in ((0, -3.0), (1, 3.0)):
        mapper._integrate_local_modes(
            _mode_test_frame(frame_id, camera_y),
            points,
            ids,
            labels,
            np.ones(4),
        )
    mapper._evidence[10] = {1: 10.0, 2: 1.0}
    mapper._semantic_sums[10] = {
        1: np.asarray([-13.0, 0.0, 0.0]),
        2: np.asarray([1.3, 0.0, 0.0]),
    }
    mapper._semantic_outer_sums[10] = {
        1: np.diag([17.0, 0.0, 0.0]),
        2: np.diag([1.7, 0.0, 0.0]),
    }
    mapper._map_min = np.asarray([-2.0, -2.0, -1.0])
    mapper._map_max = np.asarray([2.0, 2.0, 1.0])
    _, surface_labels, _ = mapper.surface()
    assert set(surface_labels) == {1}


def test_native_partition_override_margin_must_be_non_negative():
    with pytest.raises(ValueError, match="native partition override margin"):
        GaussianSemanticConfig(native_partition_override_margin=-0.1)


def test_native_partition_can_export_local_surface_support_without_features(tmp_path):
    native = FakeNativeMap()
    native.components[0]["mean"] = np.zeros(3, np.float32)
    native.components[0]["covariance"] = np.diag([4.0, 4.0, 0.01]).astype(np.float32)

    def build_mapper(export_local_modes):
        mapper = GaussianSemanticMap(
            native,
            GaussianSemanticConfig(
                adaptive_spatial_modes=True,
                surface_decode_strategy="native_partition",
                native_partition_export_local_modes=export_local_modes,
                surface_max_samples_per_mode=49,
                mode_activation_observations=1,
                mode_activation_view_bins=1,
                mode_surface_min_observations=1,
                mode_surface_minority_min_observations=1,
                mode_surface_min_parent_evidence=0.02,
                mode_max_per_component_class=64,
            ),
        )
        for class_id, center in ((1, [-1.3, 0.0, 0.0]), (2, [1.3, 0.0, 0.0])):
            center = np.asarray(center, np.float64)
            mode = mapper._create_local_mode(
                10,
                class_id,
                2.0,
                center * 2.0,
                (np.outer(center, center) + np.diag([0.04, 0.02, 0.001])) * 2.0,
                0,
                np.asarray([0.0, -3.0, 0.0]),
            )
            mode.observations = 2
            mode.view_mask = 0b11
            mode.state = "active"
        mapper._evidence[10] = {1: 10.0, 2: 1.0}
        mapper._semantic_sums[10] = {
            1: np.asarray([-13.0, 0.0, 0.0]),
            2: np.asarray([1.3, 0.0, 0.0]),
        }
        mapper._semantic_outer_sums[10] = {
            1: np.diag([17.0, 0.0, 0.0]),
            2: np.diag([1.7, 0.0, 0.0]),
        }
        mapper._map_min = np.asarray([-2.0, -2.0, -1.0])
        mapper._map_max = np.asarray([2.0, 2.0, 1.0])
        return mapper

    base_xyz, base_labels, _ = build_mapper(False).surface()
    dense_xyz, dense_labels, _ = build_mapper(True).surface()
    assert len(dense_xyz) > len(base_xyz)
    assert set(base_labels) == set(dense_labels) == {1, 2}

    serialized = build_mapper(True).save(tmp_path)
    assert serialized["semantic_local_modes_serialized"] > 0
    payload = np.load(tmp_path / "semantic_local_modes.npz")
    assert set(payload.files).isdisjoint({"features", "embeddings", "radio", "siglip"})


def test_semantic_mode_orientation_preserves_local_non_parent_surface():
    native = FakeNativeMap()
    component = native.components[0]
    component["mean"] = np.zeros(3, np.float32)
    component["covariance"] = np.diag([4.0, 1.0, 0.01]).astype(np.float32)
    class_covariance = np.diag([0.01, 1.0, 4.0])
    parent_mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            surface_orientation_source="parent_tangent",
            surface_max_samples_per_mode=49,
        ),
    )
    semantic_mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            surface_orientation_source="semantic_mode",
            surface_max_samples_per_mode=49,
        ),
    )
    for mapper in (parent_mapper, semantic_mapper):
        mapper._semantic_sums = {10: {1: np.zeros(3)}}
        mapper._semantic_outer_sums = {10: {1: class_covariance}}
    parent_points = parent_mapper._sample_semantic_mode(component, 1, 1.0)
    semantic_points = semantic_mapper._sample_semantic_mode(component, 1, 1.0)
    assert np.allclose(parent_points[:, 2], 0.0)
    assert np.ptp(semantic_points[:, 2]) > 1.0
    local_mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(surface_orientation_source="local_mode"),
    )
    local_mapper._semantic_sums = {10: {1: np.zeros(3)}}
    local_mapper._semantic_outer_sums = {10: {1: class_covariance}}
    assert np.allclose(local_mapper._sample_semantic_mode(component, 1, 1.0)[:, 2], 0.0)
    with pytest.raises(ValueError, match="orientation"):
        GaussianSemanticConfig(surface_orientation_source="unsupported")


def test_hierarchical_density_projection_protects_compact_local_support():
    native = FakeNativeMap()
    native.components[0]["mean"] = np.asarray([0.0, 0.0, 2.0], np.float32)
    native.components[0]["covariance"] = np.diag([4.0, 4.0, 0.01]).astype(np.float32)
    mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            adaptive_spatial_modes=True,
            surface_protocol_projection="hierarchical_density",
            surface_sample_spacing_m=0.5,
            surface_max_samples_per_mode=25,
            semantic_mode_min_relative_evidence=0.2,
            mode_surface_min_parent_evidence=0.05,
            mode_surface_min_observations=1,
            mode_surface_minority_min_observations=1,
            mode_activation_observations=1,
            mode_activation_view_bins=1,
        ),
    )
    mapper._map_min = np.asarray([-3.0, -3.0, 1.0])
    mapper._map_max = np.asarray([3.0, 3.0, 3.0])
    center = np.asarray([0.0, 0.0, 2.0])
    mapper._evidence = {10: {1: 9.0, 2: 1.0}}
    mapper._semantic_sums = {10: {1: center * 9.0, 2: center}}
    mapper._semantic_outer_sums = {
        10: {
            1: (np.diag([4.0, 4.0, 0.01]) + np.outer(center, center)) * 9.0,
            2: np.diag([0.01, 0.01, 0.001]) + np.outer(center, center),
        }
    }
    mode = mapper._create_local_mode(
        10,
        2,
        1.0,
        center,
        np.diag([0.01, 0.01, 0.001]) + np.outer(center, center),
        0,
        np.asarray([0.0, -2.0, 2.0]),
    )
    assert mode.state == "active"
    xyz, labels, _ = mapper.protocol_surface(1.0)
    origin = np.flatnonzero(np.all(np.isclose(xyz, center), axis=1))
    assert len(origin) == 1
    assert labels[origin[0]] == 2


def test_gaussian_context_refines_uncertain_node_but_respects_normal_boundary():
    native = FakeNativeMap()
    components = [
        {
            "component_id": 10,
            "mean": np.asarray([0.0, 0.0, 0.0], np.float32),
            "covariance": np.diag([0.5, 0.5, 0.01]).astype(np.float32),
            "is_free": False,
        },
        {
            "component_id": 20,
            "mean": np.asarray([0.5, 0.0, 0.0], np.float32),
            "covariance": np.diag([0.5, 0.5, 0.01]).astype(np.float32),
            "is_free": False,
        },
    ]
    mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            semantic_graph_refinement=True,
            graph_neighbors=1,
            graph_iterations=2,
            graph_alpha=1.0,
            graph_normal_cosine=0.9,
            graph_support_scale=2.0,
        ),
    )
    mapper._evidence = {10: {1: 0.49, 2: 0.51}, 20: {1: 1.0}}
    refined = mapper._context_evidence(components)
    assert max(refined[10], key=refined[10].get) == 1
    assert mapper.statistics()["semantic_graph_label_changes"] == 1

    components[1] = dict(
        components[1],
        covariance=np.diag([0.01, 0.5, 0.5]).astype(np.float32),
    )
    refined = mapper._context_evidence(components)
    assert max(refined[10], key=refined[10].get) == 2
    assert mapper.statistics()["semantic_graph_edges"] == 0


def test_context_probability_never_rescales_accumulated_spatial_moments():
    native = FakeNativeMap()
    native.components = [
        {
            "component_id": 10,
            "mean": np.asarray([0.0, 0.0, 0.0], np.float32),
            "covariance": np.diag([0.5, 0.5, 0.01]).astype(np.float32),
            "is_free": False,
        },
        {
            "component_id": 20,
            "mean": np.asarray([0.5, 0.0, 0.0], np.float32),
            "covariance": np.diag([0.5, 0.5, 0.01]).astype(np.float32),
            "is_free": False,
        },
    ]
    mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(
            semantic_graph_refinement=True,
            graph_neighbors=1,
            graph_iterations=2,
            graph_alpha=1.0,
            graph_normal_cosine=0.9,
            graph_support_scale=2.0,
        ),
    )
    mapper._map_min = np.asarray([-1.0, -1.0, -1.0])
    mapper._map_max = np.asarray([1.0, 1.0, 1.0])
    mapper._evidence = {10: {1: 490.0, 2: 510.0}, 20: {1: 1000.0}}
    mapper._semantic_sums = {
        10: {1: np.zeros(3), 2: np.zeros(3)},
        20: {1: np.asarray([500.0, 0.0, 0.0])},
    }
    mapper._semantic_outer_sums = {
        10: {1: np.zeros((3, 3)), 2: np.zeros((3, 3))},
        20: {1: np.diag([250.0, 0.0, 0.0])},
    }
    xyz, labels, _ = mapper.surface()
    assert len(xyz) > 0
    assert set(labels).issubset({1, 2}) and 1 in labels
    assert np.max(np.linalg.norm(xyz, axis=1)) < 3.0


def _region_test_mapper(second_normal_axis=2, **overrides):
    native = FakeNativeMap()
    covariance = np.diag([0.5, 0.5, 0.01]).astype(np.float32)
    second_covariance = covariance.copy()
    if second_normal_axis == 0:
        second_covariance = np.diag([0.01, 0.5, 0.5]).astype(np.float32)
    native.components = [
        {
            "component_id": 10,
            "mean": np.asarray([0.0, 0.0, 0.0], np.float32),
            "covariance": covariance,
            "is_free": False,
        },
        {
            "component_id": 20,
            "mean": np.asarray([0.7, 0.0, 0.0], np.float32),
            "covariance": second_covariance,
            "is_free": False,
        },
    ]
    parameters = dict(
        adaptive_spatial_modes=True,
        semantic_region_prototypes=True,
        mode_activation_observations=1,
        mode_activation_view_bins=1,
        mode_surface_min_observations=1,
        mode_surface_minority_min_observations=1,
        mode_max_per_component_class=64,
        region_neighbor_radius_m=1.5,
        region_normal_cosine=0.9,
        region_max_plane_gap_m=0.1,
        region_min_modes=2,
        region_min_components=2,
        region_min_total_observations=16,
        region_min_view_bins=2,
    )
    parameters.update(overrides)
    mapper = GaussianSemanticMap(native, GaussianSemanticConfig(**parameters))
    camera = np.asarray([0.0, -3.0, 1.0])
    for parent, center in ((10, [0.0, 0.0, 0.0]), (20, [0.7, 0.0, 0.0])):
        center = np.asarray(center, np.float64)
        mode = mapper._create_local_mode(
            parent,
            2,
            1.0,
            center,
            np.outer(center, center) + np.diag([0.02, 0.02, 0.001]),
            0,
            camera,
        )
        mode.observations = 8
        mode.view_mask = 0b11
    mapper._map_min = np.asarray([-1.0, -1.0, -1.0])
    mapper._map_max = np.asarray([2.0, 1.0, 1.0])
    return mapper, native


def test_geometry_gated_region_commits_deterministically_across_parents():
    snapshots = []
    for reverse in (False, True):
        mapper, native = _region_test_mapper()
        components = list(reversed(native.components)) if reverse else native.components
        regions = mapper._build_semantic_regions(components)
        snapshots.append(
            [
                (
                    region.region_id,
                    region.class_id,
                    region.mode_ids,
                    region.component_ids,
                    region.committed,
                )
                for region in regions.values()
            ]
        )
        assert mapper.statistics()["semantic_regions_committed"] == 1
        assert mapper.statistics()["semantic_region_edges"] == 1
        assert set(mapper._region_by_mode) == {1, 2}
    assert snapshots[0] == snapshots[1] == [(2, 2, (1, 2), (10, 20), True)]


def test_region_never_crosses_normal_boundary_or_uses_free_parent():
    mapper, native = _region_test_mapper(second_normal_axis=0)
    regions = mapper._build_semantic_regions(native.components)
    assert len(regions) == 2
    assert not any(region.committed for region in regions.values())
    assert not mapper._region_by_mode

    free_center = np.asarray([0.2, 0.0, 0.0])
    free_mode = mapper._create_local_mode(
        99,
        2,
        1.0,
        free_center,
        np.outer(free_center, free_center),
        0,
        np.asarray([0.0, -3.0, 0.0]),
    )
    free_mode.observations = 100
    free_mode.view_mask = 0b1111
    mapper._invalidate_regions()
    mapper._build_semantic_regions(native.components)
    assert free_mode.mode_id not in mapper._region_by_mode
    assert all(
        99 not in region.component_ids for region in mapper._semantic_regions.values()
    )


def test_committed_region_rescues_pruned_minority_without_broad_parent_label(tmp_path):
    mapper, native = _region_test_mapper()
    for component in native.components:
        component_id = int(component["component_id"])
        center = np.asarray(component["mean"], np.float64)
        mapper._evidence[component_id] = {1: 10.0}
        mapper._semantic_sums[component_id] = {1: center * 10.0}
        mapper._semantic_outer_sums[component_id] = {
            1: (
                np.asarray(component["covariance"], np.float64)
                + np.outer(center, center)
            )
            * 10.0
        }
    xyz, labels, _ = mapper.surface()
    assert len(xyz) > 0
    assert 1 in labels and 2 in labels
    assert mapper.statistics()["semantic_region_rescued_modes"] == 2

    serialized = mapper.save(tmp_path)
    archive = np.load(tmp_path / "semantic_regions.npz")
    assert archive["committed"].tolist() == [True]
    assert set(archive.files).isdisjoint({"features", "embeddings", "radio", "siglip"})
    assert serialized["semantic_regions_serialized"] > 0
    assert serialized["semantic_region_seeds_serialized"] > 0

    control, control_native = _region_test_mapper(semantic_region_prototypes=False)
    control._evidence = mapper._evidence
    control._semantic_sums = mapper._semantic_sums
    control._semantic_outer_sums = mapper._semantic_outer_sums
    control._map_min = mapper._map_min
    control._map_max = mapper._map_max
    _, control_labels, _ = control.surface()
    assert set(control_labels) == {1}


def test_region_archive_does_not_change_established_mode_lifecycle():
    snapshots = []
    for enabled in (False, True):
        mapper = GaussianSemanticMap(
            FakeNativeMap(),
            GaussianSemanticConfig(
                semantic_stride=1,
                candidate_components=1,
                support_sigma=3.0,
                top_k_classes=1,
                adaptive_spatial_modes=True,
                semantic_region_prototypes=enabled,
                region_retain_pruned_modes=True,
                mode_activation_observations=1,
                mode_activation_view_bins=1,
                mode_surface_min_observations=1,
                mode_surface_minority_min_observations=1,
            ),
        )
        for frame_id, class_id in ((0, 2), (1, 1)):
            labels = np.full((4, 4), class_id, np.uint16)
            current = _mode_test_frame(frame_id, 0.0)
            mapper.integrate(
                current,
                SemanticPrediction(labels, np.ones((4, 4), np.float32)),
            )
        snapshots.append(
            (
                mapper._evidence,
                [
                    (
                        mode.mode_id,
                        mode.parent_component_id,
                        mode.class_id,
                        mode.observations,
                        mode.state,
                        mode.rollback_reason,
                    )
                    for mode in mapper._local_modes.values()
                ],
                tuple(mapper._mode_rollback_events),
            )
        )
    assert snapshots[0] == snapshots[1]
    assert len(mapper._region_seeds) == 1
    assert mapper.statistics()["semantic_regions_committed"] == 0


def test_secondary_evidence_isolated_to_region_seed_bank(tmp_path):
    labels = np.ones((4, 4), np.uint16)
    topk_labels = np.stack((labels, np.full_like(labels, 3)), axis=-1)
    topk_confidence = np.stack(
        (
            np.full_like(labels, 0.8, np.float32),
            np.full_like(labels, 0.2, np.float32),
        ),
        axis=-1,
    )
    mapper = GaussianSemanticMap(
        FakeNativeMap(),
        GaussianSemanticConfig(
            semantic_stride=1,
            candidate_components=1,
            support_sigma=3.0,
            semantic_secondary_evidence_scale=0.0,
            adaptive_spatial_modes=True,
            semantic_region_prototypes=True,
            region_secondary_evidence_modes=True,
            region_secondary_evidence_scale=0.25,
            mode_activation_observations=1,
            mode_activation_view_bins=1,
        ),
    )
    mapper.integrate(
        _mode_test_frame(0, 0.0),
        SemanticPrediction(
            labels,
            np.full((4, 4), 0.8, np.float32),
            topk_labels,
            topk_confidence,
        ),
    )
    assert set(mapper._evidence[10]) == {1}
    assert {mode.class_id for mode in mapper._local_modes.values()} == {1}
    assert {seed.class_id for seed in mapper._region_seeds.values()} == {3}
    assert all(seed.parent_component_id == 10 for seed in mapper._region_seeds.values())
    mapper.save(tmp_path)
    archive = np.load(tmp_path / "semantic_region_seeds.npz")
    assert set(archive["class_ids"].tolist()) == {3}
    assert len(archive["class_ids"]) == len(mapper._region_seeds)
    assert set(archive.files).isdisjoint({"features", "embeddings", "radio", "siglip"})


def test_region_seed_lineage_migrates_and_remove_clears_index():
    native = FakeNativeMap()
    mapper = GaussianSemanticMap(
        native,
        GaussianSemanticConfig(semantic_region_prototypes=True),
    )
    camera = np.zeros(3, np.float64)
    seed = mapper._upsert_region_seed(
        10,
        3,
        1.0,
        np.asarray([0.0, 0.0, 2.0]),
        np.diag([0.1, 0.1, 0.1]) + np.diag([0.0, 0.0, 4.0]),
        2,
        0,
        0b11,
        camera,
        camera,
    )
    native.events.append(
        {
            "kind": "occupied",
            "op": "fuse",
            "result_id": 20,
            "sources": ({"component_id": 10},),
        }
    )
    mapper._consume_lineage()
    assert mapper._region_seeds[seed.seed_id].parent_component_id == 20
    assert all(key[0] == 20 for key in mapper._region_seed_key_to_id)
    native.events.append(
        {
            "kind": "occupied",
            "op": "remove",
            "sources": ({"component_id": 20},),
        }
    )
    mapper._consume_lineage()
    assert not mapper._region_seeds
    assert not mapper._region_seed_key_to_id
    assert not mapper._region_seed_ids_by_parent_class
    assert not mapper._region_seed_ids_by_parent


def test_region_seed_budget_is_enforced_once_per_parent_class_batch():
    mapper = GaussianSemanticMap(
        FakeNativeMap(),
        GaussianSemanticConfig(
            semantic_region_prototypes=True,
            region_seed_max_per_component_class=8,
            mode_batch_cell_m=0.25,
        ),
    )
    grid_x, grid_y = np.meshgrid(
        np.arange(20, dtype=np.float64),
        np.arange(10, dtype=np.float64),
        indexing="ij",
    )
    points = np.stack(
        (grid_x.reshape(-1), grid_y.reshape(-1), np.full(200, 2.0)),
        axis=1,
    )
    calls = []
    original = mapper._enforce_region_seed_budget

    def counted(parent_component_id, class_id):
        calls.append((parent_component_id, class_id))
        return original(parent_component_id, class_id)

    mapper._enforce_region_seed_budget = counted
    mapper._integrate_region_seeds(
        _mode_test_frame(0, 0.0),
        points,
        np.full(len(points), 10, np.uint64),
        np.full(len(points), 3, np.uint16),
        np.ones(len(points), np.float64),
    )
    assert calls == [(10, 3)]
    assert len(mapper._region_seeds) == 8
    assert mapper._region_seed_ids_by_parent_class == {
        (10, 3): set(mapper._region_seeds)
    }
    assert mapper._region_seed_ids_by_parent == {10: set(mapper._region_seeds)}


def test_committed_region_is_a_local_residual_not_a_broad_parent_relabel():
    mapper, native = _region_test_mapper(
        region_surface_local_override=True,
        region_surface_override_margin=0.1,
    )
    for parent_component_id, center in (
        (10, np.asarray([0.0, 0.0, 0.0])),
        (20, np.asarray([0.7, 0.0, 0.0])),
    ):
        weight = 8.0
        mapper._upsert_region_seed(
            parent_component_id,
            3,
            weight,
            center * weight,
            (np.diag([0.01, 0.01, 0.01]) + np.outer(center, center)) * weight,
            8,
            1,
            0b11,
            np.asarray([0.0, -3.0, 0.0]),
            np.asarray([0.0, 3.0, 0.0]),
        )
    mapper._build_semantic_regions(native.components)
    assert set(mapper._region_by_seed) == {1, 2}
    labels, confidence = mapper._override_parent_surface_with_regions(
        10,
        np.asarray([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
        1,
        0.8,
    )
    assert labels.tolist() == [3, 1]
    assert confidence[0] > confidence[1]
    assert mapper.statistics()["semantic_region_surface_overrides"] == 1


def test_committed_modes_compete_locally_without_modifying_persistent_evidence():
    mapper, native = _region_test_mapper(region_surface_local_override=True,
                                         region_surface_override_sources="committed_support")
    mapper._build_semantic_regions(native.components)
    before = [(m.mode_id, m.class_id, m.weight, m.coordinate_sum.copy(), m.outer_sum.copy())
              for m in mapper._local_modes.values()]
    points = np.array([[0., 0., 0.], [3., 0., 0.]])
    labels, confidence = mapper._override_parent_surface_with_regions(10, points, 1, .8)
    assert labels.tolist() == [2, 1]
    np.testing.assert_allclose(confidence, [1., .8])
    for record, mode in zip(before, mapper._local_modes.values()):
        assert record[:3] == (mode.mode_id, mode.class_id, mode.weight)
        np.testing.assert_array_equal(record[3], mode.coordinate_sum)
        np.testing.assert_array_equal(record[4], mode.outer_sum)
    # Finalized consensus cannot be silently replaced by a region's old class.
    conflict, _ = mapper._override_parent_surface_with_regions(10, points, 1, .8, {1: 3})
    assert conflict.tolist() == [1, 1]


def test_committed_support_rejects_tentative_rolled_back_and_wrong_parent():
    mapper, native = _region_test_mapper(region_surface_local_override=True,
                                         region_surface_override_sources="committed_support")
    mapper._build_semantic_regions(native.components)
    for state in ("tentative", "rolled_back"):
        mapper._local_modes[1].state = state
        labels, _ = mapper._override_parent_surface_with_regions(10, np.zeros((1, 3)), 1, .5)
        assert labels.tolist() == [1]
    mapper._local_modes[1].state = "active"
    mapper._local_modes[1].parent_component_id = 99
    labels, _ = mapper._override_parent_surface_with_regions(10, np.zeros((1, 3)), 1, .5)
    assert labels.tolist() == [1]


def test_committed_support_does_not_override_confident_parent_or_free_space():
    mapper, native = _region_test_mapper(region_surface_local_override=True,
                                         region_surface_override_sources="committed_support")
    mapper._build_semantic_regions(native.components)
    labels, _ = mapper._override_parent_surface_with_regions(10, np.zeros((1, 3)), 1, 1.)
    assert labels.tolist() == [1]
    native.components[0]["is_free"] = True
    mapper._invalidate_regions()
    mapper._build_semantic_regions(native.components)
    labels, _ = mapper._override_parent_surface_with_regions(10, np.zeros((1, 3)), 1, .5)
    assert labels.tolist() == [1]


def test_legacy_seed_only_override_still_ignores_local_modes():
    mapper, native = _region_test_mapper(region_surface_local_override=True)
    mapper._build_semantic_regions(native.components)
    labels, _ = mapper._override_parent_surface_with_regions(10, np.zeros((1, 3)), 1, .5)
    assert labels.tolist() == [1]
    with pytest.raises(ValueError):
        GaussianSemanticConfig(region_surface_override_sources="all_raw_evidence")


def test_region_configuration_rejects_invalid_boundary_or_consensus():
    with pytest.raises(ValueError, match="region prototype"):
        GaussianSemanticConfig(
            semantic_region_prototypes=True,
            region_neighbor_radius_m=0.0,
        )
    with pytest.raises(ValueError, match="region prototype"):
        GaussianSemanticConfig(
            semantic_region_prototypes=True,
            region_min_components=0,
        )
    with pytest.raises(ValueError, match="region prototype"):
        GaussianSemanticConfig(
            semantic_region_prototypes=True,
            region_max_neighbors=0,
        )


def test_global_semantic_balance_is_bounded_and_gt_independent():
    mapper = GaussianSemanticMap(
        FakeNativeMap(),
        GaussianSemanticConfig(
            semantic_global_balance_power=1.0,
            semantic_global_balance_max_gain=2.0,
        ),
    )
    mapper._evidence = {10: {1: 100.0, 2: 1.0}, 20: {1: 10.0}}
    balanced = mapper._globally_balanced_evidence()
    class_1_gain = balanced[10][1] / 100.0
    class_2_gain = balanced[10][2]
    assert 0.5 <= class_1_gain < 1.0
    assert class_2_gain == 2.0
    assert mapper._evidence[10] == {1: 100.0, 2: 1.0}


def test_global_semantic_balance_rejects_unbounded_gain():
    with pytest.raises(ValueError, match="global semantic balance"):
        GaussianSemanticConfig(semantic_global_balance_max_gain=0.9)


def _surface_mode(class_id, weight, observations, covariance):
    mean = np.zeros(3, np.float64)
    return _LocalSemanticMode(
        mode_id=1,
        parent_component_id=1,
        class_id=class_id,
        weight=float(weight),
        coordinate_sum=mean.copy(),
        outer_sum=np.asarray(covariance, np.float64) * float(weight),
        observations=int(observations),
        last_frame_id=1,
        last_update_step=1,
        view_mask=3,
        camera_min=np.zeros(3),
        camera_max=np.ones(3),
        state="active",
        revision=1,
    )


def test_adaptive_minority_surface_gate_requires_compact_strong_mode():
    mapper = GaussianSemanticMap(
        object(),
        GaussianSemanticConfig(
            mode_surface_minority_min_observations=8,
            mode_surface_adaptive_minority=True,
            mode_surface_minority_min_mean_weight=5.0,
            mode_surface_minority_max_area_m2=0.5,
        ),
    )
    compact = _surface_mode(2, 12.0, 2, np.diag([0.02, 0.02, 0.001]))
    weak = _surface_mode(2, 2.0, 2, np.diag([0.02, 0.02, 0.001]))
    broad = _surface_mode(2, 12.0, 2, np.diag([0.20, 0.20, 0.001]))
    persistent = _surface_mode(2, 1.0, 8, np.diag([2.0, 2.0, 0.001]))
    assert mapper._mode_surface_eligible(compact, dominant_class=1)
    assert not mapper._mode_surface_eligible(weak, dominant_class=1)
    assert not mapper._mode_surface_eligible(broad, dominant_class=1)
    assert mapper._mode_surface_eligible(persistent, dominant_class=1)


def test_tartanground_loader_range_and_coordinate_conversion(tmp_path):
    scene = tmp_path / "Downtown"
    sequence = scene / "Data_omni" / "P0000"
    for directory in ("image_lcam_front", "depth_lcam_front", "seg_lcam_front"):
        (sequence / directory).mkdir(parents=True, exist_ok=True)
    (sequence / "pose_lcam_front.txt").write_text(
        "1 2 3 0 0 0 1\n4 5 6 0 0 0 1\n", encoding="utf-8"
    )
    labels_path = scene / "seg_label_clean.json"
    labels_path.write_text(json.dumps({"name_map": {"road": 7}}), encoding="utf-8")
    for index in range(2):
        rgb = np.zeros((4, 4, 3), np.uint8)
        assert cv2.imwrite(
            str(sequence / "image_lcam_front" / f"{index:06d}_lcam_front.png"), rgb
        )
        depth = np.full((4, 4), 2.0, dtype="<f4")
        depth_rgba = depth.view(np.uint8).reshape(4, 4, 4)
        assert cv2.imwrite(
            str(sequence / "depth_lcam_front" / f"{index:06d}_lcam_front_depth.png"),
            depth_rgba,
        )
        semantic = np.full((4, 4), 7, np.uint8)
        assert cv2.imwrite(
            str(sequence / "seg_lcam_front" / f"{index:06d}_lcam_front_seg.png"),
            semantic,
        )
    dataset = TartanGroundDataset(
        TartanGroundDatasetConfig(root=tmp_path, end=2, step=2, output_resolution=None)
    )
    loaded = list(dataset)
    assert len(loaded) == 1
    assert np.all(loaded[0].ground_truth_labels == 1)
    assert np.allclose(loaded[0].world_from_camera[:3, 3], [2, 3, 1])
    assert np.allclose(loaded[0].world_from_camera[:3, 2], [0, 0, 1])


def test_tartanground_external_clean_file_uses_scene_palette_mapping(tmp_path):
    scene = tmp_path / "dataset" / "Downtown"
    sequence = scene / "Data_omni" / "P0000"
    for directory in ("image_lcam_front", "depth_lcam_front", "seg_lcam_front"):
        (sequence / directory).mkdir(parents=True, exist_ok=True)
    (sequence / "pose_lcam_front.txt").write_text("0 0 0 0 0 0 1\n", encoding="utf-8")
    external = tmp_path / "external"
    external.mkdir()
    clean = external / "Downtown_seg_label_clean.json"
    clean.write_text(json.dumps({"name_map": {"building": 6}}), encoding="utf-8")
    (scene / "seg_label.json").write_text(
        json.dumps({"name_map": {"building": 6}}), encoding="utf-8"
    )
    (scene / "seg_label_map.json").write_text(
        json.dumps({"name_map": {"building": 36}}), encoding="utf-8"
    )
    assert cv2.imwrite(
        str(sequence / "image_lcam_front" / "000000_lcam_front.png"),
        np.zeros((2, 2, 3), np.uint8),
    )
    depth = np.ones((2, 2), dtype="<f4")
    assert cv2.imwrite(
        str(sequence / "depth_lcam_front" / "000000_lcam_front_depth.png"),
        depth.view(np.uint8).reshape(2, 2, 4),
    )
    assert cv2.imwrite(
        str(sequence / "seg_lcam_front" / "000000_lcam_front_seg.png"),
        np.full((2, 2), 36, np.uint8),
    )
    dataset = TartanGroundDataset(
        TartanGroundDatasetConfig(
            root=tmp_path / "dataset",
            cleaned_labels=clean,
            end=1,
            output_resolution=None,
        )
    )
    loaded = next(iter(dataset))
    assert np.all(loaded.ground_truth_labels == 1)
    assert dataset.label_mapping_paths["cleaned"] == clean
    assert dataset.label_mapping_paths["palette"] == scene / "seg_label_map.json"
