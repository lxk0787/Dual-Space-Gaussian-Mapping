import numpy as np
import pytest

from gmmapro.outdoor.instance_tracks import (
    CausalOutdoorInstanceTracker,
    OutdoorTrackConfig,
    OutdoorTrackObservation,
)

from gmmapro.outdoor.proposals import (
    OutdoorProposalConfig,
    lift_proposal_masks_to_world,
    load_proposal_frame,
    rasterize_stable_proposal_entities,
    save_proposal_frame,
    select_overlapping_proposals,
)


def _reference_lift(masks, depth_valid, world, budget, include_pixels):
    output = []
    for entity_id, mask in enumerate(masks, start=1):
        valid = np.asarray(mask, bool) & depth_valid
        rows, _ = np.nonzero(valid)
        if not len(rows):
            continue
        pixels = None
        if include_pixels:
            pixels = np.column_stack(np.nonzero(mask)).astype(np.float32)
            if len(pixels) > budget:
                selected = np.linspace(0, len(pixels) - 1, budget, dtype=np.int64)
                pixels = pixels[selected]
        output.append((entity_id, world[valid], pixels, int(np.count_nonzero(mask))))
    return output


def test_overlapping_proposals_are_not_made_disjoint(tmp_path):
    masks = np.zeros((3, 16, 16), bool)
    masks[0, 2:10, 2:10] = True
    masks[1, 4:12, 4:12] = True
    masks[2] = masks[0]
    frame = select_overlapping_proposals(
        masks,
        np.asarray([0.9, 0.8, 0.7]),
        np.asarray([[2, 2, 10, 10], [4, 4, 12, 12], [2, 2, 10, 10]]),
        np.asarray([2, 2, 2]),
        OutdoorProposalConfig(minimum_area=4, duplicate_iou=0.9),
        source="rtmdet-ins",
    )
    assert len(frame.masks) == 2
    assert np.any(frame.masks[0] & frame.masks[1])
    path = tmp_path / "000000.npz"
    assert save_proposal_frame(path, frame) > 0
    restored = load_proposal_frame(path)
    assert np.array_equal(restored.masks, frame.masks)
    assert np.array_equal(restored.source_categories, frame.source_categories)
    assert restored.source == "rtmdet-ins"


def test_cached_proposal_restores_model_rounding_to_camera_shape(tmp_path):
    masks = np.zeros((1, 6, 10), bool)
    masks[0, 1:5, 2:9] = True
    frame = select_overlapping_proposals(
        masks,
        np.asarray([0.8]),
        np.asarray([[2, 1, 9, 5]], np.float32),
        None,
        OutdoorProposalConfig(minimum_area=1),
        source="eSAM",
    )
    path = tmp_path / "000000.npz"
    save_proposal_frame(path, frame)
    restored = load_proposal_frame(path, image_shape=(6, 11))
    assert restored.masks.shape == (1, 6, 11)
    assert restored.boxes_xyxy[0, 2] == pytest.approx(9.9)
    assert "6x10->6x11" in restored.source


def test_proposal_interior_and_boundary_are_separate():
    masks = np.zeros((1, 11, 11), bool)
    masks[0, 2:9, 2:9] = True
    frame = select_overlapping_proposals(
        masks,
        np.asarray([1.0]),
        np.asarray([[2, 2, 9, 9]]),
        None,
        OutdoorProposalConfig(minimum_area=1),
        source="test",
    )
    interior, boundary = frame.interior_and_boundary(
        OutdoorProposalConfig(
            minimum_area=1, interior_erosion_pixels=1, boundary_width_pixels=1
        )
    )
    assert np.count_nonzero(interior) < np.count_nonzero(masks)
    assert np.count_nonzero(boundary) > 0
    assert not np.any(interior & ~masks)


def test_proposal_config_rejects_invalid_values():
    with pytest.raises(ValueError):
        OutdoorProposalConfig(duplicate_iou=1.1)


@pytest.mark.parametrize("include_pixels", [False, True])
def test_batched_proposal_lift_is_exact_to_per_mask_reference(include_pixels):
    rng = np.random.default_rng(19)
    masks = rng.random((7, 9, 13)) < 0.23
    masks[3] = False
    depth_valid = rng.random((9, 13)) < 0.71
    world = rng.standard_normal((9, 13, 3)).astype(np.float32)
    budget = 11
    expected = _reference_lift(
        masks, depth_valid, world, budget, include_pixels
    )
    actual = lift_proposal_masks_to_world(
        masks,
        depth_valid,
        world,
        maximum_mask_pixels=budget,
        include_mask_pixels=include_pixels,
    )
    assert [item.entity_id for item in actual] == [item[0] for item in expected]
    for item, reference in zip(actual, expected):
        assert np.array_equal(item.points_world, reference[1])
        if include_pixels:
            assert np.array_equal(item.mask_pixels_rc, reference[2])
        else:
            assert item.mask_pixels_rc is None
        assert item.area == reference[3]
        assert np.array_equal(
            item.mask_flat_indices, np.flatnonzero(masks[item.entity_id - 1])
        )


def test_cached_indices_preserve_small_mask_priority_and_track_mapping():
    masks = np.zeros((3, 4, 5), bool)
    masks[0, :3, :4] = True
    masks[1, 1:3, 1:3] = True
    masks[2, 0, 0] = True
    depth_valid = np.ones((4, 5), bool)
    world = np.zeros((4, 5, 3), np.float32)
    lifted = lift_proposal_masks_to_world(
        masks, depth_valid, world,
        maximum_mask_pixels=20, include_mask_pixels=False,
    )
    actual = rasterize_stable_proposal_entities(
        lifted, {1: 101, 2: 102, 3: 103}, (4, 5)
    )
    expected = np.zeros((4, 5), np.int64)
    areas = masks.reshape(3, -1).sum(1)
    for index in sorted(range(3), key=lambda value: (int(areas[value]), value)):
        expected[masks[index] & (expected == 0)] = (101, 102, 103)[index]
    assert np.array_equal(actual, expected)


def test_batched_proposal_lift_validates_alignment_and_budget():
    masks = np.zeros((1, 2, 3), bool)
    world = np.zeros((2, 3, 3), np.float32)
    with pytest.raises(ValueError, match="budget"):
        lift_proposal_masks_to_world(
            masks, np.ones((2, 3), bool), world,
            maximum_mask_pixels=0, include_mask_pixels=False,
        )
    with pytest.raises(ValueError, match="align"):
        lift_proposal_masks_to_world(
            masks, np.ones((3, 2), bool), world,
            maximum_mask_pixels=1, include_mask_pixels=False,
        )


def test_batched_lift_preserves_tracker_ties_and_one_to_one_cannot_link():
    masks = np.zeros((2, 4, 4), bool)
    masks[:, 1:3, 1:3] = True  # Deliberately identical affinity rows.
    valid = np.ones((4, 4), bool)
    rows, columns = np.indices((4, 4))
    world = np.stack((columns, rows, np.zeros_like(rows)), axis=-1).astype(np.float32)

    def reference_observations():
        output = []
        for entity_id, mask in enumerate(masks, start=1):
            selected = mask & valid
            output.append(OutdoorTrackObservation(entity_id, world[selected], None))
        return output

    lifted = lift_proposal_masks_to_world(
        masks, valid, world,
        maximum_mask_pixels=16, include_mask_pixels=False,
    )
    batched_observations = [
        OutdoorTrackObservation(item.entity_id, item.points_world, item.mask_pixels_rc)
        for item in lifted
    ]
    trackers = [
        CausalOutdoorInstanceTracker(
            OutdoorTrackConfig(minimum_observation_points=1)
        )
        for _ in range(2)
    ]
    assignments = []
    for tracker, observations in zip(
        trackers, (reference_observations(), batched_observations)
    ):
        first = tracker.update(0, observations)
        second = tracker.update(1, observations)
        assignments.append((first, second))
    assert assignments[0] == assignments[1]
    assert len({item.track_id for item in assignments[1][1]}) == 2
