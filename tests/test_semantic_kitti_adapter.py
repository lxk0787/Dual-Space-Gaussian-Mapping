from pathlib import Path
import importlib.util
import subprocess

import cv2
import numpy as np
import pytest

from gmmapro.evaluation.semantic_kitti import (
    _confusion,
    SemanticKittiProtocol,
    SurfaceScanProjector,
    align_surface_to_scan,
    evaluate_instance_arrays,
    evaluate_semantic_arrays,
    protocol_point_mask,
)
from gmmapro.outdoor.semantic_kitti import (
    SemanticKittiDataset,
    SemanticKittiDatasetConfig,
    pack_panoptic_labels,
    unpack_panoptic_labels,
)
from gmmapro.outdoor.proposals import findanything_official_nms


def _write_fixture(root: Path) -> None:
    sequence = root / "dataset" / "sequences" / "08"
    for name in ("image_2", "velodyne", "labels"):
        (sequence / name).mkdir(parents=True, exist_ok=True)
    (sequence / "calib.txt").write_text(
        "P0: 4 0 1 0 0 4 1 0 0 0 1 0\n"
        "P1: 4 0 1 0 0 4 1 0 0 0 1 0\n"
        "P2: 4 0 1 0 0 4 1 0 0 0 1 0\n"
        "P3: 4 0 1 0 0 4 1 0 0 0 1 0\n"
        "Tr: 1 0 0 0 0 1 0 0 0 0 1 0\n",
        encoding="utf-8",
    )
    (sequence / "poses.txt").write_text(
        "1 0 0 10 0 1 0 20 0 0 1 30\n"
        "1 0 0 11 0 1 0 21 0 0 1 31\n",
        encoding="utf-8",
    )
    image = np.zeros((3, 3, 3), np.uint8)
    image[:, :, 2] = 200
    for frame_id in range(2):
        assert cv2.imwrite(str(sequence / "image_2" / f"{frame_id:06d}.png"), image)
        np.asarray(
            [[0, 0, 4, 1], [0, 0, 2, 1], [0.5, 0, 2, 1], [0, 0, -1, 1]],
            np.float32,
        ).tofile(sequence / "velodyne" / f"{frame_id:06d}.bin")
        pack_panoptic_labels(
            np.asarray([10, 40, 80, 0], np.uint16),
            np.asarray([3, 0, 0, 0], np.uint16),
        ).tofile(sequence / "labels" / f"{frame_id:06d}.label")


def test_semantic_kitti_sensor_iterator_and_label_isolation(tmp_path):
    _write_fixture(tmp_path)
    dataset = SemanticKittiDataset(
        SemanticKittiDatasetConfig(root=tmp_path, start=0, end=2, max_depth_m=10.0)
    )
    assert dataset.selected_indices() == (0, 1)
    frame = next(iter(dataset))
    assert frame.ground_truth_labels is None
    assert frame.world_from_camera[0, 3] == pytest.approx(10.0)
    assert frame.depth_m[1, 1] == pytest.approx(2.0)
    assert frame.depth_m[1, 2] == pytest.approx(2.0)
    semantic, instance = unpack_panoptic_labels(dataset.read_packed_labels(0))
    assert semantic.tolist() == [10, 40, 80, 0]
    assert instance.tolist() == [3, 0, 0, 0]
    world = dataset.scan_world_points(0)
    assert world[0].tolist() == pytest.approx([10.0, 20.0, 34.0])


def test_surface_alignment_is_deterministic_and_distance_gated():
    semantic, instance, distance = align_surface_to_scan(
        np.asarray([[0, 0, 0], [2, 0, 0]], np.float32),
        np.asarray([10, 40], np.uint16),
        np.asarray([99, 0], np.uint32),
        np.asarray([[0.1, 0, 0], [0.8, 0, 0], [2.1, 0, 0]], np.float32),
        max_distance_m=0.25,
    )
    assert semantic.tolist() == [10, 0, 40]
    assert instance.tolist() == [1, 0, 0]
    assert distance.tolist() == pytest.approx([0.1, 0.8, 0.1])


def test_reused_surface_projector_compacts_sparse_instance_ids_vectorially():
    projector = SurfaceScanProjector(
        np.asarray([[0, 0, 0], [1, 0, 0], [2, 0, 0]], np.float32),
        np.asarray([10, 10, 40], np.uint16),
        np.asarray([4_000_000_000, 17, 0], np.uint32),
    )
    semantic, instance, _ = projector.project(
        np.asarray([[0, 0, 0], [1, 0, 0], [9, 0, 0]], np.float32),
        max_distance_m=0.1,
    )
    assert semantic.tolist() == [10, 10, 0]
    # Sorted global IDs are compacted deterministically without a dense LUT.
    assert instance.tolist() == [2, 1, 0]


def test_official_and_findanything_protocols_are_not_conflated():
    raw_gt = np.asarray([10, 20, 40, 49, 60, 252], np.uint16)
    raw_pred = np.asarray([10, 10, 40, 40, 40, 10], np.uint16)
    camera = np.asarray([[0, 0, 5]] * len(raw_gt), np.float32)
    intrinsics = np.asarray([[4, 0, 1], [0, 4, 1], [0, 0, 1]], np.float32)
    official = SemanticKittiProtocol("official")
    official_mask = protocol_point_mask(raw_gt, None, None, None, official)
    assert official_mask.tolist() == [True] * len(raw_gt)
    official_result = evaluate_semantic_arrays(raw_pred, raw_gt, official_mask, official)
    assert official_result["class_names"][0] == "car"

    paper = SemanticKittiProtocol(
        "findanything_reconstructed", max_depth_m=10.0
    )
    paper_mask = protocol_point_mask(raw_gt, camera, intrinsics, (3, 3), paper)
    # other-vehicle, other-ground and moving-car are explicitly excluded.
    assert paper_mask.tolist() == [True, False, True, False, True, False]
    paper_result = evaluate_semantic_arrays(raw_pred, raw_gt, paper_mask, paper)
    assert "other-vehicle" not in paper_result["class_names"]
    assert paper_result["frequency_weighted_iou"] == pytest.approx(0.5)


def test_vectorized_confusion_matches_reference_with_unknown_predictions():
    rng = np.random.RandomState(17)
    classes = (7, 2, 19, 40)
    prediction = rng.choice((*classes, 0, 999), size=50_000)
    target = rng.choice((*classes, 0, 888), size=50_000)
    expected = np.zeros((len(classes) + 1, len(classes) + 1), np.int64)
    index = {value: offset for offset, value in enumerate(classes)}
    for predicted, truth in zip(prediction, target):
        if int(truth) in index:
            expected[index.get(int(predicted), len(classes)), index[int(truth)]] += 1
    assert np.array_equal(_confusion(prediction, target, classes), expected)
    with pytest.raises(ValueError, match="align"):
        _confusion(prediction[:-1], target, classes)


def test_instance_metrics_use_protocol_support_and_map_moving_things():
    gt_semantic = np.asarray([10, 252, 10, 40], np.uint16)
    gt_instance = np.asarray([1, 2, 1, 0], np.uint16)
    pred_semantic = np.asarray([10, 10, 10, 40], np.uint16)
    pred_instance = np.asarray([9, 8, 9, 0], np.uint16)
    official = evaluate_instance_arrays(
        pred_semantic, pred_instance, gt_semantic, gt_instance,
        np.ones(4, bool), SemanticKittiProtocol("official"),
        thing_raw_ids=(10,), minimum_region_vertices=1,
    )
    assert official["num_gt_instances"] == 2
    assert official["metrics"]["one_to_one_f1_50"] == pytest.approx(1.0)

    # The reconstructed paper support excludes the moving-car point and the
    # explicit mask excludes the third static-car point.
    paper = evaluate_instance_arrays(
        pred_semantic, pred_instance, gt_semantic, gt_instance,
        np.asarray([True, False, False, True]),
        SemanticKittiProtocol("findanything_reconstructed"),
        thing_raw_ids=(10,), minimum_region_vertices=1,
    )
    assert paper["num_gt_instances"] == 1
    assert paper["num_predicted_instances"] == 1
    assert paper["metrics"]["one_to_one_f1_50"] == pytest.approx(1.0)


def test_category_agnostic_instance_metric_does_not_require_predicted_thing_class():
    gt_semantic = np.asarray([10, 10, 40], np.uint16)
    gt_instance = np.asarray([1, 1, 0], np.uint16)
    pred_semantic = np.asarray([40, 40, 40], np.uint16)
    pred_instance = np.asarray([7, 7, 0], np.uint16)
    gated = evaluate_instance_arrays(
        pred_semantic, pred_instance, gt_semantic, gt_instance,
        np.ones(3, bool), SemanticKittiProtocol("official"),
        thing_raw_ids=(10,), minimum_region_vertices=1,
    )
    category_agnostic = evaluate_instance_arrays(
        pred_semantic, pred_instance, gt_semantic, gt_instance,
        np.ones(3, bool), SemanticKittiProtocol("official"),
        thing_raw_ids=(10,), minimum_region_vertices=1,
        gate_prediction_by_semantic=False,
    )
    assert gated["num_predicted_instances"] == 0
    assert category_agnostic["metrics"]["one_to_one_f1_50"] == pytest.approx(1.0)
    assert category_agnostic["prediction_semantic_gate"] is False


def test_pack_rejects_misaligned_or_overflow_labels():
    with pytest.raises(ValueError, match="align"):
        pack_panoptic_labels(np.zeros(2), np.zeros(3))
    with pytest.raises(ValueError, match="16 bits"):
        pack_panoptic_labels(np.asarray([70000]), np.asarray([0]))


def test_findanything_official_nms_is_deterministic():
    boxes = np.asarray(
        [[0, 0, 10, 10], [0, 0, 10, 10], [20, 20, 25, 25]], np.int64
    )
    assert findanything_official_nms(boxes, 0.7).tolist() == [0, 2]
    assert findanything_official_nms(np.empty((0, 4))).shape == (0,)
    with pytest.raises(ValueError, match="threshold"):
        findanything_official_nms(boxes, 1.1)


def test_empty_overlapping_proposals_are_valid():
    from gmmapro.outdoor.proposals import (
        OutdoorProposalConfig,
        select_overlapping_proposals,
    )

    frame = select_overlapping_proposals(
        np.empty((0, 3, 4), bool), np.empty(0), np.empty((0, 4)), None,
        OutdoorProposalConfig(), source="empty-test",
    )
    assert frame.masks.shape == (0, 3, 4)


def test_official_runner_creates_method_output_before_resolved_config(
    tmp_path, monkeypatch
):
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts/run-semantickitti-outdoor-benchmark.py"
    )
    spec = importlib.util.spec_from_file_location("semkitti_runner", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    api = tmp_path / "api"
    (api / "config").mkdir(parents=True)
    (api / "config/semantic-kitti.yaml").write_text(
        "split:\n  valid: [8]\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 0, stdout="", stderr=""
        ),
    )
    output = tmp_path / "missing" / "method" / "official_api"
    result = module.official_scripts(
        api, tmp_path / "four-d", tmp_path / "dataset",
        tmp_path / "predictions", output, 8,
    )
    assert (output / "official_eval_config.yaml").is_file()
    assert (output / "commands.json").is_file()
    assert result["scores"]["semantic"] is None


def test_runner_reuses_only_existing_frozen_frame(tmp_path):
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts/run-semantickitti-outdoor-benchmark.py"
    )
    spec = importlib.util.spec_from_file_location("semkitti_runner_cache", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    class Provider:
        def __init__(self, value):
            self.value = value
            self.calls = 0

        def predict(self, frame):
            self.calls += 1
            return self.value

    live = Provider("live")
    cached = Provider("cached")
    cache_path = tmp_path / "000007.npz"
    value, hit = module.predict_with_optional_cache(
        object(), live, cached, cache_path
    )
    assert (value, hit, live.calls, cached.calls) == ("live", False, 1, 0)

    cache_path.touch()
    value, hit = module.predict_with_optional_cache(
        object(), live, cached, cache_path
    )
    assert (value, hit, live.calls, cached.calls) == ("cached", True, 1, 1)


def test_runner_input_timer_preserves_order_and_times_only_next_calls():
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts/run-semantickitti-outdoor-benchmark.py"
    )
    spec = importlib.util.spec_from_file_location("semkitti_runner_timing", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    ticks = iter((1.0, 1.25, 7.0, 7.5, 20.0))
    timed = module.iter_timed_inputs(("first", "second"), clock=lambda: next(ticks))
    assert list(timed) == [("first", 0.25), ("second", 0.5)]


def test_runner_input_timer_propagates_dataset_errors():
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts/run-semantickitti-outdoor-benchmark.py"
    )
    spec = importlib.util.spec_from_file_location("semkitti_runner_timing_error", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    def broken():
        yield 1
        raise RuntimeError("dataset decode failed")

    ticks = iter((0.0, 0.1, 1.0))
    timed = module.iter_timed_inputs(broken(), clock=lambda: next(ticks))
    assert next(timed) == (1, 0.1)
    with pytest.raises(RuntimeError, match="dataset decode failed"):
        next(timed)
