import json

import numpy as np
from plyfile import PlyData, PlyElement

from gmmapro.evaluation.ovo_replica import (
    OVOInstancePrediction,
    convert_predictions,
    decode_instances,
    decode_rle,
    reduced_to_ovi_semantic,
)


def test_decode_ovo_rle_and_semantic_offset():
    mask = decode_rle({"length": 7, "counts": "2 2 6 1"})
    assert mask.tolist() == [False, True, True, False, False, True, False]
    assert reduced_to_ovi_semantic(np.array([-1, 0, 25, 50, 51])).tolist() == [0, 1, 26, 51, 0]


def test_instance_overlap_uses_confidence_then_stable_order(tmp_path):
    low = tmp_path / "low.json"
    high = tmp_path / "high.json"
    low.write_text(json.dumps({"length": 5, "counts": "1 3"}))
    high.write_text(json.dumps({"length": 5, "counts": "3 2"}))
    labels, diagnostics = decode_instances(
        [
            OVOInstancePrediction(low, 0, 0.4),
            OVOInstancePrediction(high, 1, 0.9),
        ],
        5,
    )
    assert labels.tolist() == [1, 1, 2, 2, 0]
    assert diagnostics["overlap_vertices"] == 1


def test_convert_predictions_preserves_vertex_sequence(tmp_path):
    vertices = np.empty(4, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    vertices["x"] = [0, 1, 2, 3]
    vertices["y"] = 0
    vertices["z"] = 1
    mesh = tmp_path / "mesh.ply"
    PlyData([PlyElement.describe(vertices, "vertex")], text=False).write(mesh)
    semantic = tmp_path / "semantic.txt"
    semantic.write_text("0\n1\n50\n-1\n")
    masks = tmp_path / "instance_pred" / "predicted_masks"
    masks.mkdir(parents=True)
    (masks / "mask.json").write_text(json.dumps({"length": 4, "counts": "2 2"}))
    instance_list = tmp_path / "instance_pred" / "scene.txt"
    instance_list.write_text("./predicted_masks/mask.json 1 0.8\n")
    instance_output = tmp_path / "instance.ply"
    semantic_output = tmp_path / "semantic.ply"
    diagnostics = convert_predictions(
        mesh, semantic, instance_list, instance_output, semantic_output
    )
    assert PlyData.read(instance_output)["vertex"]["label"].tolist() == [0, 1, 1, 0]
    assert PlyData.read(semantic_output)["vertex"]["label"].tolist() == [1, 2, 51, 0]
    assert diagnostics["labeled_fraction"] == 0.5
