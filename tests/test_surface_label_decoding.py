import importlib.util
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "postprocess-ovi-run.py"
SPEC = importlib.util.spec_from_file_location("postprocess_ovi_run", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def make_surface(labels=None):
    dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"),
             ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    if labels is not None:
        dtype.append(("label", "u2"))
    vertices = np.zeros(6, dtype=dtype)
    vertices["red"] = [10, 10, 10, 20, 20, 20]
    vertices["green"] = [11, 11, 11, 21, 21, 21]
    vertices["blue"] = [12, 12, 12, 22, 22, 22]
    if labels is not None:
        vertices["label"] = labels
    faces = np.empty(2, dtype=[("vertex_indices", "O")])
    faces["vertex_indices"] = [np.asarray([0, 1, 2]), np.asarray([3, 4, 5])]
    return PlyData([PlyElement.describe(vertices, "vertex"), PlyElement.describe(faces, "face")])


def test_decodes_ovi_triangle_colors_and_filters_single_view_objects():
    semantics = {
        7: {"frame_id": [1, 2], "color": np.asarray([10, 11, 12])},
        8: {"frame_id": [1], "color": np.asarray([20, 21, 22])},
    }
    labels, encoding = MODULE.decode_source_instance_labels(make_surface(), semantics)
    np.testing.assert_array_equal(labels, [7, 7, 7, 0, 0, 0])
    assert encoding == "ovi_triangle_color"


def test_explicit_labels_use_the_same_view_filter():
    semantics = {
        7: {"frame_id": [1, 2], "color": np.asarray([10, 11, 12])},
        8: {"frame_id": [1], "color": np.asarray([20, 21, 22])},
    }
    labels, encoding = MODULE.decode_source_instance_labels(
        make_surface([7, 7, 0, 8, 8, 9]), semantics
    )
    np.testing.assert_array_equal(labels, [7, 7, 0, 0, 0, 0])
    assert encoding == "explicit_vertex_label"
