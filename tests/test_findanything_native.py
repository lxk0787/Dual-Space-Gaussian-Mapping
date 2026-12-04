import csv
import json

import numpy as np
import pytest

from gmmapro.evaluation.findanything_native import (
    FindAnythingObjectBank,
    assign_findanything_native_surface,
    categorize_findanything_objects,
    load_findanything_native_surface,
    load_findanything_text_queries,
    save_findanything_native_export,
    validate_coordinate_contract,
)


FEATURE_DIMENSION = 768
MODEL_HASH = "a" * 64


def _feature(index):
    value = np.zeros(FEATURE_DIMENSION, np.float32)
    value[index] = 1.0
    return value


def _write_object_map(path, objects):
    header = ["ObjectId", "num_vert", "c_x", "c_y", "c_z"] + [
        f" f{index}" for index in range(FEATURE_DIMENSION)
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        for object_id, feature in objects:
            writer.writerow([object_id, 1, 0, 0, 0] + np.asarray(feature).tolist())


def _write_mesh(path, vertices, *, id_property="ushort"):
    rows = list(vertices)
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(rows)}",
        "property float x",
        "property float y",
        "property float z",
        f"property {id_property} id",
        "element face 0",
        "property list uchar int vertex_indices",
        "end_header",
    ]
    lines.extend(f"{x} {y} {z} {object_id}" for x, y, z, object_id in rows)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _native_results(tmp_path):
    _write_object_map(
        tmp_path / "objectMap1.csv",
        [(7, _feature(0)), (9, _feature(1))],
    )
    _write_mesh(
        tmp_path / "mesh_kf000001.ply",
        [(0.0, 0.0, 0.0, 7), (4.0, 0.0, 0.0, 9)],
    )
    _write_object_map(
        tmp_path / "objectMap2.csv",
        [(3, _feature(2)), (7, _feature(3))],
    )
    _write_mesh(
        tmp_path / "mesh_kf000002.ply",
        [(4.0, 0.0, 0.0, 3), (2.0, 0.0, 0.0, 7)],
    )


def test_orphan_objects_are_rejected_by_default_or_explicitly_retained(tmp_path):
    _write_object_map(tmp_path/"objectMap1.csv",[(7,_feature(0)),(9,_feature(1))])
    _write_mesh(tmp_path/"mesh_kf000001.ply",[(0.,0.,0.,7)])
    kwargs=dict(query_from_mesh=np.eye(4),mesh_coordinate_frame="world",query_coordinate_frame="world")
    with pytest.raises(ValueError,match="no mesh vertices"):
        load_findanything_native_surface(tmp_path,**kwargs)
    surface=load_findanything_native_surface(tmp_path,**kwargs,allow_orphan_objects=True)
    assert surface.orphan_object_identities==((1,9),)
    assert surface.bank.object_ids.tolist()==[7,9]
    assert surface.bank.features.shape==(2,768)
    assert surface.bank_indices.tolist()==[1]


def test_invalid_feature_unknown_policy_keeps_native_geometry_and_identity(tmp_path):
    from gmmapro.evaluation.findanything_native import FindAnythingTextQueries
    invalid = _feature(0)
    invalid[3] = np.nan
    _write_object_map(tmp_path/'objectMap1.csv', [(7, invalid), (9, _feature(1))])
    _write_mesh(tmp_path/'mesh_kf000001.ply', [(0.,0.,0.,7), (1.,0.,0.,9)])
    kwargs = dict(query_from_mesh=np.eye(4), mesh_coordinate_frame='world', query_coordinate_frame='world')
    with pytest.raises(ValueError, match='non-finite'):
        load_findanything_native_surface(tmp_path, **kwargs)
    surface = load_findanything_native_surface(tmp_path, **kwargs, invalid_feature_policy='unknown')
    assert surface.invalid_feature_identities == ((1,7),)
    assert surface.bank_indices.tolist() == [1,2]
    assert surface.bank.object_ids.tolist() == [7,9]
    assert surface.xyz.tolist() == [[0.,0.,0.], [1.,0.,0.]]
    queries = FindAnythingTextQueries(np.array([3,4]), np.stack([_feature(0),_feature(1)]), tmp_path/'q.npz', MODEL_HASH, MODEL_HASH)
    with pytest.raises(ValueError, match='non-zero'):
        categorize_findanything_objects(surface.bank, queries)
    category, confidence = categorize_findanything_objects(surface.bank, queries, invalid_feature_policy='unknown')
    assert category.tolist() == [0,4]
    np.testing.assert_allclose(confidence, [0,1])


def test_fast_ascii_vertices_equal_plyfile_and_preserve_float_rounding(tmp_path):
    from gmmapro.evaluation.findanything_native import _read_mesh_vertices
    path = tmp_path/'mesh.ply'
    _write_mesh(path, [(1.23456789,-3.45678912,9.87654321,7), (0,0,0,0)], id_property='int')
    slow = _read_mesh_vertices(path)
    fast = _read_mesh_vertices(path, fast_ascii=True)
    for x,y in zip(slow,fast):
        np.testing.assert_array_equal(x,y)
    _write_mesh(path, [], id_property='int')
    slow = _read_mesh_vertices(path)
    fast = _read_mesh_vertices(path, fast_ascii=True)
    for x,y in zip(slow,fast):
        np.testing.assert_array_equal(x,y)


def test_native_identity_export_applies_declared_frame_and_preserves_collisions(
    tmp_path,
):
    _native_results(tmp_path)
    query_from_mesh = np.eye(4, dtype=np.float64)
    query_from_mesh[0, 3] = 10.0
    surface = load_findanything_native_surface(
        tmp_path,
        query_from_mesh=query_from_mesh,
        mesh_coordinate_frame="findanything_map",
        query_coordinate_frame="semantickitti_world",
    )
    query = np.asarray(
        [[10.0, 0.0, 0.0], [12.0, 0.0, 0.0], [14.0, 0.0, 0.0], [50, 0, 0]],
        np.float64,
    )
    assigned = assign_findanything_native_surface(surface, query, max_distance_m=0.5)
    assert assigned.submap_ids.tolist() == [1, 2, 1, 0]
    assert assigned.object_ids.tolist() == [7, 7, 9, 0]
    assert assigned.bank_indices.tolist() == [1, 4, 2, 0]
    assert np.isinf(assigned.distances_m[-1])
    # The duplicate vertex at x=14 has an exact distance tie. Stable identity
    # ordering chooses (submap=1, object=9), independent of cKDTree order.
    assert tuple(zip(surface.bank.submap_ids, surface.bank.object_ids)) == (
        (1, 7),
        (1, 9),
        (2, 3),
        (2, 7),
    )
    assert not surface.xyz.flags.writeable
    assert not surface.bank_indices.flags.writeable
    assert not surface.bank.features.flags.writeable
    assert not assigned.object_ids.flags.writeable


def test_unknown_mesh_surface_blocks_object_assignment_and_wins_identity_tie(tmp_path):
    _write_object_map(tmp_path / "objectMap1.csv", [(7, _feature(0))])
    _write_mesh(
        tmp_path / "mesh_kf000001.ply",
        [(-1.0, 0.0, 0.0, 0), (1.0, 0.0, 0.0, 7)],
    )
    surface = load_findanything_native_surface(
        tmp_path,
        query_from_mesh=np.eye(4),
        mesh_coordinate_frame="okvis_world",
        query_coordinate_frame="dataset_world",
    )

    # At the exact tie, identity (0, 0) sorts before the native object.  A point
    # nearer unknown geometry likewise stays unknown instead of being captured by
    # the farther object surface.
    assigned = assign_findanything_native_surface(
        surface,
        np.asarray([[0.0, 0.0, 0.0], [-0.9, 0.0, 0.0]]),
        max_distance_m=2.0,
    )
    assert surface.bank_indices.tolist() == [0, 1]
    assert assigned.bank_indices.tolist() == [0, 0]
    assert assigned.submap_ids.tolist() == [0, 0]
    assert assigned.object_ids.tolist() == [0, 0]
    assert assigned.distances_m.tolist() == [1.0, pytest.approx(0.1)]


def test_compact_export_hashes_same_model_queries_and_never_copies_point_features(
    tmp_path,
):
    results = tmp_path / "results"
    results.mkdir()
    _native_results(results)
    query_from_mesh = np.eye(4)
    surface = load_findanything_native_surface(
        results,
        query_from_mesh=query_from_mesh,
        mesh_coordinate_frame="world",
        query_coordinate_frame="world",
    )
    query = np.asarray([[0, 0, 0], [2, 0, 0], [100, 0, 0]], np.float64)
    query_path = tmp_path / "query.npz"
    np.savez_compressed(query_path, xyz=query)
    assigned = assign_findanything_native_surface(surface, query, max_distance_m=0.5)

    text_path = tmp_path / "queries.npz"
    np.savez_compressed(
        text_path,
        category_ids=np.asarray([20, 10], np.uint32),
        features=np.stack((_feature(0), _feature(3))),
        feature_model_sha256=np.asarray(MODEL_HASH),
    )
    text_queries = load_findanything_text_queries(
        text_path, feature_model_sha256=MODEL_HASH
    )
    bank_categories, bank_scores = categorize_findanything_objects(
        surface.bank, text_queries
    )
    assert bank_categories.tolist() == [20, 10, 10, 10]
    assert np.all(np.isfinite(bank_scores))

    output = tmp_path / "native_surface.npz"
    manifest_path = save_findanything_native_export(
        output,
        query_xyz=query,
        surface=surface,
        assignments=assigned,
        feature_model_sha256=MODEL_HASH,
        mesh_coordinate_frame="world",
        query_coordinate_frame="world",
        query_from_mesh=query_from_mesh,
        max_distance_m=0.5,
        query_source_path=query_path,
        text_queries=text_queries,
        unresolved_prerequisites=("synthetic test only",),
    )
    with np.load(output, allow_pickle=False) as archive:
        assert "point_features" not in archive.files
        assert archive["bank_features"].shape == (4, FEATURE_DIMENSION)
        assert archive["point_category_ids"].tolist() == [20, 10, 0]
        assert archive["point_submap_ids"].tolist() == [1, 2, 0]
    manifest = json.loads(manifest_path.read_text())
    assert manifest["coordinate_contract"]["inferred"] is False
    assert manifest["association"]["max_distance_m"] == 0.5
    assert manifest["feature_model_sha256"] == MODEL_HASH
    assert manifest["text_query_artifact_sha256"] is not None
    assert manifest["counts"]["observed_query_points"] == 2


def test_empty_query_and_empty_native_map_are_explicitly_unobserved(tmp_path):
    _write_object_map(tmp_path / "objectMap5.csv", [])
    _write_mesh(tmp_path / "mesh_kf000005.ply", [(0.0, 0.0, 0.0, 0)])
    surface = load_findanything_native_surface(
        tmp_path,
        query_from_mesh=np.eye(4),
        mesh_coordinate_frame="map",
        query_coordinate_frame="world",
    )
    empty = assign_findanything_native_surface(
        surface, np.empty((0, 3)), max_distance_m=0.5
    )
    assert empty.object_ids.shape == (0,)
    missing = assign_findanything_native_surface(
        surface, np.asarray([[1.0, 2.0, 3.0]]), max_distance_m=0.5
    )
    assert missing.bank_indices.tolist() == [0]
    assert missing.submap_ids.tolist() == [0]
    assert missing.object_ids.tolist() == [0]


def test_missing_csv_and_undeclared_transform_are_rejected(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"no objectMap\*\.csv"):
        load_findanything_native_surface(
            tmp_path,
            query_from_mesh=np.eye(4),
            mesh_coordinate_frame="map",
            query_coordinate_frame="world",
        )
    with pytest.raises(ValueError, match="explicitly supplied"):
        validate_coordinate_contract(None, "map", "world")
    with pytest.raises(ValueError, match="explicitly declared"):
        validate_coordinate_contract(np.eye(4), "", "world")


def test_coordinate_contract_rejects_scale_shear_and_reflection():
    scale = np.eye(4)
    scale[0, 0] = 2.0
    with pytest.raises(ValueError, match=r"rigid SE\(3\)"):
        validate_coordinate_contract(scale, "okvis_world", "dataset_world")

    shear = np.eye(4)
    shear[0, 1] = 0.2
    with pytest.raises(ValueError, match=r"rigid SE\(3\)"):
        validate_coordinate_contract(shear, "okvis_world", "dataset_world")

    reflection = np.eye(4)
    reflection[0, 0] = -1.0
    with pytest.raises(ValueError, match=r"rigid SE\(3\)"):
        validate_coordinate_contract(reflection, "okvis_world", "dataset_world")


def test_identity_arrays_reject_float_negative_and_mesh_float_ids(tmp_path):
    features = np.stack((_feature(0),))
    with pytest.raises(TypeError, match="integer dtype"):
        FindAnythingObjectBank(np.asarray([1.0]), np.asarray([7], np.int64), features)
    with pytest.raises(ValueError, match="non-negative"):
        FindAnythingObjectBank(
            np.asarray([-1], np.int64), np.asarray([7], np.int64), features
        )

    _write_object_map(tmp_path / "objectMap1.csv", [(7, _feature(0))])
    _write_mesh(
        tmp_path / "mesh_kf000001.ply",
        [(0.0, 0.0, 0.0, 7.0)],
        id_property="float",
    )
    with pytest.raises(ValueError, match="invalid object IDs"):
        load_findanything_native_surface(
            tmp_path,
            query_from_mesh=np.eye(4),
            mesh_coordinate_frame="okvis_world",
            query_coordinate_frame="dataset_world",
        )


def test_nonfinite_object_feature_and_mismatched_query_model_are_rejected(tmp_path):
    feature = _feature(0)
    feature[17] = np.nan
    _write_object_map(tmp_path / "objectMap1.csv", [(1, feature)])
    _write_mesh(tmp_path / "mesh_kf000001.ply", [(0.0, 0.0, 0.0, 1)])
    with pytest.raises(ValueError, match="non-finite feature"):
        load_findanything_native_surface(
            tmp_path,
            query_from_mesh=np.eye(4),
            mesh_coordinate_frame="map",
            query_coordinate_frame="world",
        )

    text_path = tmp_path / "queries.npz"
    np.savez_compressed(
        text_path,
        category_ids=np.asarray([1], np.uint32),
        features=np.stack((_feature(0),)),
        feature_model_sha256=np.asarray("b" * 64),
    )
    with pytest.raises(ValueError, match="different models"):
        load_findanything_text_queries(text_path, feature_model_sha256=MODEL_HASH)
