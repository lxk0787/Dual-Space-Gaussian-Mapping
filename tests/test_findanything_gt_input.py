from pathlib import Path
import json
import numpy as np
import pytest
import yaml
from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig
from gmmapro.outdoor.findanything_gt_input import export_gt_input, opencv_yaml
import cv2
from test_semantic_kitti_adapter import _write_fixture


def setup(tmp_path):
    _write_fixture(tmp_path)
    sequence = tmp_path / "dataset/sequences/08"
    (sequence/"times.txt").write_text("0.0\n0.1\n")
    # Nonidentity camera baseline: tests the direction of P2 translation.
    calib = (sequence/"calib.txt").read_text().replace("P2: 4 0 1 0", "P2: 4 0 1 -2")
    (sequence/"calib.txt").write_text(calib)
    camera = {"cameras": [{"mapping": True, "T_SC": np.eye(4).ravel().tolist()}],
        "imu_parameters": {}, "camera_parameters": {"online_calibration": {}},
        "estimator_parameters": {}, "output_parameters": {}}
    mapping = {"general": {"submap_kf_threshold": 20}, "map": {"dim": [102.4]*3, "res": .2},
               "data": {"k_tau": .2}}
    for name, data in (("camera",camera),("mapping",mapping)):
        (tmp_path/f"{name}.yaml").write_text(yaml.safe_dump(data))
    return SemanticKittiDatasetConfig(root=tmp_path, end=2, max_depth_m=80.)


def export(tmp_path, config):
    return export_gt_input(config, tmp_path/"output", camera_template=tmp_path/"camera.yaml",
                           mapping_template=tmp_path/"mapping.yaml")


def test_export_no_gt_and_exact_pose_depth(tmp_path, monkeypatch):
    config = setup(tmp_path)
    def forbidden(*args): raise AssertionError("GT accessed")
    monkeypatch.setattr(SemanticKittiDataset, "read_packed_labels", forbidden)
    frames = list(SemanticKittiDataset(config))
    result = export(tmp_path, config)
    assert result["status"] == "complete" and not result["gt_semantics_instances_accessed"]
    for output, source in zip(result["frames"], frames):
        assert np.array_equal(np.array(output["world_from_camera"]).reshape(4,4), source.world_from_camera)
        assert np.array_equal(np.fromfile(output["depth_path"], "<f4").reshape(3,3), np.nan_to_num(source.depth_m))
    assert result["frames"][0]["world_from_camera"][3] == pytest.approx(10.5)
    mapping = yaml.safe_load((tmp_path/"output/mapping.yaml").read_text().split("---\n",1)[1])
    assert mapping["map"]["res"] == .2 and mapping["data"]["k_tau"] == .2
    assert mapping["map"]["dim"] == [204.8]*3
    assert mapping["general"]["far_plane"] == 80.
    assert mapping["general"]["depth_scaling_factor"] == 1.
    assert not mapping["general"]["use_map_to_map_factors"]
    with pytest.raises(FileExistsError): export(tmp_path, config)


def test_missing_pose_no_silent_drop(tmp_path):
    setup(tmp_path)
    config = SemanticKittiDatasetConfig(root=tmp_path, end=3)
    with pytest.raises(ValueError, match="missing poses"): export(tmp_path,config)


@pytest.mark.parametrize("times", ["0.1\n0.1\n", "0.1\n0.0\n", "nan\n0.1\n"])
def test_bad_timestamps(tmp_path, times):
    config=setup(tmp_path)
    (tmp_path/"dataset/sequences/08/times.txt").write_text(times)
    with pytest.raises(ValueError): export(tmp_path,config)


def test_failure_manifest_preserved(tmp_path):
    config=setup(tmp_path)
    # Missing scan is an error after staging starts, not a silently skipped frame.
    (tmp_path/"dataset/sequences/08/velodyne/000001.bin").rename(tmp_path/"saved.bin")
    with pytest.raises(FileNotFoundError): export(tmp_path,config)
    result=json.loads((tmp_path/"output/input.json").read_text())
    assert result["status"] == "failed" and len(result["frames"]) == 1 and result["failures"]


def test_opencv_parser_accepts_indented_camera_sequence(tmp_path):
    path=tmp_path/"camera.yaml"
    identity=np.eye(4).ravel().tolist()
    path.write_text(opencv_yaml({"cameras": [{"T_SC": identity,
        "image_dimension": [1226,370], "mapping": True}], "T_BS": identity}))
    source=cv2.FileStorage(str(path),cv2.FILE_STORAGE_READ)
    assert source.isOpened()
    assert source.getNode("cameras").at(0).getNode("image_dimension").at(0).real() == 1226
    assert source.getNode("cameras").at(0).getNode("T_SC").size() == 16
    assert source.getNode("T_BS").size() == 16
    source.release()


def test_frozen_stereo_cache_hashes_and_range_are_enforced(tmp_path):
    from dataclasses import replace
    from gmmapro.outdoor.findanything_gt_input import record
    config=setup(tmp_path)
    cache=tmp_path/"stereo"; cache.mkdir()
    rows=[]
    for frame in (0,1):
        depth=np.full((3,3),5.,np.float32); depth[0,0]=15.
        path=cache/f"{frame:06d}.npy"; np.save(path,depth)
        rows.append({"frame_id":frame,"depth":record(path),
            "left_image":record(tmp_path/f"dataset/sequences/08/image_2/{frame:06d}.png")})
    data={"schema":"stereo-depth-cache-v1","status":"complete","sequence":8,"camera":2,
          "gt_semantics_instances_accessed":False,"frames":rows,
          "depth_quantity":"camera_z_metres","image_size":[3,3],
          "calibration":record(tmp_path/"dataset/sequences/08/calib.txt"),
          "model_config":{"finetune_from":None,"hidden_dims":[128,128]}}
    (cache/"manifest.json").write_text(json.dumps(data))
    config=replace(config,depth_source="cache",depth_cache=cache,max_depth_m=10.)
    result=export(tmp_path,config)
    depth=np.fromfile(result["frames"][0]["depth_path"],"<f4").reshape(3,3)
    assert depth[0,0]==0 and depth[1,1]==5.
    assert result["stereo_cache_provenance"]==record(cache/"manifest.json")
    assert json.loads(Path(result["stereo_cache_provenance"]["path"]).read_text())==data
    assert "null" not in json.dumps(result)
    for key, value in (("depth_quantity","euclidean_range_metres"), ("image_size",[4,4]),
                       ("calibration",{"sha256":"stale"})):
        (cache/"manifest.json").write_text(json.dumps(dict(data, **{key:value})))
        with pytest.raises(ValueError, match="depth-unit mismatch"):
            export_gt_input(config,tmp_path/"invalid",camera_template=tmp_path/"camera.yaml",
                            mapping_template=tmp_path/"mapping.yaml")
    (cache/"manifest.json").write_text(json.dumps(data))
    # Mutating the cached result cannot be concealed by keeping old provenance.
    np.save(cache/"000001.npy",np.full((3,3),6.,np.float32))
    with pytest.raises(ValueError,match="hash mismatch"):
        export_gt_input(config,tmp_path/"second",camera_template=tmp_path/"camera.yaml",
                        mapping_template=tmp_path/"mapping.yaml")


def test_empty_export_and_nonfinite_range_rejected(tmp_path):
    from dataclasses import replace
    config = setup(tmp_path)
    with pytest.raises(ValueError):
        export(tmp_path, replace(config, end=0))
    with pytest.raises(ValueError, match="finite maximum"):
        export(tmp_path, replace(config, max_depth_m=np.nan))
