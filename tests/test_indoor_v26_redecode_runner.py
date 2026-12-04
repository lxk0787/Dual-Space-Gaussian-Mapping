import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
MODULE = runpy.run_path(str(ROOT / "scripts/run-indoor-v26-redecode-dev.py"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fake_record(tmp_path, scene="office0", seed=0):
    root = tmp_path / "runs" / scene / "seed-{}".format(seed)
    (root / "serialized_map").mkdir(parents=True)
    (root / "postprocessed").mkdir()
    (root / "cropformer_inst").mkdir()
    files = {
        "scene_metrics": root / "scene_metrics.json",
        "source_config": root / "config.resolved.yaml",
        "source_launcher": root / "launcher.resolved.json",
        "model": root / "serialized_map/lineage_instance_gmm.bin",
        "surface": root / "cropformer_inst/source.ply",
        "instance_semantics": root / "cropformer_inst/semantics.pkl",
        "original_instance": root / "postprocessed/instance_map_gt.ply",
        "original_semantic": root / "postprocessed/semantic_map_gt.ply",
        "gt_instance": tmp_path / "gt_instance.ply",
        "gt_semantic": tmp_path / "gt_semantic.ply",
    }
    for name, path in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    checkpoint_root = tmp_path / "checkpoints"
    checkpoint = checkpoint_root / "google/siglip-large-patch16-384"
    checkpoint.mkdir(parents=True)
    for name in MODULE["TEXT_CHECKPOINT_FILES"]:
        (checkpoint / name).write_bytes(name.encode())
    files["source_launcher"].write_text(json.dumps({
        "mapping": ["python", "--vlionship", "unused", "--vlm_name",
                    "siglip-l-16-384"],
        "environment": {"OVI_CHECKPOINT_ROOT": str(checkpoint_root)},
        "semantic_aggregation_policy": "visibility",
        "semantic_text_prompt_policy": "indoor_confidence_gate",
        "postprocess_device": "cpu",
    }))
    postprocess = {
        "surface": str(files["surface"]),
        "instance_semantics": str(files["instance_semantics"]),
        "semantic_decode": "object SigLIP",
        "sparse_semantic_map": None,
        "semantic_instances": 2,
        "semantic_aggregation_policy": "visibility",
        "semantic_text_prompt_policy": "indoor_confidence_gate",
        "postprocess_device": "cpu",
    }
    (root / "postprocessed/postprocess.json").write_text(json.dumps(postprocess))
    files["postprocess_json"] = root / "postprocessed/postprocess.json"
    return {
        "scene": scene, "seed": seed, "method": "indoor_online_v25",
        "status": "success", "source": str(files["scene_metrics"]),
        "source_sha256": digest(files["scene_metrics"]),
        "inputs": {
            "pred_instance": str(files["original_instance"]),
            "pred_semantic": str(files["original_semantic"]),
            "gt_instance": str(files["gt_instance"]),
            "gt_semantic": str(files["gt_semantic"]),
        },
        "artifact_audit": {"required_files": {
            "serialized_map/lineage_instance_gmm.bin": {
                "sha256": digest(files["model"])
            }
        }},
    }, root


def test_report_selection_requires_one_successful_record_per_pair():
    records = [
        {"scene": scene, "seed": seed, "method": "indoor_online_v25",
         "status": "success"}
        for scene in ("office0", "room0") for seed in (0, 1, 2)
    ]
    report = {"replica": {"indoor_online_v25": records}}
    selected = MODULE["select_v25_records"](report)
    assert [(item["scene"], item["seed"]) for item in selected] == [
        ("office0", 0), ("office0", 1), ("office0", 2),
        ("room0", 0), ("room0", 1), ("room0", 2),
    ]
    records[-1]["status"] = "failed"
    with pytest.raises(ValueError, match="not successful"):
        MODULE["select_v25_records"](report)


def test_command_plan_reuses_frozen_sources_and_requires_explicit_gpu(tmp_path):
    record, source_root = fake_record(tmp_path)
    paths = MODULE["source_paths"](
        record, source_runs_root=tmp_path / "runs",
        checkpoint_root=tmp_path / "checkpoints",
    )
    output = tmp_path / "output" / "office0" / "seed-0"
    commands = MODULE["build_commands"](paths, output, "cpu", None)
    assert [item["stage"] for item in commands] == [
        "sanity_v25_sample", "decode_v26",
        "postprocess_frozen_semantics", "evaluate",
    ]
    joined = "\n".join(item["display"] for item in commands)
    assert "max_occupancy_support" in joined
    assert "postprocess-ovi-run.py" not in joined
    assert "--original-semantic" in joined
    assert "--source-postprocess" in joined
    assert "--text-checkpoint-dir" in joined
    assert str(source_root) in joined
    assert all(str(output) not in str(value) for value in paths.values())
    with pytest.raises(ValueError, match="explicit"):
        MODULE["build_commands"](paths, output, "cuda", None)
    cuda = MODULE["build_commands"](paths, output, "cuda", 3)
    assert cuda[1]["environment"]["CUDA_VISIBLE_DEVICES"] == "3"
    assert cuda[1]["environment"]["PYTHONHASHSEED"] == "0"
    assert cuda[1]["environment"]["OMP_NUM_THREADS"] == "6"
    assert cuda[1]["argv"][cuda[1]["argv"].index("--workers") + 1] == "6"
    assert "cuda:0" in cuda[1]["argv"]


def test_frozen_semantic_mapping_is_object_level_and_gt_independent():
    mapping = MODULE["frozen_instance_to_semantic"](
        np.asarray([0, 1, 1, 2, 2]), np.asarray([0, 7, 7, 9, 9])
    )
    assert mapping == {1: 7, 2: 9}
    with pytest.raises(ValueError, match="non-object-level"):
        MODULE["frozen_instance_to_semantic"](
            np.asarray([1, 1]), np.asarray([7, 8])
        )


def test_complete_mapping_recovers_hidden_source_objects_and_counts_text_only(
    tmp_path, monkeypatch,
):
    checkpoint_root = tmp_path / "checkpoints"
    checkpoint = checkpoint_root / "google/siglip-large-patch16-384"
    checkpoint.mkdir(parents=True)
    for name in MODULE["TEXT_CHECKPOINT_FILES"]:
        (checkpoint / name).write_bytes(name.encode())
    monkeypatch.setenv("OVI_CHECKPOINT_ROOT", str(checkpoint_root))

    class BaseEmbedder:
        canonical_phrases = ["object", "things", "stuff", "texture"]
        resolved_checkpoint = str(checkpoint)

        def get_text_embed(self, candidates):
            return np.zeros((len(candidates), 4), np.float32)

        def get_canonical_text_embed(self):
            return np.zeros((4, 4), np.float32)

    class FakePostprocess:
        TextEmbedder = lambda self, unused_name, device: BaseEmbedder()

        @staticmethod
        def init_label_colormap(unused_task):
            return None, ["other", "chair", "table"], {}, [0, 10, 20]

        @staticmethod
        def classify_ovi_instances(
            unused_semantics, unused_names, unused_ids, embedder, unused_device,
            **unused_policies
        ):
            embedder.get_text_embed(["chair", "table"])
            embedder.get_canonical_text_embed()
            return {1: 10, 2: 20}, [3]

    source_postprocess = {
        "semantic_decode": "object SigLIP", "sparse_semantic_map": None,
        "semantic_instances": 2, "semantic_aggregation_policy": "visibility",
        "semantic_text_prompt_policy": "indoor_confidence_gate",
        "postprocess_device": "cpu",
    }
    launcher = {
        "mapping": ["--vlm_name", "siglip-l-16-384"],
        "environment": {"OVI_CHECKPOINT_ROOT": str(checkpoint_root)},
        "semantic_aggregation_policy": "visibility",
        "semantic_text_prompt_policy": "indoor_confidence_gate",
        "postprocess_device": "cpu",
    }
    mapping, provenance = MODULE["complete_frozen_semantic_mapping"](
        {1: 10}, {}, source_postprocess, launcher, checkpoint, FakePostprocess(),
    )
    assert mapping == {1: 10, 2: 20}
    assert provenance["image_feature_extraction_calls"] == 0
    assert provenance["text_encoder_forward_calls"] == 2
    assert provenance["text_strings_encoded"] == 6
    assert provenance["original_visible_instances_verified"] == 1

    class MismatchPostprocess(FakePostprocess):
        @staticmethod
        def classify_ovi_instances(*args, **kwargs):
            return {1: 20, 2: 20}, []

    with pytest.raises(RuntimeError, match="disagrees"):
        MODULE["complete_frozen_semantic_mapping"](
            {1: 10}, {}, source_postprocess, launcher, checkpoint,
            MismatchPostprocess(),
        )


def test_fixed_nn_projection_is_identical_to_legacy_postprocess_rule():
    source_points = np.asarray([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0],
    ])
    target_points = np.asarray([
        [0.01, 0.0, 0.0], [1.049, 0.0, 0.0], [3.0, 0.0, 0.0],
    ])
    source_instance = np.asarray([4, 5, 6], np.uint16)
    source_semantic = np.asarray([40, 50, 60], np.uint16)
    actual_instance, actual_semantic, actual_matched = MODULE[
        "project_labels_fixed_nn"
    ](source_points, target_points, source_instance, source_semantic)

    # This is the unchanged rule in scripts/postprocess-ovi-run.py.
    from scipy.spatial import cKDTree
    distances, indices = cKDTree(source_points).query(target_points, k=1, workers=6)
    expected_matched = distances < 0.05
    expected_instance = np.zeros(len(target_points), np.uint16)
    expected_semantic = np.zeros(len(target_points), np.uint16)
    expected_instance[expected_matched] = source_instance[indices[expected_matched]]
    expected_semantic[expected_matched] = source_semantic[indices[expected_matched]]

    assert np.array_equal(actual_matched, expected_matched)
    assert np.array_equal(actual_instance, expected_instance)
    assert np.array_equal(actual_semantic, expected_semantic)


def test_v25_sanity_worker_requires_exact_legacy_decode_agreement(
    tmp_path, monkeypatch,
):
    from gmmapro.evaluation import gmm_compression

    vertices = np.zeros(
        5, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("label", "u4")]
    )
    vertices["x"] = np.arange(5)
    vertices["label"] = np.asarray([0, 2, 2, 8, 8], np.uint32)

    class VertexElement:
        data = vertices

    class FakePly:
        def __getitem__(self, name):
            assert name == "vertex"
            return VertexElement()

    monkeypatch.setattr(MODULE["PlyData"], "read", lambda unused: FakePly())
    monkeypatch.setattr(gmm_compression, "load_model", lambda unused: object())

    def fake_decode(unused_model, points, **kwargs):
        assert kwargs["score_mode"] == "occupancy_support"
        assert kwargs["workers"] == 6
        return vertices["label"][points[:, 0].astype(int)], {"checked": True}

    monkeypatch.setattr(gmm_compression, "decode_model", fake_decode)
    model = tmp_path / "model.bin"
    surface = tmp_path / "surface.ply"
    output = tmp_path / "sanity.json"
    model.write_bytes(b"model")
    surface.write_bytes(b"surface")
    MODULE["sanity_worker"]([
        "--model", str(model), "--surface", str(surface),
        "--output", str(output), "--sample-size", "5",
    ])
    result = json.loads(output.read_text())
    assert result["mismatched_labels"] == 0
    assert result["label_agreement"] == 1.0


def test_prepare_materializes_reproducible_manifest_without_execution(tmp_path):
    record, _ = fake_record(tmp_path)
    runs_root = tmp_path / "new-runs"
    plan = MODULE["prepare_one"](
        record, runs_root, "cpu", None,
        source_runs_root=tmp_path / "runs",
        checkpoint_root=tmp_path / "checkpoints",
    )
    MODULE["materialize_plan"](plan)
    output = runs_root / "office0/seed-0"
    assert (output / "config.resolved.json").is_file()
    assert (output / "manifest/source_files.json").is_file()
    assert (output / "manifest/runner.json").is_file()
    assert (output / "commands.json").is_file()
    assert not (output / "decoded").exists()
    resolved = json.loads((output / "config.resolved.json").read_text())
    assert resolved["source_read_only"] is True
    assert resolved["score_mode"] == "max_occupancy_support"
    assert "original SigLIP text policy" in resolved["semantic_policy"]
    assert resolved["vision_encoder_calls"] == 0
    # A second prepare is idempotent, while changed provenance is rejected.
    MODULE["materialize_plan"](plan)
    resolved["candidate_components"] = 128
    changed = dict(plan)
    changed["resolved"] = resolved
    with pytest.raises(RuntimeError, match="differs"):
        MODULE["materialize_plan"](changed)
