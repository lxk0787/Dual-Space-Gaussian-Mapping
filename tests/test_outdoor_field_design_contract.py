"""Design consistency checks only; these do not test an implemented field algorithm."""

import hashlib
import json
from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "configs/design/outdoor_differentiable_field_v1.json"


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Nonfinite JSON value: {value}")


def _loads(text):
    return json.loads(
        text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant,
    )


@pytest.fixture
def design():
    return _loads(DESIGN.read_text(encoding="utf-8"))


@pytest.mark.parametrize("text", ['{"a": 1, "a": 2}', '{"a": NaN}', '[Infinity]'])
def test_contract_reader_rejects_ambiguous_or_nonfinite_json(text):
    with pytest.raises(ValueError):
        _loads(text)


def test_design_cannot_be_mistaken_for_a_runnable_preset(design):
    assert design["schema"] == "gmmapro.outdoor_field_design.v1"
    assert design["status"] == "design_only_not_runnable"
    assert design["execution_ready"] is False
    assert design["algorithm_implemented"] is False
    assert "extends" not in design
    assert DESIGN.parent.name == "design"
    assert all(stage["status"] == "not_implemented" for stage in design["stages"])


def test_reference_configs_are_pinned_without_modifying_baseline_lock(design):
    assert set(design["reference_configs"]) == set(design["reference_config_sha256"])
    for name, relative_path in design["reference_configs"].items():
        source = (ROOT / relative_path).resolve()
        assert ROOT in source.parents
        assert source.is_file()
        assert hashlib.sha256(source.read_bytes()).hexdigest() == design["reference_config_sha256"][name]
    baseline = _loads((ROOT / design["reference_configs"]["evaluation"]).read_text())
    assert baseline["no_own_method"] is True
    assert baseline["methods"] == ["OVI", "RayFronts", "NACLIP-3D", "Trident-3D", "ConceptFusion"]


def test_development_and_transfer_partition_the_public_suite(design):
    baseline = _loads((ROOT / design["reference_configs"]["evaluation"]).read_text())
    dev = design["development_scenes"]
    assert {(s["dataset"], s["sequence"], s["registered_frames"]) for s in dev} == {
        ("kitti360", 0, 955), ("semantickitti", 8, 4071),
    }
    assert len(dev) == 2
    for dataset, transfer in design["transfer_sequences"].items():
        development = {s["sequence"] for s in dev if s["dataset"] == dataset}
        assert len(set(transfer)) == len(transfer)
        assert development.isdisjoint(transfer)
        assert development | set(transfer) == set(baseline[f"{dataset}_sequences"])
    assert design["stage_seed_policy"] == {"development": [0], "final": [0, 1, 2]}
    assert "Previously exposed" in design["transfer_disclosure"]


def test_dependency_graphs_are_ordered_acyclic_and_have_no_unknown_parents(design):
    seen = set()
    for stage in design["stages"]:
        assert stage["id"] not in seen
        assert set(stage["depends_on"]) <= seen
        seen.add(stage["id"])
    assert seen == {f"M{i}" for i in range(7)}
    seen = set()
    for ablation in design["ablations"]:
        assert ablation["id"] not in seen
        assert ablation["parent"] is None or ablation["parent"] in seen
        seen.add(ablation["id"])
    assert seen == {"B7", "B18", "Q", "R", "F", "D", "O", "S"}


def test_design_preserves_primary_evaluation_geometry_and_instance_rules(design):
    baseline = _loads((ROOT / design["reference_configs"]["evaluation"]).read_text())
    evaluation = design["evaluation"]
    assert evaluation["protocol"] == baseline["name"]
    for key in ("surface_grid_m", "knn_k", "range_edges_m", "instance_min_points"):
        assert evaluation[key] == baseline[key]
    assert [evaluation["primary_radius_m"], *evaluation["sensitivity_radii_m"]] == baseline["radii_m"]
    assert evaluation["instance_conditions"] == ["native", "cc26"]
    assert evaluation["online_identity_switches_from_final_map"] is None
    assert "sequence" in evaluation["resampling_unit"]


def test_budget_and_isolation_requirements_are_explicit_not_achieved_results(design):
    assert all(value is False for value in design["invariants"].values())
    defaults = design["numeric_design_defaults"]
    assert "not validated" in defaults["status"]
    assert defaults["evidence"]["top_k_objects"] == 4
    assert defaults["field"]["initial_max_modes_per_parent"] == 4
    assert defaults["field"]["native_geometry_splits"] is False
    assert defaults["diffusion"]["dense_matrix_solve"] is False
    assert defaults["diffusion"]["lambda_preregistered_ablation"] == [0.0, 0.1, 0.3]
    assert design["operations"]["maximum_concurrent_gpus"] == 2
    assert design["operations"]["new_model_or_dataset_download"] is False
    assert "target_not_promise" in design["gates"]
    assert "measured_results" not in design
    assert design["gates"]["microbench_target"]["microbench_is_end_to_end_claim"] is False


def test_source_commit_references_are_resolved_not_claimed_executed(design):
    assert len(design["research_sources"]) == 4
    for source in design["research_sources"]:
        assert source["repo"].startswith("https://github.com/")
        assert re.fullmatch(r"[0-9a-f]{40}", source["head_resolved"])
        assert source["borrow"] and source["do_not_borrow"]
        assert "head_inspected" not in source
