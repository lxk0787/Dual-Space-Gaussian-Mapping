import json
from pathlib import Path

import numpy as np
import pytest

from gmmapro.outdoor.instance_spatial_modes import (
    ComponentEntitySpatialEvidence,
    InstanceSpatialModeConfig,
    ReversibleInstanceSpatialModes,
)


def _observation(component, entity, points):
    return ComponentEntitySpatialEvidence(
        component, entity, np.asarray(points, np.float64).reshape(-1, 3)
    )


def _state(modes):
    return {
        key: (value.points.copy(), value.count, value.sum_xyz.copy(), set(value.views))
        for key, value in modes._modes.items()
    }


def _assert_state_equal(first, second):
    assert first.keys() == second.keys()
    for key in first:
        assert np.array_equal(first[key][0], second[key][0])
        assert first[key][1] == second[key][1]
        assert np.array_equal(first[key][2], second[key][2])
        assert first[key][3] == second[key][3]


def _assert_component_index_exact(modes):
    reference = {}
    for component, entity in modes._modes:
        reference.setdefault(component, set()).add(entity)
    assert modes._entities_by_component == reference


def test_spatial_modes_rollback_exactly_restores_points_moments_and_views():
    modes = ReversibleInstanceSpatialModes()
    first = [_observation(10, 7, [[0, 0, 0], [0.1, 0, 0]])]
    modes.update(1, first, occupied_component_ids=(10,))
    before = _state(modes)
    modes.update(
        2,
        [
            _observation(10, 7, [[0.3, 0, 0]]),
            _observation(10, 8, [[2, 0, 0]]),
        ],
        occupied_component_ids=(10,),
    )
    modes.rollback(2)
    _assert_component_index_exact(modes)
    _assert_state_equal(_state(modes), before)
    assert modes.statistics()["rollbacks"] == 1


def test_spatial_modes_never_accept_free_or_unlisted_component_ids():
    modes = ReversibleInstanceSpatialModes()
    modes.update(
        1,
        [_observation(10, 7, [[0, 0, 0]]), _observation(99, 8, [[1, 0, 0]])],
        occupied_component_ids=(10,),
    )
    assert set(modes._modes) == {(10, 7)}


def test_spatial_modes_fuse_remove_and_commit_barrier_are_ordered():
    modes = ReversibleInstanceSpatialModes()
    modes.update(
        1,
        [_observation(10, 7, [[0, 0, 0]]), _observation(11, 7, [[1, 0, 0]])],
        occupied_component_ids=(10, 11),
    )
    modes.migrate_lineage_events((("fuse", 20, (11, 10)),))
    _assert_component_index_exact(modes)
    assert set(modes._modes) == {(20, 7)}
    assert modes._modes[(20, 7)].count == 2
    assert np.array_equal(modes._modes[(20, 7)].sum_xyz, [1, 0, 0])
    assert modes.statistics()["lineage_commit_barriers"] == 1
    with pytest.raises(KeyError):
        modes.rollback(1)
    modes.migrate_lineage_events((("remove", 0, (20,)),))
    _assert_component_index_exact(modes)
    assert not modes._modes
    assert modes.statistics()["lineage_removals"] == 1


def test_rollback_journal_has_explicit_bounded_horizon():
    modes = ReversibleInstanceSpatialModes(
        InstanceSpatialModeConfig(rollback_horizon_frames=2)
    )
    for frame in range(1, 5):
        modes.update(
            frame, [_observation(10, 7, [[frame, 0, 0]])],
            occupied_component_ids=(10,),
        )
    assert sorted(modes._journal) == [3, 4]
    assert modes.statistics()["journal_frames"] == 2
    assert modes.statistics()["accounted_payload_lower_bound_bytes"] > 0
    with pytest.raises(KeyError):
        modes.rollback(2)


def test_spatial_mode_serialization_roundtrip_preserves_final_decode(tmp_path):
    modes = ReversibleInstanceSpatialModes(
        InstanceSpatialModeConfig(support_radius_m=0.3)
    )
    observations = [
        _observation(10, 7, [[0, 0, 0]]),
        _observation(10, 8, [[2, 0, 0]]),
    ]
    modes.update(1, observations, occupied_component_ids=(10,))
    modes.update(2, observations, occupied_component_ids=(10,))
    path = tmp_path / "serialized_map" / "instance_spatial_modes.npz"
    metadata = modes.save(path)
    second_path = tmp_path / "serialized_map" / "instance_spatial_modes_copy.npz"
    modes.save(second_path)
    assert path.read_bytes() == second_path.read_bytes()
    restored = ReversibleInstanceSpatialModes.load(path, modes.config)
    _assert_component_index_exact(restored)
    _assert_state_equal(_state(restored), _state(modes))
    xyz = np.asarray([[0.1, 0, 0], [1.9, 0, 0], [9, 0, 0]])
    args = (xyz, np.asarray([1, 1, 1]), np.asarray([10, 10, 10]))
    rows = [(10, 7, 0.5), (10, 8, 0.5)]
    assert np.array_equal(modes.partition(*args, rows), restored.partition(*args, rows))
    assert metadata["bytes"] == path.stat().st_size
    assert metadata["modes"] == 2


def test_partition_is_bounded_to_real_local_support_and_needs_two_committed_modes():
    modes = ReversibleInstanceSpatialModes(
        InstanceSpatialModeConfig(support_radius_m=0.3)
    )
    observations = [
        _observation(10, 7, [[0, 0, 0]]),
        _observation(10, 8, [[2, 0, 0]]),
    ]
    modes.update(1, observations, occupied_component_ids=(10,))
    modes.update(2, observations, occupied_component_ids=(10,))
    xyz = np.asarray([[0.1, 0, 0], [1, 0, 0], [1.9, 0, 0], [8, 0, 0]])
    baseline = np.asarray([3, 3, 3, 3])
    components = np.asarray([10, 10, 10, 10])

    unchanged = modes.partition(xyz, baseline, components, [(10, 7, 1.0)])
    assert np.array_equal(unchanged, baseline)

    decoded, diagnostics = modes.partition(
        xyz, baseline, components, [(10, 7, 0.5), (10, 8, 0.5)],
        return_diagnostics=True,
    )
    assert decoded.tolist() == [4, 3, 5, 3]
    assert diagnostics["split_cores"] == 1
    assert diagnostics["supported_points"] == 2


def test_partition_rejects_graph_rows_until_spatial_modes_are_multiview():
    modes = ReversibleInstanceSpatialModes()
    modes.update(
        1,
        [_observation(10, 7, [[0, 0, 0]]), _observation(10, 8, [[1, 0, 0]])],
        occupied_component_ids=(10,),
    )
    baseline = np.asarray([1, 1])
    decoded = modes.partition(
        np.asarray([[0, 0, 0], [1, 0, 0]]), baseline, np.asarray([10, 10]),
        [(10, 7, 0.5), (10, 8, 0.5)],
    )
    assert np.array_equal(decoded, baseline)


def test_partition_never_borrows_support_from_another_native_component():
    modes = ReversibleInstanceSpatialModes(
        InstanceSpatialModeConfig(support_radius_m=0.5)
    )
    modes.update(
        1,
        [_observation(10, 7, [[0, 0, 0]]), _observation(10, 8, [[1, 0, 0]])],
        occupied_component_ids=(10,),
    )
    xyz = np.asarray([[0, 0, 0], [1, 0, 0]])
    baseline = np.asarray([1, 1])
    components = np.asarray([11, 11])
    decoded = modes.partition(
        xyz, baseline, components, [(10, 7, 0.5), (10, 8, 0.5)]
    )
    assert np.array_equal(decoded, baseline)


def test_partition_tie_breaks_by_entity_id_deterministically():
    modes = ReversibleInstanceSpatialModes(
        InstanceSpatialModeConfig(support_radius_m=2.0)
    )
    modes.update(
        1,
        [_observation(10, 9, [[-1, 0, 0]]), _observation(10, 7, [[1, 0, 0]])],
        occupied_component_ids=(10,),
    )
    modes.update(
        2,
        [_observation(10, 9, [[-1, 0, 0]]), _observation(10, 7, [[1, 0, 0]])],
        occupied_component_ids=(10,),
    )
    # A second point gives entity 9 nonempty support so the core is actually split.
    xyz = np.asarray([[0, 0, 0], [-1, 0, 0]])
    decoded = modes.partition(
        xyz, np.asarray([1, 1]), np.asarray([10, 10]),
        [(10, 9, 0.5), (10, 7, 0.5)],
    )
    assert decoded[0] != decoded[1]
    # Sorted entity allocation assigns entity 7 first, hence the lower new ID.
    assert decoded.tolist() == [2, 3]


def test_evidence_gate_rejects_modes_that_never_cooccur():
    modes = ReversibleInstanceSpatialModes(
        InstanceSpatialModeConfig(evidence_gate_enabled=True)
    )
    for frame in (1, 2):
        modes.update(
            frame, [_observation(10, 7, [[0, 0, 0]])],
            occupied_component_ids=(10,),
        )
    for frame in (3, 4):
        modes.update(
            frame, [_observation(10, 8, [[2, 0, 0]])],
            occupied_component_ids=(10,),
        )
    baseline = np.asarray([1, 1])
    decoded, diagnostics = modes.partition(
        np.asarray([[0, 0, 0], [2, 0, 0]]), baseline, np.asarray([10, 10]),
        [(10, 7, 0.5), (10, 8, 0.5)], return_diagnostics=True,
    )
    assert np.array_equal(decoded, baseline)
    assert diagnostics["gate_rejected_joint_view_pairs"] == 1


def test_evidence_gate_rejects_overlapping_spatial_support():
    modes = ReversibleInstanceSpatialModes(
        InstanceSpatialModeConfig(evidence_gate_enabled=True)
    )
    observations = [
        _observation(10, 7, [[0, 0, 0]]),
        _observation(10, 8, [[0.3, 0, 0]]),
    ]
    modes.update(1, observations, occupied_component_ids=(10,))
    modes.update(2, observations, occupied_component_ids=(10,))
    baseline = np.asarray([1, 1])
    decoded, diagnostics = modes.partition(
        np.asarray([[0, 0, 0], [0.3, 0, 0]]), baseline, np.asarray([10, 10]),
        [(10, 7, 0.5), (10, 8, 0.5)], return_diagnostics=True,
    )
    assert np.array_equal(decoded, baseline)
    assert diagnostics["gate_rejected_support_gap_pairs"] == 1


def test_evidence_gate_fails_closed_when_three_mode_pairs_are_not_transitive():
    modes = ReversibleInstanceSpatialModes(
        InstanceSpatialModeConfig(evidence_gate_enabled=True)
    )
    observations = [
        _observation(10, 7, [[0, 0, 0]]),
        _observation(10, 8, [[1, 0, 0]]),
        _observation(10, 9, [[1.1, 0, 0]]),
    ]
    modes.update(1, observations, occupied_component_ids=(10,))
    modes.update(2, observations, occupied_component_ids=(10,))
    baseline = np.asarray([1, 1, 1])
    decoded, diagnostics = modes.partition(
        np.asarray([[0, 0, 0], [1, 0, 0], [1.1, 0, 0]]),
        baseline, np.asarray([10, 10, 10]),
        [(10, 7, 0.4), (10, 8, 0.3), (10, 9, 0.3)],
        return_diagnostics=True,
    )
    assert np.array_equal(decoded, baseline)
    assert diagnostics["gate_rejected_support_gap_pairs"] == 1


def test_evidence_gate_preserves_largest_mode_on_baseline_id():
    modes = ReversibleInstanceSpatialModes(
        InstanceSpatialModeConfig(evidence_gate_enabled=True)
    )
    observations = [
        _observation(10, 7, [[0, 0, 0], [0.1, 0, 0]]),
        _observation(10, 8, [[2, 0, 0]]),
    ]
    modes.update(1, observations, occupied_component_ids=(10,))
    modes.update(2, observations, occupied_component_ids=(10,))
    decoded, diagnostics = modes.partition(
        np.asarray([[0, 0, 0], [0.1, 0, 0], [2, 0, 0], [9, 0, 0]]),
        np.asarray([4, 4, 4, 4]), np.asarray([10, 10, 10, 10]),
        [(10, 7, 0.6), (10, 8, 0.4)], return_diagnostics=True,
    )
    assert decoded.tolist() == [4, 4, 5, 4]
    assert diagnostics["output_instances"] == 2
    assert diagnostics["gate_rejected_joint_view_pairs"] == 0
    assert diagnostics["gate_rejected_support_gap_pairs"] == 0


def test_new_presets_are_opt_in_and_keep_expected_semantic_parents():
    root = Path(__file__).parents[1] / "configs" / "benchmark"
    v57 = json.loads((root / "semantickitti_outdoor_v57_fastsam_spatial_modes_dev.json").read_text())
    v58 = json.loads((root / "semantickitti_outdoor_v58_fastsam_language_spatial_modes_dev.json").read_text())
    assert v57["extends"] == "semantickitti_outdoor_v55_fastsam_proposals_dev.json"
    assert v58["extends"] == "semantickitti_outdoor_v56_fastsam_language_dev.json"
    for payload in (v57, v58):
        assert payload["evaluation"]["online_instance_graph"]["spatial_mode_partition"] == {"enabled": True}
        assert payload["protocol"]["gt_used_for_inference"] is False

    v59 = json.loads((root / "semantickitti_outdoor_v59_fastsam_spatial_evidence_gate_dev.json").read_text())
    v60 = json.loads((root / "semantickitti_outdoor_v60_fastsam_language_spatial_evidence_gate_dev.json").read_text())
    assert v59["extends"] == "semantickitti_outdoor_v57_fastsam_spatial_modes_dev.json"
    assert v60["extends"] == "semantickitti_outdoor_v58_fastsam_language_spatial_modes_dev.json"
    for payload in (v59, v60):
        assert payload["evaluation"]["online_instance_graph"]["spatial_mode_partition"] == {"evidence_gate_enabled": True}
