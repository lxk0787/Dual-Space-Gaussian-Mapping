import numpy as np
import pytest

from gmmapro.core.gaussian_shape import bures_squared, psd_root
from gmmapro.representation.incremental_instance_gmm import IncrementalObjectMixture, WeightedSurfaceCell


def test_bures_diagonal_symmetry_rotation_and_scaling():
    a, b = np.diag([4., 1., 0.]), np.diag([1., 9., 0.])
    assert bures_squared(a, b) == pytest.approx(5.)
    assert bures_squared(b, a) == pytest.approx(5.)
    q = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))[0]
    assert bures_squared(q @ a @ q.T, q @ b @ q.T) == pytest.approx(5., abs=1e-7)
    assert bures_squared(a*9, b*9) == pytest.approx(45.)
    c = np.array([[2., -1., 0.], [-1., 2., 0.], [0., 0., 0.]])
    np.testing.assert_allclose(psd_root(c) @ psd_root(c), c, atol=1e-14)
    assert bures_squared(c, c) == pytest.approx(0., abs=1e-14)
    with pytest.raises(ValueError, match='semidefinite'):
        bures_squared(np.zeros((3, 3)), np.diag([-1., 2., 3.]))


def example(weight, rotation=np.eye(3), scale=1.):
    mixture = IncrementalObjectMixture(minimum_cells=2, shape_merge_weight=weight)
    for cid, (mean, cov) in enumerate((([0, 0, 0], np.diag([1., 1., .0001])),
                                     ([0, 0, 0], np.diag([.0001, 1., 1.])),
                                     ([.05, 0, 0], np.diag([1., 1., .0001])))):
        component = mixture._new_component()
        for key in (2*cid, 2*cid+1):
            cell = WeightedSurfaceCell(rotation @ np.array(mean) * scale, rotation @ cov @ rotation.T * scale**2, 1.)
            component.add(key, cell); mixture._membership[key] = component.component_id
        mixture._components.append(component)
    return mixture


def groups(mixture):
    return sorted(tuple(sorted(c.members)) for c in mixture._components)


def test_shapes_prevent_equal_centroid_cross_normal_merge_without_changing_mass():
    old, new = example(0), example(.25)
    assert old._merge_once() and new._merge_once()
    assert groups(old) == [(0, 1, 2, 3), (4, 5)]
    assert groups(new) == [(0, 1, 4, 5), (2, 3)]
    assert new.effective_mass == old.effective_mass == 6
    pooled = sum((c.sum_outer for c in new._components))
    np.testing.assert_allclose(pooled, sum((c.sum_outer for c in old._components)))
    # Mutation must invalidate all shape state, not reuse a previous merge root.
    new.remove(4); new.remove(5)
    new.upsert(0, WeightedSurfaceCell([2, 0, 0], np.eye(3), 1))
    assert new._merge_once()
    assert groups(new) == [(0, 1, 2, 3)]


def test_merge_is_rigid_scale_equivariant_and_deterministic():
    rotation = np.linalg.qr(np.random.default_rng(18).normal(size=(3, 3)))[0]
    for scale in (.01, 1., 100.):
        m = example(.25, rotation, scale); m._merge_once()
        assert groups(m) == [(0, 1, 4, 5), (2, 3)]


def test_hard_boundary_still_blocks_shape_merge():
    m = example(.25)
    m._segment_boundary_score = lambda a, b: 1.
    assert not m._merge_once()
    assert m.component_count == 3


@pytest.mark.parametrize('value', [-1., float('nan'), float('inf')])
def test_invalid_weight(value):
    with pytest.raises(ValueError):
        IncrementalObjectMixture(shape_merge_weight=value)


def test_online_backend_config_propagates_shape_weight():
    from gmmapro.backends.gmmap_instance import AssociationConfig
    from gmmapro.representation.lineage_gmm import LineageGMMConfig
    cfg = AssociationConfig(lineage_gmm_incremental=True, lineage_gmm_shape_merge_weight=.25,
                            identity_conditioned_lineage_gmm=True, lineage_gmm_external_surface_observations=True)
    assert cfg.lineage_gmm_shape_merge_weight == .25
    with pytest.raises(ValueError, match='incremental'):
        LineageGMMConfig(shape_merge_weight=.25)


def test_online_bank_keeps_identity_and_retractable_lineage_separate_from_shape():
    from gmmapro.representation.lineage_gmm import LineageGMMConfig, LineageGaussianBank
    bank = LineageGaussianBank(LineageGMMConfig(enabled=True, incremental=True,
        weighted_cells=True, shape_merge_weight=.25, component_budget=4,
        minimum_points_per_component=2, budget_rebalance_interval=1))
    grid = np.indices((4, 4)).reshape(2, -1).T * .03
    a = np.column_stack([grid, np.zeros(len(grid))])
    b = np.column_stack([np.ones(len(grid)), grid])
    bank.set_label_resolver({10: 1, 20: 2})
    bank.observe(10, a, view_key=0); bank.observe(20, b, view_key=0)
    bank.update_incremental_model(frame_index=1)
    assert set(bank.model().records['label']) == {1, 2}
    assert all(m.shape_merge_weight == .25 for m in bank._incremental_objects.values())
    bank.set_label_resolver({10: 1, 20: 1})
    bank.update_incremental_model(frame_index=2)
    assert set(bank.model().records['label']) == {1}
    bank.set_label_resolver({10: 1, 20: 2})
    bank.update_incremental_model(frame_index=3)
    assert set(bank.model().records['label']) == {1, 2}
    assert bank.model().component_count <= 4


def test_preset_changes_only_shape_weight_and_keeps_accepted_runtime():
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('shape_runner', root/'scripts/run-replica-benchmark.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    base = module.GMMAP_PRESETS['three_branch_indoor_v1']
    candidate = module.GMMAP_PRESETS['three_branch_shape_merge_dev_v1']
    assert candidate == dict(base, gmmap_lineage_gmm_shape_merge_weight=.25)
    spec = importlib.util.spec_from_file_location('coherent_entry', root/'scripts/run-three-branch.py')
    entry = importlib.util.module_from_spec(spec); spec.loader.exec_module(entry)
    command = entry.resolve('indoor', ['--gpu', '0', '--gmmap-cuda'], 'coherent')['command']
    assert 'three_branch_indoor_v1' in command
    assert '/runs/gmmap-build-shape-coherent-v1-cuda' in command
