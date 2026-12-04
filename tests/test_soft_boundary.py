import numpy as np
from gmmapro.segmentation import SoftBoundaryConfig, soft_boundary_assignment


def test_soft_boundary_keeps_eroded_seeds_and_limits_top2_to_component_band():
    labels = np.ones((7, 8), np.int32)
    labels[:, 4:] = 2
    depth = np.ones_like(labels, np.float32)
    support = np.ones_like(depth)
    components = np.ones_like(labels)
    history = np.zeros_like(labels)
    history[:, 4:] = 2
    seeds, top2, weights, boundary = soft_boundary_assignment(
        labels, depth, support, history, components,
        SoftBoundaryConfig(erosion_radius_px=1, boundary_band_px=1),
    )
    assert seeds[3, 1] == 1 and seeds[3, 6] == 2
    assert boundary[3, 3] and boundary[3, 4]
    assert set(top2[3, 3]) == {1, 2}
    np.testing.assert_allclose(weights[3, 3].sum(), 1.0)
    assert tuple(weights[3, 0]) == (1.0, 0.0)
