import numpy as np
from gmmapro.navigation.scene_visualization import camera, rays, project, cutaway, ellipsoid_mesh, rings


def test_ray_project_pixel_centers_and_camera_orientation():
    c = camera([4, -5, 6], [0, 0, 0], width=32, height=24)
    r = rays(c)
    p = r[..., :3]+r[..., 3:]*3.
    y, x = np.mgrid[:24, :32]
    np.testing.assert_allclose(project(p, c), np.stack([x, y], -1), atol=1e-5)
    assert np.isnan(project([c['eye']-c['rotation'][:, 2]], c)).all()


def test_cutaway_is_nonmutating_and_drops_crossing_triangles():
    tri = np.array([[[0,0,0], [1,0,0], [0,1,0]], [[0,0,0], [1,0,2], [0,1,0]]], float)
    before = tri.copy()
    assert len(cutaway(tri, 1)) == 1
    np.testing.assert_array_equal(tri, before)


def test_ellipsoid_all_vertices_respect_sigma_and_translation():
    import pytest
    pytest.importorskip('open3d')
    m = np.array([[1,2,3], [-2,1,4.]])
    q = np.array([np.diag([1,4,9]), np.diag([4,1,1])], float)
    tri = ellipsoid_mesh(m, q, sigma=2.)
    half = len(tri)//2
    for i in range(2):
        delta = tri[i*half:(i+1)*half]-m[i]
        d = np.einsum('...i,ij,...j->...', delta, np.linalg.inv(q[i]), delta)
        np.testing.assert_allclose(d, 4., atol=1e-10)
    assert len(rings(m, q)) == 6
