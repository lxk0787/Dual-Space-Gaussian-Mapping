"""CPU-only geometry rendering. No invented RGB, no changes to evaluation maps."""
import numpy as np


def camera(eye, target, width=640, height=440, fov=52., up=(0., 0., 1.)):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    forward = target-eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(forward, [0., 1., 0.])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return dict(eye=eye, rotation=np.stack([right, down, forward], axis=1),
                width=width, height=height, focal=.5*width/np.tan(np.deg2rad(fov)/2))


def rays(cam):
    y, x = np.mgrid[:cam['height'], :cam['width']]
    local = np.stack([(x+.5-cam['width']/2)/cam['focal'],
                      (y+.5-cam['height']/2)/cam['focal'], np.ones_like(x)], axis=-1)
    direction = local @ cam['rotation'].T
    return np.concatenate([np.broadcast_to(cam['eye'], direction.shape), direction], axis=-1).astype('float32')


def project(points, cam):
    p = (np.asarray(points)-cam['eye']) @ cam['rotation']
    valid = p[..., 2] > 1e-6
    uv = p[..., :2]/np.where(valid, p[..., 2], 1.)[..., None]*cam['focal']
    uv += [cam['width']/2-.5, cam['height']/2-.5]
    uv[~valid] = np.nan
    return uv


def cutaway(triangles, z):
    """Visualization only: drop triangles crossing/above the disclosed z plane."""
    a = np.asarray(triangles)
    return a[np.max(a[..., 2], axis=1) <= z]


def ellipsoid_mesh(means, covariances, sigma=2.):
    """All components, fixed 8-resolution tessellation, used ONLY for pictures."""
    import open3d as o3d
    unit = o3d.geometry.TriangleMesh.create_sphere(radius=1., resolution=8)
    u, f = np.asarray(unit.vertices), np.asarray(unit.triangles)
    w, v = np.linalg.eigh(covariances)
    if np.any(w <= 0):
        raise ValueError('Non-SPD visualization geometry')
    transform = v * (sigma*np.sqrt(w))[:, None, :]
    vertices = np.einsum('nj,kij->kni', u, transform) + np.asarray(means)[:, None, :]
    return vertices[:, f].reshape(-1, 3, 3)


def rings(means, covariances, sigma=1.):
    w, v = np.linalg.eigh(covariances)
    transform = v * (sigma*np.sqrt(w))[:, None, :]
    theta = np.linspace(0, 2*np.pi, 33)
    curves = []
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        p = np.zeros((len(theta), 3))
        p[:, a], p[:, b] = np.cos(theta), np.sin(theta)
        curves.append(np.einsum('nj,kij->kni', p, transform)+np.asarray(means)[:, None, :])
    return np.concatenate(curves)


def render(triangles, cam, color=(.68, .76, .85)):
    """Full triangle raycast with depth, face-normal shading and fake materials.

    Output is a geometry illustration, NOT a recorded RGB/appearance estimate.
    """
    import open3d as o3d
    from gmmapro.navigation.ompl_common import ray_scene
    triangles = np.asarray(triangles)
    background = np.array([.95, .965, .98])
    rgb = np.broadcast_to(background, (cam['height'], cam['width'], 3)).copy()
    if not len(triangles):
        return rgb
    result = ray_scene(triangles).cast_rays(o3d.core.Tensor(rays(cam)), nthreads=2)
    depth = result['t_hit'].numpy()
    hit = np.isfinite(depth)
    normal = result['primitive_normals'].numpy()[hit]
    light = np.array([.3, -.4, .85]); light /= np.linalg.norm(light)
    shade = .35+.5*np.abs(normal @ light)+.15*np.abs(normal[:, 2])
    # Surface-orientation tint is synthetic and deliberately not semantic.
    material = np.broadcast_to(np.asarray(color), (len(normal), 3)).copy()
    horizontal = np.abs(normal[:, 2]) > .85
    material[horizontal] = [.82, .78, .67]
    rgb[hit] = np.clip(material*shade[:, None], 0, 1)
    return rgb
