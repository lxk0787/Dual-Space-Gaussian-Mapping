"""Geometry-only bridge: no object table, instance evidence or language readout.

Call ``extract_components`` directly on the 3D branch's native map at a stable
revision, or use ``load_geometry_map`` for frozen-map experiments. The caller
must synchronize live map updates; this module does not implement online locks.
"""
import os
import numpy as np


def load_geometry_map(path, native_module=None):
    if native_module is None:
        from gmmapro.backends.gmmap_instance import load_native_module
        native_module = load_native_module()
    cfg = native_module.MapConfig()
    cfg.use_cuda = False
    native = native_module.InstanceMap(cfg)
    native.load(os.fspath(path))
    return native


def extract_components(native, occupied, origin):
    """Same exported geometry as the backend adapter, without reading labels.

    Returns sorted IDs, float64 centers/covariances and explicit invalid count.
    Dropping invalid geometry is a diagnostic limitation, NOT fail-safe behavior.
    """
    rows = native.query_components(np.full(3, -1e6, np.float32), np.full(3, 1e6, np.float32), occupied)
    accepted = []; rejected = 0
    for row in rows:
        if bool(row['is_free']) == bool(occupied):raise ValueError('native component kind mismatch')
        mean = np.asarray(row['mean'], np.float64)
        cov = np.asarray(row['covariance'], np.float64)
        if not np.isfinite(mean).all() or not np.isfinite(cov).all() or np.linalg.eigvalsh(cov).min() <= 0:
            rejected += 1;continue
        accepted.append((int(row['component_id']), mean-np.asarray(origin), cov))
    accepted.sort(key=lambda x:x[0])
    return dict(ids=np.array([x[0] for x in accepted], np.uint64),
        means=np.array([x[1] for x in accepted], np.float64).reshape(-1, 3),
        covariances=np.array([x[2] for x in accepted], np.float64).reshape(-1, 3, 3)), rejected
