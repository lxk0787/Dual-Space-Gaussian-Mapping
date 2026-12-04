"""Auditable readout footprints and display-only scalar semantic projection.

No language vectors are written to Gaussians. Free rows always remain uncolored.
"""
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .io import sha256


def summary(values):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Finite, nonempty measurements required')
    return dict(n=len(values), mean=float(values.mean()),
                std=float(values.std(ddof=1)) if len(values) > 1 else None,
                p50=float(np.percentile(values, 50)), p95=float(np.percentile(values, 95)),
                min=float(values.min()), max=float(values.max()))


def file_inventory(groups):
    """Logical file sizes, resolving symlinks and counting an inode only once.

    Totals are logical serialized bytes, NOT filesystem allocated blocks or RAM.
    Explicit paths only: unrelated run logs and weights cannot leak into totals.
    """
    rows, seen, totals = [], {}, {}
    for group, paths in groups.items():
        total = 0
        for path in paths:
            path = Path(path)
            if not path.is_file():
                raise FileNotFoundError(path)
            resolved = path.resolve(); stat = resolved.stat(); key = (stat.st_dev, stat.st_ino)
            duplicate = seen.get(key)
            rows.append(dict(group=group, path=str(path), resolved=str(resolved),
                             bytes=stat.st_size, sha256=sha256(path),
                             counted=duplicate is None, duplicate_of=duplicate))
            if duplicate is None:
                total += stat.st_size; seen[key] = str(path)
        totals[group] = total
    return dict(files=rows, group_bytes=totals, unique_serialized_bytes=sum(totals.values()),
                scope='Logical on-disk bytes; symlink/hardlink aliases counted once. Not resident memory.')


def scalar_query_field(indptr, columns, mass, objects, feature_ids, features, query, *, is_free=None):
    """Sparse responsibility-weighted object cosine; NaN = no usable evidence.

    Shared parents retain mixed evidence: never impose a permanent top-1 label.
    This is a query-time diagnostic, not a posterior semantic probability.
    """
    ids = np.asarray(feature_ids, np.int64); features = np.asarray(features, float)
    objects = np.asarray(objects, np.int64); query = np.asarray(query, float)
    if features.ndim != 2 or features.shape != (len(ids), len(query)) or len(np.unique(ids)) != len(ids):
        raise ValueError('Invalid object feature table')
    if not np.isfinite(query).all() or np.linalg.norm(query) <= 1e-12:
        raise ValueError('Invalid text feature')
    mass = np.asarray(mass, float)
    if not np.isfinite(mass).all() or np.any(mass < 0):
        raise ValueError('Responsibilities must be finite and nonnegative')
    matrix = csr_matrix((mass, columns, indptr), shape=(len(indptr)-1, len(objects)))
    norm = np.linalg.norm(features, axis=1)
    valid = np.isfinite(features).all(1) & (norm > 1e-12) & (ids > 0)
    lookup = {int(i): float(v @ query / (n*np.linalg.norm(query)))
              for i, v, n in zip(ids[valid], features[valid], norm[valid])}
    usable = np.asarray([int(i) in lookup for i in objects], float)
    object_score = np.asarray([lookup.get(int(i), 0.) for i in objects])
    den = np.asarray(matrix @ usable).ravel(); num = np.asarray(matrix @ object_score).ravel()
    answer = np.full(len(den), np.nan)
    np.divide(num, den, out=answer, where=den > 0)
    if is_free is not None:
        is_free = np.asarray(is_free, bool)
        if is_free.shape != answer.shape:
            raise ValueError('Wrong free mask shape')
        answer[is_free] = np.nan
    return answer


def capture_inventory(manifest, config, root):
    """Current loader inputs, rather than a hypothetical compact deployment.

    Indoor final selected-view pickle is required by load_objects and must not
    be hidden behind object_table.npz's cached online embeddings.
    """
    root = Path(root); inside = Path(manifest['indoor']); outside = Path(manifest['outdoor'])
    pickles = list(inside.parent.glob('cropformer_inst/inst_sem_siglip-l-16-384_*.pkl'))
    if len(pickles) != 1:
        raise ValueError('Exactly one frozen official selected-view artifact required')
    native = Path(manifest['planning_geometry']['source'])/'map.gmmap'
    groups = dict(
        native_geometry=[native],
        indoor_query_inputs=[inside/'object_table.npz', inside/'lineage_instance_gmm.bin',
                             pickles[0], inside.parent/'launcher.resolved.json'],
        outdoor_query_inputs=[outside/'field_map/field_query.npz',
                              outside/'maps/gmmap/object_language_bank.npz'],
        collision_export=[Path(config['geometry'])],
        terrain=[Path('/runs/go2w_refined_20261107/capture3/ground-support-complete/ground_support.npz'), root/'ramps.json'],
        profile_and_pose=[Path(manifest['profiles'])],
    )
    profile = json.loads(Path(manifest['profiles']).read_text())
    groups['profile_and_pose'].append(Path(profile['trajectory'])/'trajectory.npz')
    inventory = file_inventory(groups); b = inventory['group_bytes']
    inventory.update(
        geometry_plus_query_readout_bytes=b['native_geometry']+b['indoor_query_inputs']+b['outdoor_query_inputs'],
        current_planning_query_input_bytes=sum(b[k] for k in b if k != 'native_geometry'),
        archive_plus_current_input_bytes=inventory['unique_serialized_bytes'],
        exclusions=['raw RGB/depth, sensor surface display assets, checkpoints, code, logs, replay journals, transient search indexes'],
        scope_note='Readout-only inputs, NOT a minimal package and NOT a complete resumable mapper. '
                   'Current planner uses collision_export instead of native_geometry; do not add both for a runtime claim. '
                   'Indoor selected-view pickle contains multiple views, not just one vector per object.')
    # Account for large saved observation state and unused exports separately.
    archive_groups = {}
    for domain, folder in [('indoor', inside), ('outdoor', outside/'maps/gmmap'), ('outdoor_field', outside/'field_map')]:
        archive_groups[domain] = sorted(p for p in folder.rglob('*') if p.is_file())
    inventory['saved_mapping_artifact_directories'] = file_inventory(archive_groups)
    return inventory
