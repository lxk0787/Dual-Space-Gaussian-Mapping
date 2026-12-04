"""Query-time language at object/region level, never on a Gaussian."""
import numpy as np
from scipy.sparse import csr_matrix


def query_language(responsibility, entity_ids, bank, text_features, label_ids, *, reject_score=0., gradients=None):
    text = np.asarray(text_features, np.float64)
    labels = np.asarray(label_ids, np.uint16)
    if text.ndim != 2 or len(text) != len(labels) or len(set(map(int, labels))) != len(labels) or np.any(labels == 0):
        raise ValueError('unique positive query vocabulary required')
    norm = np.linalg.norm(text, axis=1, keepdims=True)
    if not np.isfinite(text).all() or np.any(norm <= 0):
        raise ValueError('finite nonzero text vectors required')
    text = text / norm
    # Sort semantic IDs for order-independent exact ties.
    order = np.argsort(labels); labels, text = labels[order], text[order]
    records = {int(r['track_id']): r for r in bank.records(stable_only=True)}
    cosine = np.zeros((len(entity_ids), len(labels)))
    available = np.zeros(len(entity_ids), bool)
    for i, entity in enumerate(entity_ids):
        if int(entity) in records:
            vector = np.asarray(records[int(entity)]['prototype'], np.float64)
            if len(vector) != text.shape[1]:
                raise ValueError('image/text feature space mismatch')
            cosine[i] = (vector / max(np.linalg.norm(vector), 1e-12)) @ text.T
            available[i] = True
    score = responsibility @ cosine
    supported = np.asarray(responsibility @ available.astype(float)).ravel() > 0
    winner = np.argmax(score, axis=1); confidence = score[np.arange(len(score)), winner]
    output = np.where(supported & (confidence >= reject_score), labels[winner], 0).astype(np.uint16)
    derivative = None
    if gradients is not None:
        derivative = np.stack([g @ cosine for g in gradients], axis=-1)
    return output, confidence.astype(np.float32), derivative


def sample_observed_support_grid(snapshot, ledger, config):
    """Optional S: occupied ellipsoid-grid intersections near real observed support.

    No GT or class-conditioned density; streaming per-mode AABBs bound allocation.
    The grid is the fixed 0.5m publication grid, not a new stored voxel map.
    """
    from scipy.spatial import cKDTree
    lookup = {int(cid): i for i, cid in enumerate(snapshot.ids)}
    chunks = []
    for _, mode in sorted(ledger.modes.items()):
        if mode.parent not in lookup:
            continue
        points = np.array([p for s in mode.supports.values() for p in s['points']], float).reshape(-1, 3)
        if not len(points):
            continue
        # Enumerate only cells near retained observations. A large unseen AABB
        # never causes a volume-sized allocation or hallucinated surface.
        cells = np.rint(points / .5).astype(np.int64)
        offsets = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)])
        xyz = np.unique((cells[:, None, :] + offsets[None]).reshape(-1, 3), axis=0) * .5
        i = lookup[mode.parent]
        inv = np.linalg.inv(snapshot.covariances[i] + np.eye(3) * config.covariance_regularizer)
        delta = xyz - snapshot.means[i]
        keep = np.einsum('ni,ij,nj->n', delta, inv, delta) <= config.support_sigma ** 2
        keep &= cKDTree(points).query(xyz)[0] <= config.support_radius_m
        chunks.append(xyz[keep])
    return np.unique(np.concatenate(chunks), axis=0).astype(np.float32) if chunks else np.empty((0, 3), np.float32)
