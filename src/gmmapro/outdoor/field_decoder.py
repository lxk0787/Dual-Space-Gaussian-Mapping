"""Read-only local decoder: raw evidence is never replaced by optimized output."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from .responsibility_field import local_kernel, local_decode, fit_local_logits
from .field_diffusion import local_adjacency, anchored_diffusion


class FieldDecoder:
    def __init__(self, ledger):
        self.ledger = ledger; self.config = ledger.config
        self.cache = {}; self.dirty = set(); self.optimization_history = {}
        self.last_revision = -1

    def invalidate(self, parents=None):
        if parents is None:
            self.cache.clear()
        else:
            for parent in parents:
                self.cache.pop(int(parent), None)

    def _parent(self, parent):
        modes = [self.ledger.modes[mid] for mid in sorted(self.ledger.parents.get(parent, ()))]
        if not modes:
            return None
        rows = [m.moments() for m in modes]
        entities = sorted({e for r in rows for e in r})
        channels = np.array([0] + entities, np.int64)
        geometry = [m.geometry(self.config.mode_floor_m) for m in modes]
        means = np.array([g[0] for g in geometry]); cov = np.array([g[1] for g in geometry])
        masses = np.array([g[2] for g in geometry]); colors = np.array([g[3] for g in geometry])
        raw = np.full((len(modes), len(channels)), self.config.unary_floor)
        for i, r in enumerate(rows):
            for j, entity in enumerate(channels[1:], 1):
                raw[i, j] += r.get(int(entity)).weight if int(entity) in r else 0.
        raw /= raw.sum(1, keepdims=True)
        support = [np.array([p for r in m.supports.values() for p in r['points']], float).reshape(-1, 3) for m in modes]
        active = False; q = raw
        # At least two spatial modes/identities and three independently novel
        # views of every involved identity. No consecutive-frame shortcut.
        entity_views = {e: set() for e in entities}
        for m in modes:
            for e, views in m.committed_views.items():
                entity_views[e].update(views)
            for frame, r in m.supports.items():
                if frame >= 0:
                    for e in r['entities']:
                        entity_views[e].add(r['view'])
        if len(modes) > 1 and len(entities) > 1 and all(len(v) >= self.config.independent_views for v in entity_views.values()):
            points, targets, views, weights = [], [], [], []
            for m in modes:
                for frame, r in sorted(m.supports.items()):
                    points.extend(r['points']); targets.extend(r['entities']); views.extend(r.get('point_views',[r['view']] * len(r['points'])))
                    weights.extend(r.get('weights',[1.]*len(r['points'])))
            points = np.array(points); targets = np.array(targets); views = np.array(views)
            heldout = max(views)
            train, valid = views != heldout, views == heldout
            weights=np.asarray(weights,float)
            # Owned-area evidence balanced across observed entities, never
            # pixel count or a semantic target class. Keep holdout independent.
            for selected in (train,valid):
                for e in entities:
                    rows=selected&(targets==e);weights[rows]/=max(weights[rows].sum(),1e-12)
            # Build Q without held-out-view label evidence (geometry support
            # remains observed sensor geometry, not GT).
            q0 = np.full_like(raw, self.config.unary_floor)
            for i, m in enumerate(modes):
                for e, moment in m.committed.items():
                    q0[i, np.searchsorted(channels, e)] += max(0.,moment.weight-m.committed_views.get(e,{}).get(int(heldout),0.))
                for f, r in m.pending.items():
                    if m.supports[f]['view'] != heldout:
                        for e, moment in r.items():
                            q0[i, np.searchsorted(channels, e)] += moment.weight
            q0 /= q0.sum(1, keepdims=True)
            kernel, _ = local_kernel(points, means, cov, support_sigma=self.config.mode_sigma)
            a = kernel / (kernel.sum(1, keepdims=True) + self.config.unknown_support)
            y = np.eye(len(channels))[np.searchsorted(channels, targets)]
            candidate, hist = fit_local_logits(a[train], y[train], weights[train], np.log(q0),
                iterations=self.config.optimization_iterations, backtracks=self.config.backtracks,
                ridge=self.config.ridge, step=self.config.optimizer_step)
            pred = a[valid] @ candidate
            labels = np.searchsorted(channels, targets[valid])
            local_loss = np.average(-np.log(np.maximum(pred[np.arange(valid.sum()), labels], 1e-12)),weights=weights[valid])
            constant = q0.mean(0)
            constant_loss = np.average(-np.log(np.maximum(constant[labels], 1e-12)),weights=weights[valid])
            penalty = self.config.complexity_penalty * len(modes) * len(channels)
            active = bool(local_loss + penalty + self.config.activation_gain < constant_loss)
            self.optimization_history[parent] = dict(loss=hist, validation_loss=float(local_loss),
                constant_loss=float(constant_loss), heldout_view=int(heldout), activated=active)
            if active:
                # Validation admitted the model; refit using all retained raw
                # observations. No previous solved/diffused Q becomes evidence.
                q, _ = fit_local_logits(a, y, weights, np.log(raw),
                    iterations=self.config.optimization_iterations, backtracks=self.config.backtracks,
                    ridge=self.config.ridge, step=self.config.optimizer_step)
        for m in modes:
            if active and not m.active:
                self.ledger.counters['activated'] += 1
            m.active = active
        return dict(ids=channels, q=q, raw=raw, means=means, cov=cov, support=support,
                    modes=modes, masses=masses, colors=colors, active=active)

    def prepare(self, parents=None, *, free_veto=None, boundary=None, solve=False):
        parents = sorted(self.ledger.parents if parents is None else set(map(int, parents)))
        for parent in parents:
            if parent not in self.cache:
                row = self._parent(parent)
                if row is not None:
                    self.cache[parent] = row
        # Diffusion is local to requested/changed visible parents, never a
        # full-map write to evidence. Cache only query solutions.
        if solve and self.config.stage in ('D', 'O', 'S') and self.config.diffusion_lambda > 0:
            selected = [(p, self.cache[p]) for p in parents if p in self.cache and self.cache[p]['active']]
            if not selected:
                return
            nodes = [(p, r, i) for p, r in selected for i in range(len(r['modes']))]
            channels = np.array(sorted({int(e) for _, r, _ in nodes for e in r['ids']}))
            rr, cc, vv = [], [], []
            for n, (_, r, i) in enumerate(nodes):
                rr.extend([n] * len(r['ids'])); cc.extend(np.searchsorted(channels, r['ids'])); vv.extend(r['q'][i])
            unary = csr_matrix((vv, (rr, cc)), shape=(len(nodes), len(channels)))
            # All rows/slots refer to the same global ID dictionary above.
            adj = local_adjacency(np.array([r['means'][i] for _, r, i in nodes]),
                np.array([r['cov'][i] for _, r, i in nodes]), np.array([r['colors'][i] for _, r, i in nodes]),
                [r['support'][i] for _, r, i in nodes], self.config, free_veto=free_veto,
                barrier=None if boundary is None else lambda i,j: boundary(nodes[i], nodes[j]))
            solved = anchored_diffusion(unary, adj, [r['masses'][i] for _, r, i in nodes],
                strength=self.config.diffusion_lambda, iterations=self.config.diffusion_iterations,
                top_k=self.config.top_k, floor=self.config.unary_floor)
            for p, r in selected:
                indices = [j for j,(key,_,_) in enumerate(nodes) if key == p]
                local = solved[indices]
                keep = np.unique(np.r_[0, local.indices])
                r['diffused_ids'] = channels[keep]
                r['diffused_q'] = local[:, keep].toarray()

    def state(self):
        """Persist the sensor-conditioned solution; never re-solve at load/query."""
        result = {}
        for parent,r in sorted(self.cache.items()):
            result[str(parent)] = {key:([m.mode_id for m in value] if key=='modes' else
                [s.tolist() for s in value] if key=='support' else
                value.tolist() if isinstance(value,np.ndarray) else value) for key,value in r.items()}
        return result

    def restore(self, state):
        self.cache = {}
        for parent,row in state.items():
            r=dict(row)
            for key in ('ids','q','raw','means','cov','masses','colors','diffused_ids','diffused_q'):
                if key in r:r[key]=np.asarray(r[key],dtype=np.int64 if key.endswith('ids') else float)
            r['modes']=[self.ledger.modes[mid] for mid in r['modes']]
            r['support']=[np.asarray(s,float).reshape(-1,3) for s in r['support']]
            self.cache[int(parent)]=r

    def decode(self, points, parent_ids, base_ids=None, base_confidence=None):
        p = np.asarray(points, float); parents = np.asarray(parent_ids, np.uint64)
        ids = np.zeros(len(p), np.int64) if base_ids is None else np.array(base_ids, np.int64, copy=True)
        confidence = np.zeros(len(p)) if base_confidence is None else np.array(base_confidence, float, copy=True)
        order = np.argsort(parents, kind='stable'); values, starts = np.unique(parents[order], return_index=True)
        ends = np.r_[starts[1:], len(order)]
        overrides = 0
        for parent, start, end in zip(values, starts, ends):
            r = self.cache.get(int(parent))
            if r is None or not r['active']:
                continue
            sel = order[start:end]
            support_mask = np.column_stack([cKDTree(s).query(p[sel], k=1)[0] <= self.config.support_radius_m
                                           if len(s) else np.zeros(len(sel), bool) for s in r['support']])
            channels, q = r.get('diffused_ids', r['ids']), r.get('diffused_q', r['q'])
            prob, _ = local_decode(p[sel], r['means'], r['cov'], q,
                support_sigma=self.config.mode_sigma, support_mask=support_mask, unknown_support=self.config.unknown_support)
            winner = np.argmax(prob, axis=1); score = prob[np.arange(len(sel)), winner]
            # Compare to native confidence AND local runner-up; >0 is not enough.
            second = np.partition(prob, -2, axis=1)[:, -2] if len(channels)>1 else np.zeros(len(sel))
            accept = (channels[winner] > 0) & (score >= self.config.override_confidence)
            accept &= (score - second >= self.config.override_margin)
            different = channels[winner] != ids[sel]
            accept &= ~different | (score >= confidence[sel] + self.config.override_margin)
            target = sel[accept]
            overrides += int(np.count_nonzero(ids[target] != channels[winner[accept]]))
            ids[target] = channels[winner[accept]]; confidence[target] = score[accept]
        return ids, confidence, overrides
