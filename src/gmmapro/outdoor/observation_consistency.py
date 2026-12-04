"""Bounded, causal Gaussian patch disagreement; no semantic or track creation.

M2-style observed mask support; analytic projection/BC matching inspired by
G2SR and UfM*. W2 is a disagreement heuristic, NOT calibrated sensor variance.
Unobserved, occluded, weak, or budget-skipped patches retain unit trust.
"""
import copy
import numpy as np
from gmmapro.core.gaussian_projection import project_gaussians
from gmmapro.core.gaussian_shape import bures_squared, psd_root
from gmmapro.core.gaussian_image_matching import image_gaussian_matches
from .observation_history import migrate_observed_patches


class ObservationConsistency:
    def __init__(self, config):
        self.config = config
        self.history = []
        self.journal = []
        self.latest = -1

    def _patches(self, obs, parents, entities):
        eligible = (parents > 0) & (entities > 0) & ~obs.boundary
        indices = np.flatnonzero(eligible)
        if not len(indices):
            return []
        order = np.lexsort((entities[indices], parents[indices])); indices = indices[order]
        p, e = parents[indices], entities[indices]
        cuts = np.r_[0, np.flatnonzero((p[1:] != p[:-1]) | (e[1:] != e[:-1]))+1, len(indices)]
        groups = [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b-a >= self.config.consistency_min_points]
        if len(groups) > self.config.consistency_max_patches:
            groups = [groups[i] for i in np.linspace(0, len(groups)-1, self.config.consistency_max_patches, dtype=int)]
        patches = []
        for a, b in groups:
            rows = indices[a:b]; points = obs.points[rows]
            mean = points.mean(0); centered = points-mean
            uv = obs.pixel_rc[rows, ::-1].astype(float); center_uv = uv.mean(0)
            cov = centered.T @ centered / len(points)
            dc = uv-center_uv; image_cov = dc.T @ dc / len(points) + np.eye(2)
            patches.append(dict(parent=int(parents[rows[0]]), entity=int(entities[rows[0]]),
                mean=mean, covariance=cov, uv=center_uv, image_covariance=image_cov))
        return patches

    def _migrate(self, lineage, snapshot):
        self.history = migrate_observed_patches(self.history, lineage, snapshot,
            self.config.covariance_regularizer, self.config.support_sigma)

    def observe(self, obs, snapshot, lineage, parents, entities):
        if obs.index != self.latest + 1:
            raise ValueError('consistency observations must be causal')
        parents, entities = np.asarray(parents, np.uint64), np.asarray(entities, np.int64)
        if parents.shape != (len(obs.points),) or entities.shape != parents.shape:
            raise ValueError('aligned observed parent/entity arrays required')
        present = np.unique(parents[parents > 0])
        cols = np.searchsorted(snapshot.ids, present)
        if np.any(cols >= len(snapshot.ids)) or not np.array_equal(snapshot.ids[cols], present):
            raise ValueError('free or absent parent in observed support')
        self.journal.append((self.latest, self.history))
        self.journal = self.journal[-self.config.consistency_history_frames:]
        self._migrate(lineage, snapshot)
        current = self._patches(obs, parents, entities)
        factors = np.ones(len(parents)); trusted = {}
        stats = dict(consistency_patches=len(current), consistency_matched=0, consistency_weighted=0,
                     consistency_w2_sum=0., consistency_comparisons=0)
        current_uv = np.array([p['uv'] for p in current]).reshape(-1,2)
        current_cov = np.array([p['image_covariance'] for p in current]).reshape(-1,2,2)
        current_entities = np.array([p['entity'] for p in current], np.int64)
        prepared = []
        for frame in self.history:
            past = frame['pose']
            angle = np.degrees(np.arccos(np.clip((np.trace(past[:3,:3].T @ obs.pose[:3,:3])-1)*.5, -1, 1)))
            if np.linalg.norm(past[:3,3]-obs.pose[:3,3]) < self.config.consistency_translation_m and angle < self.config.consistency_rotation_degrees:
                continue
            patches = frame['patches']
            if not patches: continue
            uv, cov, valid = project_gaussians([p['mean'] for p in patches], [p['covariance'] for p in patches], obs.pose, obs.intrinsics)
            h, w = obs.depth.shape
            valid &= (uv[:,0] >= 0)&(uv[:,0] < w)&(uv[:,1] >= 0)&(uv[:,1] < h)
            selected = np.flatnonzero(valid)
            if not len(selected): continue
            # Only an independently identified foreground entity certifies
            # occlusion. Do not reject same-entity depth disagreement here.
            pixels = np.rint(uv[selected]).astype(int)
            pixels[:,0] = np.clip(pixels[:,0], 0, w-1); pixels[:,1] = np.clip(pixels[:,1], 0, h-1)
            depths = obs.depth[pixels[:,1], pixels[:,0]]
            visible_entities = obs.entity_mask[pixels[:,1], pixels[:,0]]
            z = np.array([((patches[i]['mean']-obs.pose[:3,3]) @ obs.pose[:3,:3])[2] for i in selected])
            old_entities = np.array([patches[i]['entity'] for i in selected])
            occluded = ((visible_entities > 0) & (visible_entities != old_entities) & np.isfinite(depths)
                        & (depths > 0) & (depths < z-self.config.depth_noise_m-self.config.depth_noise_relative*z))
            selected = selected[~occluded]
            if not len(selected): continue
            uv, cov = uv[selected], cov[selected]
            history = [patches[i] for i in selected]
            matches, coefficients, counts = image_gaussian_matches(current_uv, current_cov, current_entities,
                uv, cov, [p['entity'] for p in history], [p['parent'] for p in history])
            prepared.append((frame['pose'], history, matches, coefficients, counts))
        independent_matrix = np.ones((len(prepared),len(prepared)),bool)
        for i, (pose, *_rest) in enumerate(prepared):
            for j in range(i):
                past = prepared[j][0]
                independent_matrix[i,j] = not (np.linalg.norm(pose[:3,3]-past[:3,3]) < self.config.consistency_translation_m and
                    np.degrees(np.arccos(np.clip((np.trace(pose[:3,:3].T@past[:3,:3])-1)*.5,-1,1))) < self.config.consistency_rotation_degrees)
        for patch_index, patch in enumerate(current):
            residuals, independent = [], []
            root = None
            for view_index, (pose, history, matches, coefficients, counts) in enumerate(prepared):
                # Repeated near-identical historical cameras are not new views.
                if any(not independent_matrix[view_index,j] for j in independent):
                    continue
                stats['consistency_comparisons'] += int(counts[patch_index])
                best = int(matches[patch_index])
                if best < 0 or coefficients[patch_index] < self.config.consistency_overlap_min: continue
                reference = history[best]
                # No 3-D distance rejection or choosing the smallest W2: both
                # would hide the very depth disagreement being measured.
                if self.config.consistency_metric == 'common_depth':
                    from gmmapro.core.conditional_depth import common_depth_disagreement
                    distance = common_depth_disagreement(patch['mean'],patch['covariance'],
                        reference['mean'],reference['covariance'],obs.pose,obs.intrinsics)
                    if distance is None:continue
                else:
                    distance = float(np.sum((patch['mean']-reference['mean'])**2))
                    if root is None: root = psd_root(patch['covariance'])
                    distance += bures_squared(patch['covariance'], reference['covariance'], first_root=root)
                residuals.append(distance); independent.append(view_index)
            if len(residuals) < self.config.consistency_min_views: continue
            disagreement = float(np.median(residuals))
            camera = (patch['mean']-obs.pose[:3,3]) @ obs.pose[:3,:3]
            noise = self.config.depth_noise_m + self.config.depth_noise_relative*max(0., camera[2])
            factor = max(self.config.consistency_weight_floor, noise**2/(noise**2+disagreement))
            trusted[(patch['parent'], patch['entity'])] = factor
            stats['consistency_matched'] += 1; stats['consistency_w2_sum'] += disagreement
        if trusted:
            # Compact integer group IDs; never multiply large persistent IDs.
            keys = np.empty(len(parents), dtype=[('parent', 'u8'), ('entity', 'i8')])
            keys['parent'], keys['entity'] = parents, entities
            unique, inverse = np.unique(keys, return_inverse=True)
            factors = np.array([trusted.get((int(p), int(e)), 1.) for p, e in unique])[inverse]
        stats['consistency_weighted'] = int(np.count_nonzero(factors < 1.-1e-12))
        stats['consistency_trust_mean'] = float(factors.mean()) if len(factors) else 1.
        stats['consistency_trust_min'] = float(factors.min()) if len(factors) else 1.
        stored = [dict(parent=p['parent'], entity=p['entity'], mean=p['mean'], covariance=p['covariance']) for p in current]
        self.history = (self.history + [dict(index=obs.index, pose=obs.pose.copy(), patches=stored)])[-self.config.consistency_history_frames:]
        self.latest = obs.index
        stats['consistency_history_patches'] = sum(len(f['patches']) for f in self.history)
        stats['consistency_metric'] = self.config.consistency_metric
        stats['consistency_disagreement_sum'] = stats['consistency_w2_sum']
        if self.config.consistency_metric != 'wasserstein':
            # Do not report conditional depth as a Wasserstein measurement.
            stats['consistency_w2_sum'] = 0.
        return factors, stats

    def rollback(self):
        if not self.journal: raise ValueError('consistency rollback outside bounded window')
        self.latest, self.history = self.journal.pop()

    def state(self):
        # History only. Resume forms a rollback barrier; never imply restoration
        # of the already-committed FieldBackend graph journal.
        return dict(latest=self.latest, history=[dict(index=f['index'], pose=f['pose'].tolist(), patches=[
            dict(parent=p['parent'], entity=p['entity'], mean=p['mean'].tolist(), covariance=p['covariance'].tolist())
            for p in f['patches']]) for f in self.history])

    def restore(self, state):
        self.latest = int(state['latest']); self.history = copy.deepcopy(state['history']); self.journal = []
        if len(self.history) > self.config.consistency_history_frames: raise ValueError('history frame budget exceeded')
        for frame in self.history:
            frame['pose'] = np.asarray(frame['pose'], float)
            if frame['pose'].shape != (4,4) or not np.isfinite(frame['pose']).all() or not 0 <= frame['index'] <= self.latest:
                raise ValueError('invalid historical camera/frame')
            if len(frame['patches']) > self.config.consistency_max_patches: raise ValueError('history patch budget exceeded')
            for p in frame['patches']:
                p['mean'] = np.asarray(p['mean'], float); p['covariance'] = np.asarray(p['covariance'], float)
                if p['mean'].shape != (3,) or p['covariance'].shape != (3,3) or p['parent'] <= 0 or p['entity'] <= 0:
                    raise ValueError('invalid historical occupied patch')
                if not np.isfinite(p['mean']).all() or not np.isfinite(p['covariance']).all():
                    raise ValueError('nonfinite historical patch')
