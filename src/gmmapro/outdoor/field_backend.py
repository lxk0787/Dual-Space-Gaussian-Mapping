"""Representation-only outdoor field backend, behind one observer interface."""
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse import csr_matrix

from .field_support import EllipsoidSupportIndex, owned_cell_weights
from .field_evidence import FieldConfig, EvidenceLedger
from .field_decoder import FieldDecoder
from .field_diffusion import prune_distributions
from .ellipsoid_instances import ComponentEntityEvidence, OnlineEllipsoidInstanceGraph, OnlineEllipsoidInstanceGraphConfig
from .entity_reduction import entity_component_sums
from .object_language_bank import TrackLanguageBank, TrackLanguageObservation
from .field_replay import atomic_json


def component_observations(entities, parents, weights):
    result = []
    for entity, ids, sums in entity_component_sums(entities, parents, weights):
        if entity <= 0:
            continue
        order = np.lexsort((ids, -sums))[:512]
        values = tuple((int(ids[j]), float(sums[j])) for j in order if ids[j] > 0 and sums[j] > 0)
        if values:
            result.append(ComponentEntityEvidence(int(entity), values))
    return tuple(result)


def graph_state(graph):
    return dict(config=asdict(graph.config), positive=graph._positive, negative=graph._negative,
                views=[[p,e,sorted(v)] for (p,e),v in sorted(graph._views.items())],
                counters={k:getattr(graph,k) for k in ('updates','rollbacks','lineage_migrations','lineage_removals','lineage_commit_barriers')})


def restore_graph(state):
    graph = OnlineEllipsoidInstanceGraph(OnlineEllipsoidInstanceGraphConfig(**state['config']))
    graph._positive = {int(p):{int(e):float(v) for e,v in r.items()} for p,r in state['positive'].items()}
    graph._negative = {int(p):{int(e):float(v) for e,v in r.items()} for p,r in state['negative'].items()}
    graph._views = {(int(p),int(e)):set(v) for p,e,v in state['views']}
    for k,v in state['counters'].items():
        setattr(graph,k,v)
    return graph


class FieldBackend:
    def __init__(self, config=FieldConfig(), graph_config=None, feature_provenance=None):
        self.config = config
        from gmmapro.core.readout_cache import RevisionedReadout
        self._shared_readout = RevisionedReadout()
        self.ledger = EvidenceLedger(config)
        self.decoder = FieldDecoder(self.ledger)
        graph_config = graph_config or OnlineEllipsoidInstanceGraphConfig()
        self.graph = OnlineEllipsoidInstanceGraph(graph_config)
        self.legacy = OnlineEllipsoidInstanceGraph(graph_config)
        self.bank = TrackLanguageBank(minimum_observations=2, retraction_window_frames=config.journal_frames,
                                      feature_provenance=feature_provenance)
        self.snapshot = None; self.index = None; self.latest = -1
        self.timings = []; self.boundaries = {}; self.overrides = 0
        from .observation_consistency import ObservationConsistency
        self.consistency = ObservationConsistency(config) if config.observation_consistency else None

    def _boundary_factor(self, left, right):
        _, a, i = left; _, b, j = right
        e = int(a['ids'][np.argmax(a['raw'][i])]); f = int(b['ids'][np.argmax(b['raw'][j])])
        if not e or not f or e == f:
            return 1.
        views = self.boundaries.get(tuple(sorted((e, f))), ())
        return 0. if len(views) >= self.config.independent_views else (.5 if views else 1.)

    def update(self, observation, snapshot, lineage):
        started = time.perf_counter(); obs = observation
        if obs.index != self.latest + 1 or snapshot.revision != obs.index:
            raise ValueError('noncausal observation/geometry revision')
        self._shared_readout.invalidate()
        from .field_regions import REGION_BASE
        legacy_entities=np.where(obs.entities<REGION_BASE,obs.entities,0)
        field_entities=obs.entities if self.config.stage in ('O','S') else legacy_entities
        self.legacy.migrate_lineage_events(lineage)
        old = component_observations(legacy_entities, obs.native_components, obs.native_likelihood)
        occupied_old = np.unique(obs.native_components[obs.native_components > 0])
        self.legacy.update(obs.index, old, occupied_component_ids=occupied_old)
        replay_labels = self.legacy.decode(obs.native_components)
        if not np.array_equal(replay_labels, obs.native_labels):
            raise ValueError('causal legacy online/replay native label mismatch')
        # Legacy graph journaling is not the new rollback mechanism; cap this
        # audit-only reference to avoid historical O(frames*map) snapshots.
        self.legacy._journal.clear()
        self.snapshot = snapshot
        self.index = EllipsoidSupportIndex(snapshot, self.config.support_sigma,
            self.config.covariance_regularizer, self.config.minimum_likelihood,
            engine=self.config.support_engine,threads=self.config.support_threads,maximum_pairs=self.config.maximum_support_pairs)
        self.graph.migrate_lineage_events(lineage)
        self.ledger.migrate(lineage, snapshot)
        changed = {int(cid) for op,target,sources in lineage for cid in [target]+list(sources)}
        changed.update(set(self.decoder.cache)-set(self.ledger.parents))
        self.decoder.invalidate(changed)
        query_started = time.perf_counter()
        support = self.index.query(obs.points, device=self.config.device, gradients=False)
        parent_ids, likelihood = support.hard(snapshot)
        query_seconds = time.perf_counter() - query_started
        consistency_stats = {}
        observation_trust = None
        if self.consistency is not None:
            consistency_started = time.perf_counter()
            observation_trust, consistency_stats = self.consistency.observe(obs, snapshot, lineage, parent_ids, field_entities)
            consistency_stats['consistency_s'] = time.perf_counter()-consistency_started
        if self.config.stage == 'Q':
            evidence = component_observations(field_entities, parent_ids, likelihood)
            rows = np.arange(len(obs.points)); columns = np.searchsorted(snapshot.ids, parent_ids)
            keep = parent_ids > 0; rows, columns, weights = rows[keep], columns[keep], likelihood[keep]
        else:
            weights, unknown = support.normalized()
            rows, columns = support.rows, support.columns
            area = owned_cell_weights(obs.points, field_entities, self.config.cell_m)
            weights *= area[rows]
            # Boundary pixels retain support but contribute less than interior
            # seeds. This cannot change native geometry or original tracker.
            weights *= np.where(obs.boundary[rows], .5, 1.)
            if observation_trust is not None:
                # Retain rejected mass as absent evidence. No renormalization
                # that would make an unreliable observation certain again.
                weights *= observation_trust[rows]
            evidence = component_observations(field_entities[rows], snapshot.ids[columns], weights)
        self.graph.update(obs.index, evidence, occupied_component_ids=snapshot.ids)
        self.graph._journal.clear()
        if self.config.stage in ('F', 'D', 'O', 'S'):
            keep = (field_entities[rows] > 0) & (weights > 0)
            touched=self.ledger.observe(obs.index, obs.pose, snapshot.ids[columns[keep]], obs.points[rows[keep]],
                field_entities[rows[keep]], weights[keep], obs.colors[rows[keep]], occupied_ids=snapshot.ids)
            self.decoder.invalidate({self.ledger.modes[mid].parent for mid in touched if mid in self.ledger.modes})
            view = self.ledger.view_key(obs.pose)
            mask = obs.entity_mask if self.config.stage in ('O','S') else np.where(obs.entity_mask<REGION_BASE,obs.entity_mask,0)
            rgb=np.zeros((*mask.shape,3));rgb[obs.pixel_rc[:,0],obs.pixel_rc[:,1]]=obs.colors
            for first,second in ((np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1,:],np.s_[1:,:])):
                a,b=mask[first],mask[second];da,db=obs.depth[first],obs.depth[second]
                physical=np.isfinite(da)&np.isfinite(db)&(da>0)&(db>0)
                physical &= ((np.abs(da-db)>self.config.depth_noise_m+self.config.depth_noise_relative*np.minimum(da,db))
                             |(np.linalg.norm(rgb[first]-rgb[second],axis=2)>self.config.rgb_sigma))
                # Two IDs alone may be fragmented parts. Require a measured
                # local visual/depth discontinuity in independent views.
                where = (a > 0) & (b > 0) & (a != b) & physical
                pairs = np.sort(np.column_stack((a[where], b[where])), axis=1)
                for pair in np.unique(pairs, axis=0):
                    key = tuple(map(int, pair))
                    if len(self.boundaries.get(key, ())) < self.config.independent_views:
                        self.boundaries.setdefault(key, set()).add(view)
            self.decoder.prepare(np.unique(parent_ids[parent_ids > 0]), boundary=self._boundary_factor,
                                 free_veto=lambda x: sensor_free_veto(x, obs, self.config),solve=True)
        self.bank.update_frame(obs.index, [TrackLanguageObservation(int(e), vector, float(w))
            for e, vector, w in zip(obs.feature_ids, obs.features, obs.feature_weights)
            if e<REGION_BASE or self.config.stage in ('O','S')])
        self.latest = obs.index
        native = self.graph.decode(parent_ids)
        decoded, _, changes = self.decode(obs.points, parent_ids=parent_ids, support=support)
        self.overrides += changes
        row = dict(frame_id=obs.frame_id, index=obs.index, support_query_s=query_seconds,
                   update_s=time.perf_counter()-started, support_pairs=len(support.columns),
                   native_replay_labels_equal=True, overrides=changes, **self.ledger.statistics())
        self.timings.append(row)
        row.update(consistency_stats)
        return decoded, row

    def base_confidence(self, parents, ids):
        result = np.zeros(len(parents))
        unique, inverse = np.unique(parents, return_inverse=True)
        values = np.zeros(len(unique))
        for i, p in enumerate(unique):
            scores = {e:max(0.,self.graph.score(int(p),e)) for e in self.graph._positive.get(int(p),{})}
            total = sum(scores.values()); winner = self.graph.component_entity(int(p))
            if total > 0 and winner:
                values[i] = scores[winner]/total
        result = values[inverse]
        result[np.asarray(ids) == 0] = 0
        return result

    def object_field_query(self):
        """Derived occupied-only query; geometry/identity mutations invalidate it."""
        from gmmapro.core.gaussian_object_query import from_occupied_graph
        revision=(self.snapshot.revision,self.graph.updates,self.graph.rollbacks,
                  self.graph.lineage_migrations,self.graph.lineage_removals)
        return self._shared_readout.get(revision,lambda:from_occupied_graph(
            self.snapshot,self.graph,self.config,causal_exclusion=True,support_index=self.index))

    def decode(self, points, parent_ids=None, *, support=None):
        if self.index is None:
            return np.zeros(len(points), np.int64), np.zeros(len(points)), 0
        if self.config.object_query_policy=='unified_causal':
            query = self.object_field_query()
            if support is not None:
                if len(support.indptr) != len(points)+1:
                    raise ValueError('support/point count mismatch')
                result = query.query_from_support(support)
                labels = result.labels()
                confidence = (result.probabilities.max(axis=1).toarray().ravel()
                              if result.probabilities.shape[1] else np.zeros(len(points)))
                parents = support.hard(self.snapshot)[0]
            else:
                labels,confidence,_,parents = query.decode(points, return_parents=True)
            # A supplied parent is a caller's explicit legacy audit reference.
            native = self.graph.decode(parents if parent_ids is None else np.asarray(parent_ids))
            return labels,confidence,int(np.count_nonzero(labels!=native))
        parents = self.index.query(points, device=self.config.device, gradients=False).hard(self.snapshot)[0] if parent_ids is None else np.asarray(parent_ids)
        native = self.graph.decode(parents)
        confidence = self.base_confidence(parents, native)
        if self.config.stage in ('Q', 'R'):
            return native, confidence, 0
        # prepare() only fits currently queried parents not already cached.
        missing = set(map(int, np.unique(parents))) - set(self.decoder.cache) - {0}
        if missing:
            self.decoder.prepare(missing, boundary=self._boundary_factor)
        return self.decoder.decode(points, parents, native, confidence)

    def probabilities(self, points, *, return_gradient=False):
        """Sparse cross-parent spatial responsibilities; unknown remains explicit."""
        if self.config.object_query_policy=='unified_causal':
            if return_gradient:
                raise NotImplementedError('causal hard exclusion has no globally smooth gradient')
            from scipy.sparse import hstack
            query=self.object_field_query().query(points)
            return hstack((csr_matrix(query.unknown[:,None]),query.probabilities),format='csr'),np.r_[0,query.object_ids]
        from .responsibility_field import local_decode
        from scipy.spatial import cKDTree
        support = self.index.query(points, device=self.config.device)
        weight, unknown = support.normalized()
        rows, parents = support.rows, self.snapshot.ids[support.columns]
        totals = np.bincount(rows, weights=support.likelihood, minlength=len(points))
        total_grad = np.column_stack([np.bincount(rows, weights=support.gradient[:,d], minlength=len(points)) for d in range(3)])
        weight_grad = (support.gradient-weight[:,None]*total_grad[rows])/np.maximum(totals[rows,None],1e-300)
        # Materialize only missing local solutions, without re-solving diffusion.
        self.decoder.prepare(set(map(int,np.unique(parents))))
        entities = sorted({0} | {int(e) for r in self.decoder.cache.values() for e in r.get('diffused_ids',r['ids'])})
        positions = {e:i for i,e in enumerate(entities)}
        rr, cc, vv = [np.arange(len(points))], [np.zeros(len(points),int)], [unknown]
        gradients = [[np.zeros(len(points))] for _ in range(3)]
        order = np.argsort(parents, kind='stable'); unique, starts = np.unique(parents[order], return_index=True)
        for parent, start, end in zip(unique, starts, np.r_[starts[1:], len(order)]):
            sel = order[start:end]; point_rows = rows[sel]
            r = self.decoder.cache.get(int(parent))
            if r is None:
                self.decoder.prepare([int(parent)]); r = self.decoder.cache.get(int(parent))
            if r is None:
                rr.append(point_rows); cc.append(np.zeros(len(sel),int)); vv.append(weight[sel])
                for d in range(3):gradients[d].append(weight_grad[sel,d])
                continue
            mask = np.column_stack([cKDTree(s).query(np.asarray(points)[point_rows])[0] <= self.config.support_radius_m
                                    if len(s) else np.zeros(len(sel),bool) for s in r['support']])
            channels, q = r.get('diffused_ids', r['ids']), r.get('diffused_q', r['q'])
            if not r['active']:
                q = np.tile(r['raw'].mean(0), (len(r['raw']), 1)); channels = r['ids']
            prob, derivative = local_decode(np.asarray(points)[point_rows], r['means'], r['cov'], q,
                support_sigma=self.config.mode_sigma, support_mask=mask, unknown_support=self.config.unknown_support)
            rr.append(np.repeat(point_rows,len(channels)))
            cc.append(np.tile([positions[int(e)] for e in channels],len(point_rows)))
            vv.append((prob*weight[sel,None]).ravel())
            for d in range(3):
                gradients[d].append((derivative[:,:,d]*weight[sel,None]+prob*weight_grad[sel,d,None]).ravel())
        row_indices, column_indices = np.concatenate(rr), np.concatenate(cc)
        out = csr_matrix((np.concatenate(vv), (row_indices, column_indices)), shape=(len(points),len(entities)))
        pruned = prune_distributions(out, self.config.top_k)
        if not return_gradient:
            return pruned, np.array(entities,np.int64)
        keep = pruned.copy();keep.data=np.ones_like(keep.data)
        # Derivative of all removed channels transfers to unknown, exactly as
        # their probability mass does. Top-K membership is piecewise constant.
        keep.data[keep.indices==0]=0;keep.eliminate_zeros()
        result=[]
        for d in range(3):
            full=csr_matrix((np.concatenate(gradients[d]),(row_indices,column_indices)),shape=out.shape)
            retained=full.multiply(keep).tocsr()
            unknown_grad=-np.asarray(retained.sum(1)).ravel()
            result.append(retained+csr_matrix((unknown_grad,(np.arange(len(points)),np.zeros(len(points),int))),shape=out.shape))
        return pruned,np.array(entities,np.int64),result

    def query_text(self, points, text_features, label_ids, *, gradient=False):
        from .field_readout import query_language
        value=self.probabilities(points,return_gradient=gradient)
        return query_language(value[0],value[1],self.bank,text_features,label_ids,
                              gradients=value[2] if gradient else None)

    def save(self, directory):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        self.decoder.prepare()
        state=dict(schema='outdoor_field_backend_v1',config=asdict(self.config),latest=self.latest,
                   ledger=self.ledger.state(),graph=graph_state(self.graph),legacy=graph_state(self.legacy),
                   boundaries=[[list(k),sorted(v)] for k,v in sorted(self.boundaries.items())],timings=self.timings,overrides=self.overrides,
                   decoder=self.decoder.state())
        if self.consistency is not None:
            state['observation_consistency'] = self.consistency.state()
        atomic_json(directory/'field_resume.json',state)
        self.bank.save(directory/'field_language_bank.npz')
        np.savez_compressed(directory/'field_geometry.npz',ids=self.snapshot.ids,means=self.snapshot.means,
                            covariance=self.snapshot.covariances,revision=self.snapshot.revision)
        modes=list(self.ledger.modes.values())
        np.savez_compressed(directory/'field_modes.npz',ids=np.array([m.mode_id for m in modes]),
            parent_ids=np.array([m.parent for m in modes],np.uint64),active=np.array([m.active for m in modes],bool),
            means=np.array([m.geometry(self.config.mode_floor_m)[0] for m in modes]).reshape(-1,3),
            covariance=np.array([m.geometry(self.config.mode_floor_m)[1] for m in modes]).reshape(-1,3,3))
        atomic_json(directory/'field_statistics.json',dict(self.ledger.statistics(),overrides=self.overrides))
        from .field_snapshot import save_query_snapshot
        save_query_snapshot(self,directory/'field_query.npz')

    @classmethod
    def load(cls,directory):
        from .field_support import GeometrySnapshot
        directory=Path(directory);state=json.loads((directory/'field_resume.json').read_text())
        if state['schema']!='outdoor_field_backend_v1':raise ValueError('field checkpoint schema')
        obj=cls(FieldConfig.from_mapping(state['config']))
        if obj.consistency is not None:
            if 'observation_consistency' not in state:
                raise ValueError('missing causal consistency history in checkpoint')
            obj.consistency.restore(state['observation_consistency'])
        obj.ledger=EvidenceLedger.restore(state['ledger']);obj.decoder=FieldDecoder(obj.ledger)
        obj.graph=restore_graph(state['graph']);obj.legacy=restore_graph(state['legacy'])
        obj.boundaries={tuple(k):set(v) for k,v in state['boundaries']}
        obj.latest=state['latest'];obj.timings=state['timings'];obj.overrides=state['overrides']
        obj.bank=TrackLanguageBank.load(directory/'field_language_bank.npz')
        with np.load(directory/'field_geometry.npz',allow_pickle=False) as z:
            obj.snapshot=GeometrySnapshot(int(z['revision']),z['ids'],z['means'],z['covariance'])
        obj.index=EllipsoidSupportIndex(obj.snapshot,obj.config.support_sigma,obj.config.covariance_regularizer,obj.config.minimum_likelihood,
            engine=obj.config.support_engine,threads=obj.config.support_threads,maximum_pairs=obj.config.maximum_support_pairs)
        obj.decoder.restore(state['decoder'])
        return obj


def sensor_free_veto(point, observation, config):
    """A current observed ray in front of its first return is known free.

    Outside camera/behind a return is unknown, not proof of a free gap.
    """
    camera = observation.pose[:3,:3].T @ (point-observation.pose[:3,3])
    if camera[2]<=0:return False
    pixel=observation.intrinsics @ camera; x,y=np.rint(pixel[:2]/pixel[2]).astype(int)
    h,w=observation.depth.shape
    if not (0<=x<w and 0<=y<h):return False
    depth=float(observation.depth[y,x]); tolerance=config.depth_noise_m+config.depth_noise_relative*depth
    return bool(np.isfinite(depth) and depth>0 and camera[2]<depth-tolerance)
