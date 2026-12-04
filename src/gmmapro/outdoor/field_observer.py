"""Single integration boundary for capture/online field experiments."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import binary_erosion

from .field_backend import FieldBackend
from .field_evidence import FieldConfig
from .field_support import NativeSnapshotCache
from .field_replay import FieldObservation, ReplayWriter, atomic_json
from .field_regions import REGION_BASE, SharedRegionTap


class NullFieldObserver:
    def wrap_provider(self,provider):return provider
    def observe(self,**kwargs):return {}
    def close(self):pass
    def export(self,mapper,xyz,labels,confidence,instance_ids,**kwargs):
        return xyz,labels,confidence,instance_ids,{}


class OutdoorFieldObserver(NullFieldObserver):
    def __init__(self, config, output, proposal_dir, graph_config, *, replay_dir=None,
                 capture_only=False, capture_regions=False, disk_budget_bytes=512<<30):
        self.config=FieldConfig.from_mapping(config);self.output=Path(output);self.proposals=Path(proposal_dir)
        self.graph_config=graph_config;self.capture_only=capture_only;self.capture_regions=capture_regions
        self.replay_dir=replay_dir;self.disk_budget_bytes=disk_budget_bytes
        self.snapshot_cache=NativeSnapshotCache();self.writer=None;self.backend=None;self.provider=None
        self.frames=[];self.region_tracker=None

    def wrap_provider(self,provider):
        from .instance_tracks import CausalOutdoorInstanceTracker, OutdoorTrackConfig
        if self.capture_regions or self.config.stage in ('O','S'):
            self.provider=SharedRegionTap(provider,self.config,self.proposals)
            self.region_tracker=CausalOutdoorInstanceTracker(OutdoorTrackConfig())
        else:self.provider=provider
        provenance=getattr(provider,'feature_provenance',{})
        if not self.capture_only:
            self.backend=FieldBackend(self.config,self.graph_config,provenance)
        if self.replay_dir is not None:
            self.writer=ReplayWriter(self.replay_dir,dict(graph_config=asdict(self.graph_config),
                feature_provenance=provenance,capture_regions=bool(self.region_tracker),
                field_config=asdict(self.config),reference='unmodified U18 causal identity and hybrid readout'),
                disk_budget_bytes=self.disk_budget_bytes)
        return self.provider

    def observe(self, *, frame, index, mapper, stable_entities, assignments, provider, graph):
        from .semantic_map import depth_to_world
        from .instance_tracks import OutdoorTrackObservation, OutdoorProjectionContext
        from .proposals import lift_proposal_masks_to_world, rasterize_stable_proposal_entities
        start=time.perf_counter()
        if frame.ground_truth_labels is not None:raise ValueError('GT in field observer')
        lineage=mapper.last_occupied_lineage_events()
        snapshot=self.snapshot_cache.update(mapper.native_map,lineage)
        valid=np.isfinite(frame.depth_m)&(frame.depth_m>0)
        world=depth_to_world(frame)
        rc=np.argwhere(valid);entities=np.array(stable_entities,copy=True)
        original=stable_entities[valid]
        # Reuse exactly the old complete-geometry association cache; never derive
        # the causal reference labels from this field's changed support query.
        old_points, old_entities, old_parents, old_likelihood=mapper._complete_entity_geometry_assignment(frame,stable_entities)
        parents=np.zeros(len(rc),np.uint64);likelihood=np.zeros(len(rc))
        selected=original>0
        if not np.array_equal(world[valid][selected].astype(float),old_points) or not np.array_equal(original[selected],old_entities):
            raise ValueError('legacy cached observation ordering mismatch')
        parents[selected]=old_parents;likelihood[selected]=old_likelihood
        native_labels=graph.decode(parents)
        local_to_track={a.entity_id:a.track_id for a in assignments}
        feature_ids=[];features=[];feature_weights=[]
        for r in provider.last_region_features:
            if r.entity_id in local_to_track:
                feature_ids.append(local_to_track[r.entity_id]);features.append(r.feature);feature_weights.append(r.weight)
        if self.region_tracker is not None:
            # Auxiliary residual IDs never enter the original tracker or graph.
            masks=provider.regions[provider.retained] if len(provider.retained) else np.empty((0,*valid.shape),bool)
            lifted=lift_proposal_masks_to_world(masks,valid,world,maximum_mask_pixels=4096,include_mask_pixels=False)
            result=self.region_tracker.update(index,[OutdoorTrackObservation(r.entity_id,r.points_world,r.mask_pixels_rc) for r in lifted],
                OutdoorProjectionContext(frame.intrinsics,frame.world_from_camera,frame.depth_m))
            lookup={a.entity_id:REGION_BASE+a.track_id for a in result}
            residual=rasterize_stable_proposal_entities(lifted,lookup,valid.shape)
            entities=np.where(entities>0,entities,residual)
            for local,feature in enumerate(provider.features):
                entity=local+1
                if entity in lookup:
                    feature_ids.append(lookup[entity]);features.append(feature);feature_weights.append(float(masks[local].sum()))
        # Label erosion in O(pixels), not one full-image pass per entity.
        from scipy.ndimage import minimum_filter, maximum_filter
        width=2*self.config.erosion_pixels+1
        boundary=(entities>0)&((minimum_filter(entities,size=width,mode='constant',cval=0)!=entities)
                              |(maximum_filter(entities,size=width,mode='constant',cval=0)!=entities))
        dimension=int(getattr(provider,'feature_provenance',{}).get('feature_dimension',512))
        feature_array=np.asarray(features,np.float32).reshape(-1,dimension)
        obs=FieldObservation(index,int(frame.frame_id),world[valid].astype(float),entities[valid].astype(np.int64),
            frame.rgb[valid].astype(float)/255.,rc,boundary[valid],frame.depth_m,frame.world_from_camera,frame.intrinsics,
            entities,parents,likelihood,native_labels,np.array(feature_ids,np.int64),feature_array,
            np.array(feature_weights,float),bool(len(features)),json.dumps([a.__dict__ for a in assignments],sort_keys=True))
        if self.writer:self.writer.append(obs,snapshot,lineage)
        details={}
        if self.backend is not None:
            decoded,details=self.backend.update(obs,snapshot,lineage)
            details['decoded_label_sha256']=hashlib.sha256(decoded.tobytes()).hexdigest()
            if (index+1)%self.config.publication_stride==0:
                from .field_snapshot import save_query_snapshot
                tick=time.perf_counter()
                size=save_query_snapshot(self.backend,self.output/'publications'/f'{index:06d}.npz')
                details.update(publication_s=time.perf_counter()-tick,publication_bytes=size)
        record=dict(index=index,frame_id=int(frame.frame_id),geometry_sha256=snapshot.digest(),
            identity_sha256=hashlib.sha256(obs.assignments_json.encode()).hexdigest(),
            native_label_sha256=hashlib.sha256(native_labels.tobytes()).hexdigest())
        record.update(details);self.frames.append(record)
        return dict(field_observer_s=time.perf_counter()-start,field_modes=0 if self.backend is None else len(self.backend.ledger.modes))

    def close(self):
        if self.writer:self.writer.close()
        atomic_json(self.output/'field_observations.json',self.frames)

    def export(self,mapper,xyz,labels,confidence,instance_ids,*,graph_mapping,radii,**kwargs):
        if self.capture_only:
            return xyz,labels,confidence,instance_ids,dict(capture_only=True)
        start=time.perf_counter()
        self.backend.save(self.output/'field_map')
        core_ids=kwargs.get('reference_core_ids')
        result=decode_surface(self.backend,xyz,labels,confidence,instance_ids if core_ids is None else core_ids,graph_mapping,radii,
                              text_provider=self.provider)
        details=dict(self.backend.ledger.statistics(),export_s=time.perf_counter()-start,
                     files={p.name:p.stat().st_size for p in (self.output/'field_map').iterdir() if p.is_file()})
        atomic_json(self.output/'field_export.json',details)
        return (*result,details)


def decode_surface(backend,xyz,labels,confidence,reference_ids,graph_mapping,radii,*,text_provider=None,
                   text_features=None,label_ids=None):
    from .identity_core_partition import decode_identity_cores
    from .field_readout import sample_observed_support_grid
    original_xyz=np.asarray(xyz)
    if backend.config.stage=='S':
        xyz=sample_observed_support_grid(backend.snapshot,backend.ledger,backend.config)
    if backend.config.stage in ('O','S'):
        if text_features is None:
            # Text features from the SAME shared encoder and prompt policy.
            provider=text_provider
            while not hasattr(provider,'text'):
                provider=getattr(provider,'proposal_provider',getattr(provider,'provider',None))
                if provider is None:raise ValueError('query text features unavailable')
            text_features=provider.text.detach().float().cpu().numpy()
            label_ids=provider.target_label_ids
        labels=np.zeros(len(xyz),np.uint16);confidence=np.zeros(len(xyz),np.float32);identity=np.zeros(len(xyz),np.int64)
        for start in range(0,len(xyz),backend.config.query_chunk_points):
            selected=slice(start,start+backend.config.query_chunk_points)
            labels[selected],confidence[selected],_=backend.query_text(xyz[selected],text_features,label_ids)
            identity[selected],_,_=backend.decode(xyz[selected])
        identity=np.where(identity<REGION_BASE,identity,0)
        return xyz,labels,confidence,identity
    parents=np.zeros(len(xyz),np.uint64);identities=np.zeros(len(xyz),np.int64)
    for start in range(0,len(xyz),backend.config.query_chunk_points):
        selected=slice(start,start+backend.config.query_chunk_points)
        parents[selected]=backend.index.query(xyz[selected],device=backend.config.device).hard(backend.snapshot)[0]
        identities[selected],_,_=backend.decode(xyz[selected],parent_ids=parents[selected])
    # Same frozen core merger for Q/R. F/D additionally make local partitions;
    # tracker IDs are never overwritten or fed back from this publication.
    ids,_=decode_identity_cores(xyz,reference_ids,labels,identities,parents,
        graph_mapping=graph_mapping,radius_by_label=radii)
    if backend.config.stage in ('F','D'):
        ids=partition_surface_by_tracks(ids,identities)
    return xyz,labels,confidence,ids


def partition_surface_by_tracks(core_ids, track_ids):
    """One-to-one naming alignment only; preserve distinct track partitions.

    IDs are arbitrary metric names: map a track to its largest unused reference
    core, and allocate fresh IDs for additional tracks. Unknown remains the old
    core. This routine cannot mutate a tracker and consumes no semantic/GT.
    """
    cores=np.asarray(core_ids,np.int64);tracks=np.asarray(track_ids,np.int64)
    out=cores.copy();valid=(cores>0)&(tracks>0)&(tracks<REGION_BASE)
    pairs,count=np.unique(np.column_stack((tracks[valid],cores[valid])),axis=0,return_counts=True)
    order=np.lexsort((pairs[:,1],pairs[:,0],-count)) if len(pairs) else []
    mapping={};used=set();next_id=int(cores.max(initial=0))+1
    for i in order:
        track,core=map(int,pairs[i])
        if track not in mapping and core not in used:mapping[track]=core;used.add(core)
    for track in sorted(map(int,np.unique(tracks[valid]))):
        if track not in mapping:mapping[track]=next_id;next_id+=1
    for track,value in mapping.items():out[valid&(tracks==track)]=value
    return out
