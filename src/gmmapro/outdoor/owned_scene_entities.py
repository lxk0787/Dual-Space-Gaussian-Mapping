"""U16O: decode only observed pixel-owned support, not whole proposal support.

Full overlapping masks remain available to identity tracking and language
encoding. A separate bounded *geometric* coreset respects per-frame pixel
ownership for the published object surface. No descriptors are stored here.
"""
import time
import numpy as np
from .scene_entities import SceneEntityMap
from .parallel_entities import reattach_observed_tracks
from .instance_tracks import _voxel_coreset
from .semantic_map import depth_to_world


class OwnedSupport:
    def __init__(self, voxel_m=.25, maximum_points=4096):
        if not np.isfinite(voxel_m) or voxel_m<=0 or maximum_points<=0:
            raise ValueError('positive coreset budgets required')
        self.voxel_m,self.maximum_points=voxel_m,maximum_points
        self.records={}
        self.last_frame=-1

    def update(self, frame_index, xyz, ids):
        if frame_index<=self.last_frame:raise ValueError('support frames must increase')
        xyz=np.asarray(xyz,np.float32).reshape(-1,3)
        ids=np.asarray(ids,np.int64).reshape(-1)
        if len(ids)!=len(xyz) or np.any(ids<0):raise ValueError('aligned nonnegative IDs required')
        keep=(ids>0)&np.isfinite(xyz).all(axis=1)
        xyz,ids=xyz[keep],ids[keep]
        order=np.argsort(ids,kind='stable');xyz,ids=xyz[order],ids[order]
        cuts=np.r_[0,1+np.flatnonzero(ids[1:]!=ids[:-1]),len(ids)]
        for a,b in zip(cuts[:-1],cuts[1:]):
            if b-a<3:continue
            key=int(ids[a]);old=self.records.get(key)
            points=xyz[a:b] if old is None else np.concatenate((old['points'],xyz[a:b]))
            points=_voxel_coreset(points,self.voxel_m,self.maximum_points)
            self.records[key]=dict(points=points,views=1 if old is None else old['views']+1,
                                   first=frame_index if old is None else old['first'],last=frame_index)
        self.last_frame=frame_index

    def support(self, minimum_views=2):
        xyz,ids=[],[]
        for key,row in sorted(self.records.items()):
            if row['views']>=minimum_views:
                xyz.append(row['points']);ids.append(np.full(len(row['points']),key,np.int64))
        return (np.concatenate(xyz) if xyz else np.empty((0,3),np.float32),
                np.concatenate(ids) if ids else np.empty(0,np.int64))

    def statistics(self):
        return dict(owned_regions=len(self.records),owned_points=sum(len(r['points']) for r in self.records.values()),
                    owned_multiview_regions=sum(r['views']>=2 for r in self.records.values()),
                    owned_support_payload_bytes=sum(r['points'].nbytes for r in self.records.values()))


class OwnedSceneEntityMap(SceneEntityMap):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.owned=OwnedSupport(self.tracker.config.coreset_voxel_m,self.tracker.config.maximum_coreset_points)

    def observe_pixel_ownership(self, frame, entities, frame_index):
        start=time.perf_counter()
        valid=np.isfinite(frame.depth_m)&(frame.depth_m>0)
        self.owned.update(frame_index,depth_to_world(frame)[valid],entities[valid])
        self._owned_time=time.perf_counter()-start

    def integrate(self,frame,proposal_masks,frame_index):
        row=super().integrate(frame,proposal_masks,frame_index)
        row.update(owned_support_s=self._owned_time,**self.owned.statistics())
        return row

    def identity_surface(self):
        xyz,parents=self.geometry.occupied_surface()
        support,fragment_ids=self.owned.support(self.config.minimum_track_views)
        ids=self.tracker.remap(fragment_ids)
        entities,confidence=reattach_observed_tracks(xyz,support,ids,self.config.support_radius_m)
        _,_,lifecycle=self.tracker.support(minimum_observation_frames=self.config.minimum_track_views)
        lifecycle['owned_support']=self.owned.statistics()
        return dict(xyz=xyz,parent_ids=parents,entity_ids=entities,
                    instance_ids=np.where(entities%2,entities,0),identity_confidence=confidence),lifecycle

    def published_support(self):
        return self.owned.support(self.config.minimum_track_views)
