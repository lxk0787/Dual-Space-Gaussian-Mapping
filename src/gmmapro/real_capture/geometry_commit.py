"""Read-only consistency gate for publishing a new geometry revision.

A previously low-risk probe turning occupied diagnoses an inconsistent update.
It NEVER erases an obstacle or certifies robot safety. Rejected whole revisions
remain pending for registration/loop correction; the last committed map stays.
"""
import numpy as np


class GeometryCommitGuard:
    def __init__(self,*,anchor_limit=16384,free_threshold=.05,occupied_threshold=.5,
                 conflict_fraction=.01,minimum_conflicts=16):
        if not (0<free_threshold<occupied_threshold<1 and 0<=conflict_fraction<1):raise ValueError('Invalid revision thresholds')
        if anchor_limit<minimum_conflicts or minimum_conflicts<1:raise ValueError('Invalid probe limits')
        self.limit=anchor_limit;self.free_threshold=free_threshold;self.occupied_threshold=occupied_threshold
        self.fraction=conflict_fraction;self.minimum=minimum_conflicts
        self.anchors=np.empty((0,3),np.float32);self.committed_frame=None;self.history=[]

    def consider(self,native,frame,probes):
        probes=np.asarray(probes,np.float32).reshape(-1,3)
        if not np.isfinite(probes).all():raise ValueError('Finite probes required')
        prior,_=native.query_occupancy_batch(self.anchors) if len(self.anchors) else (np.empty(0),None)
        prior=np.asarray(prior);invalid=int((~np.isfinite(prior)).sum());conflicts=int((prior>=self.occupied_threshold).sum())
        budget=max(self.minimum,int(np.ceil(len(self.anchors)*self.fraction)))
        if len(self.anchors):budget=min(budget,len(self.anchors)-1)
        mean,_=native.query_occupancy_batch(probes) if len(probes) else (np.empty(0),None)
        mean=np.asarray(mean);good=np.isfinite(mean)&(mean<self.free_threshold)
        accepted=not invalid and conflicts<=budget and (self.committed_frame is not None or int(good.sum())>=self.minimum)
        row=dict(frame=int(frame),accepted=accepted,previous_committed_frame=self.committed_frame,anchors=len(self.anchors),
            newly_occupied=conflicts,invalid=invalid,conflict_budget=budget,
            decision='commit_consistent_revision' if accepted else 'quarantine_revision_keep_previous_commit')
        if accepted:
            candidates=np.vstack([self.anchors,probes[good]])
            _,ids=np.unique(np.floor(candidates/.05).astype(np.int64),axis=0,return_index=True);ids=np.sort(ids)
            if len(ids)>self.limit:ids=ids[np.linspace(0,len(ids)-1,self.limit,dtype=int)]
            self.anchors=candidates[ids];self.committed_frame=int(frame)
        row.update(committed_frame=self.committed_frame,retained_anchors=len(self.anchors),
            safety_certificate=False,occupied_components_removed=0)
        self.history.append(row);return row


def body_probes(centers,radius=.19):
    """Deterministic model-consistency samples, NOT a sampled safety oracle."""
    centers=np.asarray(centers,float).reshape(-1,3)
    k=np.arange(32);z=1-2*(k+.5)/32;angle=k*np.pi*(3-np.sqrt(5))
    unit=np.c_[np.sqrt(1-z*z)*np.cos(angle),np.sqrt(1-z*z)*np.sin(angle),z]
    offsets=np.vstack([np.zeros((1,3)),radius*.5*unit,radius*unit])
    return (centers[:,None,:]+offsets).reshape(-1,3).astype(np.float32)
