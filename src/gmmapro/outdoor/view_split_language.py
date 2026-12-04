"""Two pose-separated object/region prototype streams for conservative readout.

No language features on Gaussians. This auxiliary veto cannot change tracker
identity or invent a class absent from the already queried open vocabulary.
Agreement is a robustness check, not statistically independent calibration.
"""
from dataclasses import dataclass
import numpy as np
from .object_language_bank import TrackLanguageBank,TrackLanguageObservation


@dataclass(frozen=True)
class ViewSplitConfig:
    translation_m: float = .1
    rotation_degrees: float = 3.
    journal_frames: int = 8

    def __post_init__(self):
        if not np.isfinite([self.translation_m,self.rotation_degrees]).all() or min(self.translation_m,self.rotation_degrees)<=0 or self.journal_frames<1:
            raise ValueError('positive pose separation and journal required')


class ViewSplitLanguageBank:
    def __init__(self, config=ViewSplitConfig(), *, feature_provenance=None):
        self.config=config
        self.banks=[TrackLanguageBank(minimum_observations=1,retraction_window_frames=config.journal_frames,
            feature_provenance=feature_provenance) for _ in range(2)]
        self.routing={};self.journal={};self.latest=-1;self.dimension=None

    def update(self, frame, pose, observations, *, is_free=False):
        pose=np.asarray(pose,float)
        if (frame<=self.latest or pose.shape!=(4,4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3],[0,0,0,1])
                or not np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=1e-5)
                or np.linalg.det(pose[:3,:3])<0):
            raise ValueError('causal frame and rigid pose required')
        if is_free:raise ValueError('free space cannot carry language')
        grouped={};dimension=self.dimension
        for obs in observations:
            feature=np.asarray(obs.feature,float).reshape(-1)
            if obs.track_id<=0 or obs.weight<=0 or not np.isfinite(obs.weight) or not np.isfinite(feature).all() or np.linalg.norm(feature)<=1e-12:
                continue
            if dimension is None:dimension=len(feature)
            if len(feature)!=dimension:raise ValueError('feature dimensions differ')
            grouped.setdefault(int(obs.track_id),[]).append(obs)
        routes={};updates=[[],[]];old={};accepted=0
        for entity,records in sorted(grouped.items()):
            previous=self.routing.get(entity)
            if previous is not None:
                count,last=previous
                angle=np.degrees(np.arccos(np.clip((np.trace(last[:3,:3].T@pose[:3,:3])-1)*.5,-1,1)))
                if np.linalg.norm(last[:3,3]-pose[:3,3])<self.config.translation_m and angle<self.config.rotation_degrees:
                    continue
            else:count=0
            updates[count%2].extend(records);routes[entity]=(count+1,pose.copy());old[entity]=previous;accepted+=1
        for bank,records in zip(self.banks,updates):bank.update_frame(frame,records)
        self.dimension=dimension;self.routing.update(routes);self.journal[frame]=old;self.latest=int(frame)
        while len(self.journal)>self.config.journal_frames:del self.journal[min(self.journal)]
        return dict(entities_observed=len(grouped),pose_separated_accepted=accepted,rejected_same_pose=len(grouped)-accepted)

    def retract_latest(self):
        if not self.journal:raise ValueError('no buffered frame to retract')
        frame=max(self.journal)
        for bank in self.banks:bank.retract_frame(frame)
        for entity,previous in self.journal.pop(frame).items():
            if previous is None:self.routing.pop(entity,None)
            else:self.routing[entity]=previous
        # Keep the ingestion high-water mark: duplicate replay is not allowed.
        return frame

    def query_arrays(self):
        records=[{r['track_id']:r for r in bank.records()} for bank in self.banks]
        ids=np.array(sorted(set(records[0])&set(records[1])),np.int64)
        dimension=self.dimension or 0
        features=np.empty((2,len(ids),dimension),np.float32)
        counts=np.empty((2,len(ids)),np.int64)
        for group in range(2):
            for j,entity in enumerate(ids):
                features[group,j]=records[group][int(entity)]['prototype']
                counts[group,j]=records[group][int(entity)]['observation_count']
        return ids,features,counts


def consensus_veto(local, base_labels, proposed_labels, entity_ids, features, text, label_ids, *, margin=.03):
    """Only retain changes supported by BOTH pose-separated prototype streams."""
    local=np.asarray(local);base=np.asarray(base_labels);proposed=np.asarray(proposed_labels)
    ids=np.asarray(entity_ids,np.int64);features=np.asarray(features);text=np.asarray(text,float);labels=np.asarray(label_ids)
    if (base.ndim!=1 or local.shape!=base.shape or proposed.shape!=base.shape
            or features.ndim!=3 or features.shape[:2]!=(2,len(ids)) or text.ndim!=2
            or features.shape[-1]!=text.shape[1] or len(text)!=len(labels) or not len(labels)
            or len(np.unique(ids))!=len(ids) or len(np.unique(labels))!=len(labels)
            or not np.isfinite(features).all() or not np.isfinite(text).all() or not np.isfinite(margin) or margin<0):
        raise ValueError('aligned finite two-stream prototypes required')
    # Validate the entire bank, but only cast/normalize/query entities involved
    # in actual proposed changes. This is exact pruning, not evidence eviction.
    candidate=np.flatnonzero(proposed!=base)
    used=np.isin(ids,np.unique(local[candidate]))
    ids=ids[used];features=np.asarray(features[:,used],float)
    norm=np.linalg.norm(features,axis=2,keepdims=True)
    if np.any(np.linalg.norm(text,axis=1)<=1e-12):raise ValueError('nonzero text required')
    features=features/np.maximum(norm,1e-12);text=text/np.linalg.norm(text,axis=1,keepdims=True)
    order=np.argsort(ids);ids=ids[order];features=features[:,order];norm=norm[:,order]
    order=np.argsort(labels);labels=labels[order];text=text[order]
    similarity=features@text.T
    winners=np.argmax(similarity,axis=2)
    out=base.copy();available=0;passed=0
    for begin in range(0,len(candidate),65536):
        rows=candidate[begin:begin+65536];pos=np.searchsorted(ids,local[rows])
        valid=pos<len(ids);jj=np.flatnonzero(valid);valid[jj]=ids[pos[jj]]==local[rows[jj]]
        rows,pos=rows[valid],pos[valid];available+=len(rows)
        oldpos=np.searchsorted(labels,base[rows]);oldknown=oldpos<len(labels)
        jj=np.flatnonzero(oldknown);oldknown[jj]=labels[oldpos[jj]]==base[rows[jj]]
        keep=np.ones(len(rows),bool)
        for group in range(2):
            win=winners[group,pos];current=np.full(len(rows),-1.)
            current[oldknown]=similarity[group,pos[oldknown],oldpos[oldknown]]
            keep&=(labels[win]==proposed[rows])&(norm[group,pos,0]>1e-12)&(similarity[group,pos,win]-current>=margin)
        out[rows[keep]]=proposed[rows[keep]];passed+=int(keep.sum())
    return out,dict(proposed_changes=len(candidate),two_stream_available=available,accepted_changes=passed,
        rejected_changes=len(candidate)-passed,semantics_only=True,calibrated_probability=False)
