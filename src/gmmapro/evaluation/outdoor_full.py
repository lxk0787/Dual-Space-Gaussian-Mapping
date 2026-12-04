"""Frozen full-observation baseline orchestration helpers, no GT in decoders."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from .instance_partition import instance_iou_matrix

ROOT=Path(__file__).resolve().parents[3]
METHOD_ENCODERS={'RayFronts':'rayfronts','NACLIP-3D':'naclip_3d','Trident-3D':'trident_3d','ConceptFusion':'conceptfusion'}
KITTI_THINGS=[11,24,25,26,27,28,31,32,33]

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def load_dataset(job):
    from gmmapro.outdoor import Kitti360Dataset,Kitti360DatasetConfig,SemanticKittiDataset,SemanticKittiDatasetConfig
    common=dict(root=Path(job['root']),sequence=job['sequence'],start=job['start'],end=job['end'],step=job['step'],max_depth_m=80)
    if job['dataset']=='kitti360':return Kitti360Dataset(Kitti360DatasetConfig(**common))
    return SemanticKittiDataset(SemanticKittiDatasetConfig(**common))

def taxonomy(dataset):
    if dataset=='kitti360':
        return {7:'road',8:'sidewalk',11:'building',12:'wall',13:'fence',17:'pole',19:'traffic light',20:'traffic sign',21:'vegetation',22:'terrain',24:'person',26:'car',27:'truck',32:'motorcycle',33:'bicycle'},KITTI_THINGS,lambda x:x
    from .semantic_kitti import OFFICIAL_CLASS_NAMES,remap_official
    return {i:OFFICIAL_CLASS_NAMES[i] for i in range(1,20)},list(range(1,9)),remap_official

def moving_ids(xml_path):
    from kitti360scripts.helpers.labels import kittiId2label
    result=set()
    for _,el in ET.iterparse(xml_path,events=('end',)):
        timestamp=el.find('timestamp')
        if timestamp is not None:
            if int(timestamp.text)>=0:
                semantic=kittiId2label[int(el.find('semanticId').text)].id
                iid=int(el.find('instanceId').text)
                if iid>0:result.add(semantic*1000+iid)
            el.clear()
    return sorted(result)

def cc26(xyz,labels,things,grid=.5):
    """Deterministic map-level instance adaptation, NOT native tracking."""
    xyz=np.asarray(xyz);labels=np.asarray(labels)
    keys=np.rint(xyz/grid).astype(np.int64)
    if not np.allclose(keys*grid,xyz,atol=1e-5):raise ValueError('publication grid required')
    if len(np.unique(keys,axis=0))!=len(keys):raise ValueError('one point per cell required')
    result=np.zeros(len(xyz),np.uint32);next_id=1
    for label in sorted(things):
        idx=np.flatnonzero(labels==label)
        if not len(idx):continue
        # At most 26 edges per grid point; no dense NxN distance matrix.
        order=np.lexsort((keys[idx,2],keys[idx,1],keys[idx,0]));idx=idx[order]
        pairs=cKDTree(keys[idx]).query_pairs(np.sqrt(3)+1e-9,output_type='ndarray')
        graph=coo_matrix((np.ones(len(pairs),np.uint8),(pairs[:,0],pairs[:,1])),shape=(len(idx),len(idx))).tocsr()
        count,components=connected_components(graph,directed=False)
        minima=np.full(count,len(idx),np.int64);np.minimum.at(minima,components,np.arange(len(idx)))
        remap=np.empty(count,np.uint32);remap[np.argsort(minima)]=np.arange(next_id,next_id+count,dtype=np.uint32)
        result[idx]=remap[components];next_id+=count
    return result

def confidence_table(ids,confidence):
    unique,inverse=np.unique(ids,return_inverse=True)
    sums=np.bincount(inverse,weights=confidence);counts=np.bincount(inverse)
    return {int(i):float(s/c) for i,s,c in zip(unique,sums,counts) if i}

def ap_events(gt_ids,pred_ids,pred_semantic,confidence,thresholds,minimum=50):
    """One observation; confidence is map-derived, never GT-derived."""
    gi,pi,matrix=instance_iou_matrix(gt_ids,pred_ids,minimum)
    invalid=[int(i) for i in pi if not np.isfinite(confidence[int(i)])]
    if invalid:
        # A missing score is not a zero score or an FP. Preserve all masks and
        # GT counts, but do not manufacture a ranking or discard this class.
        return {str(round(t,2)):dict(gt_count=len(gi),events=[],unavailable=True,
            reason='nonfinite_predicted_component_confidence',invalid_instances=invalid)
            for t in thresholds}
    order=sorted(range(len(pi)),key=lambda j:(-confidence[int(pi[j])],int(pi[j])))
    result={}
    for threshold in thresholds:
        used=set();events=[]
        for j in order:
            available=[i for i in range(len(gi)) if i not in used and matrix[i,j]>=threshold]
            best=max(available,key=lambda i:(matrix[i,j],-int(gi[i]))) if available else None
            if best is not None:used.add(best)
            events.append([confidence[int(pi[j])],int(best is not None)])
        result[str(round(threshold,2))]=dict(gt_count=len(gi),events=events)
    return result

def average_precision(events,gt_count):
    if gt_count==0:return None
    if not events:return 0.
    a=np.asarray(events,float);a=a[np.argsort(-a[:,0],kind='stable')]
    # Evaluate only after all tied scores; no arbitrary tie-order PR benefit.
    ends=np.r_[np.flatnonzero(a[:-1,0]!=a[1:,0]),len(a)-1]
    tp=np.cumsum(a[:,1])[ends];precision=tp/(ends+1);recall=tp/gt_count
    recall=np.r_[0.,recall,1.];precision=np.r_[0.,precision,0.]
    precision=np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall)*precision[1:]))

def panoptic_counts(gt_semantic,gt_ids,pred_semantic,pred_ids,taxonomy,things,minimum=50):
    """Project-adapted PQ sufficient statistics on the same frozen support.

    Stuff is one semantic region per observation, NOT a claimed persistent
    object. Strict IoU > .5; the registered 50-point threshold applies equally.
    """
    result={}
    for c in taxonomy:
        gi=np.where(gt_semantic==c,gt_ids if c in things else 1,0)
        pi=np.where(pred_semantic==c,pred_ids if c in things else 1,0)
        g,p,matrix=instance_iou_matrix(gi,pi,minimum)
        matches=matrix>.5
        tp=int(matches.sum())
        result[str(c)]=dict(tp=tp,fp=len(p)-tp,fn=len(g)-tp,iou_sum=float(matrix[matches].sum()))
    return result

def panoptic_summary(counts,things):
    classes={}
    for c,v in counts.items():
        denom=v['tp']+.5*(v['fp']+v['fn'])
        classes[c]=dict(v,pq=v['iou_sum']/denom if denom else None,
            sq=v['iou_sum']/v['tp'] if v['tp'] else 0. if denom else None,
            rq=v['tp']/denom if denom else None)
    def mean(key,subset):
        vals=[v[key] for c,v in classes.items() if int(c) in subset and v[key] is not None]
        return float(np.mean(vals)) if vals else None
    labels=list(map(int,classes))
    return dict(classes=classes,**{key:mean(key,labels) for key in ['pq','sq','rq']},
        pq_things=mean('pq',things),pq_stuff=mean('pq',[c for c in labels if c not in things]))
