#!/usr/bin/env python3
"""Validate paired cached-map gates and render reproducible diagnostic figures."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gmmapro.evaluation.outdoor_common import assert_comparable


def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')


def validate_pair(root):
    paired=read(root/'paired_manifest.json')
    if len(paired)!=2 or any(x['exit_code'] for x in paired):raise ValueError('failed paired process')
    manifests={k:read(root/k/'manifest.json') for k in ('control','consensus')}
    rows={k:read(root/k/'scene_wise.json')[k] for k in manifests}
    if any(m['status']!='complete' or m['failures'] for m in manifests.values()):raise ValueError('incomplete mapping')
    a,b=manifests.values()
    if a['selected_frames']!=b['selected_frames'] or len(rows['control'])!=len(rows['consensus']):raise ValueError('frame mismatch')
    for r,s in zip(rows['control'],rows['consensus']):assert_comparable(r,s)
    for r,s in zip(a['frames'],b['frames']):
        for key in ('frame_id','rgb_sha','depth_sha','pose_sha','cache','proposals','consensus'):
            if r[key]!=s[key]:raise ValueError(f'paired input/evidence mismatch: {key}')
    with np.load(root/'control/control_ellipsoids.npz') as x,np.load(root/'consensus/consensus_ellipsoids.npz') as y:
        for key in ('means','covariances','is_free'):
            np.testing.assert_array_equal(x[key],y[key])
        for z in (x,y):assert not np.count_nonzero(z['semantic_labels'][z['is_free'].astype(bool)])
    return manifests,rows


def cloud(ax,xyz,labels,pose,title):
    camera=(xyz-pose[:3,3])@pose[:3,:3]
    p=camera[:,[2,0,1]]*np.array([1,-1,-1])
    valid=np.isfinite(p).all(1)&(np.linalg.norm(p,axis=1)<=80)
    p=p[valid];labels=labels[valid]
    sel=np.linspace(0,len(p)-1,min(8000,len(p)),dtype=int)
    ax.scatter(*p[sel].T,c=labels[sel]%20,cmap='tab20',vmin=0,vmax=19,s=.4)
    ax.set_title(title);axes(ax)


def axes(ax):
    ax.set_xlabel('forward (m)');ax.set_ylabel('left (m)');ax.set_zlabel('up (m)')
    ax.view_init(25,-115);ax.set_box_aspect((1,1,.5))


def ellipsoids(ax,path,pose,title):
    with np.load(path) as z:
        means=z['means'];cov=z['covariances'];free=z['is_free'].astype(bool)
    cam=(means-pose[:3,3])@pose[:3,:3]
    eligible=np.flatnonzero(np.linalg.norm(cam,axis=1)<=80)
    chosen=eligible[np.linspace(0,len(eligible)-1,min(200,len(eligible)),dtype=int)]
    transform=pose[:3,:3].T[[2,0,1],:]*np.array([1,-1,-1])[:,None]
    t=np.linspace(0,2*np.pi,22)
    for i in chosen:
        val,vec=np.linalg.eigh(cov[i]);basis=transform@vec@np.diag(2*np.sqrt(np.maximum(val,0)))
        center=transform@(means[i]-pose[:3,3])
        for a,b in ((0,1),(0,2),(1,2)):
            points=center[:,None]+basis[:,a,None]*np.cos(t)+basis[:,b,None]*np.sin(t)
            ax.plot(*points,color='tab:blue' if free[i] else 'tab:orange',alpha=.25,linewidth=.45)
    ax.set_title(title+'\n2σ; max 200 sampled; occupied orange/free blue');axes(ax)


def figures(root,out,names,aggregates,manifests):
    fig,ax=plt.subplots(figsize=(11,4))
    x=np.arange(len(names))
    for k,offset in [('control',-.18),('consensus',.18)]:
        ax.bar(x+offset,aggregates[k]['all']['semantic']['class_iou'],.36,label=k)
    ax.set_xticks(x);ax.set_xticklabels(names,rotation=65,ha='right');ax.set_ylabel('semantic IoU');ax.legend();fig.tight_layout();fig.savefig(out/'class_iou.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3))
    for k in manifests:
        ax.plot([f['frame_id'] for f in manifests[k]['frames']],[f[k+'_mapping_s'] for f in manifests[k]['frames']],label=k)
    ax.set_xlabel('frame ID');ax.set_ylabel('cached mapping + graph (s)');ax.legend();fig.tight_layout();fig.savefig(out/'timing.png',dpi=150);plt.close(fig)
    fid=manifests['control']['selected_frames'][-1]
    with np.load(root/f'control/sensor_frames/{fid:06d}.npz') as z:s={k:z[k] for k in z.files}
    fig=plt.figure(figsize=(16,9))
    for i,(key,title) in enumerate([('rgb','RGB'),('base_labels','Frozen base frontend'),('candidate_labels','Same-encoder consensus')],1):
        ax=fig.add_subplot(2,3,i)
        if key=='rgb':ax.imshow(s[key])
        else:ax.imshow(s[key]%20,cmap='tab20',vmin=0,vmax=19)
        ax.set_title(title);ax.axis('off')
    with np.load(root/f'control/queries/{fid:06d}.npz') as q:
        keep=q['observed_mask']&q['static_mask']&(q['ranges_m']<=80)
        cloud(fig.add_subplot(234,projection='3d'),q['query_xyz'][keep],q['gt_semantic_raw'][keep],s['pose'],'GT: observed static query support')
    for i,k in enumerate(('control','consensus'),5):
        ellipsoids(fig.add_subplot(2,3,i,projection='3d'),root/k/f'{k}_ellipsoids.npz',s['pose'],k)
    fig.tight_layout();fig.savefig(out/'qualitative_ellipsoids.png',dpi=150);plt.close(fig)
    # Compare labels at exactly the same measured query locations, not different surfaces.
    from scipy.spatial import cKDTree
    with np.load(root/f'control/queries/{fid:06d}.npz') as q:
        keep=q['observed_mask']&q['static_mask']&(q['ranges_m']<=80)
        xyz=q['query_xyz'][keep];gt=q['gt_semantic_raw'][keep]
    fig=plt.figure(figsize=(15,5))
    cloud(fig.add_subplot(131,projection='3d'),xyz,gt,s['pose'],'GT: same observed query points')
    for i,k in enumerate(('control','consensus'),2):
        with np.load(root/k/f'{k}.npz') as z:
            distance,index=cKDTree(z['xyz']).query(xyz,distance_upper_bound=.5)
            pred=np.zeros(len(xyz),np.uint16);valid=np.isfinite(distance);pred[valid]=z['labels'][index[valid]]
        cloud(fig.add_subplot(1,3,i,projection='3d'),xyz,pred,s['pose'],k+' at identical queries')
    fig.tight_layout();fig.savefig(out/'query_semantics.png',dpi=150);plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);report={}
    for dataset in ('semantickitti','kitti360','tartanground'):
        root=a.runs_root/dataset;manifests,rows=validate_pair(root)
        out=a.output/dataset;out.mkdir(exist_ok=True)
        aggregates={k:read(root/k/'aggregate.json')[k] for k in manifests}
        config=read(root/'control/resolved_config.json');write(out/'resolved_config.json',config)
        write(out/'aggregate.json',aggregates);write(out/'scene_wise.json',rows);write(out/'manifests.json',manifests)
        result={}
        for k,m in manifests.items():
            sem=aggregates[k]['all']['semantic'];inst=aggregates[k]['all']['instance']
            timing=np.array([r[k+'_mapping_s'] for r in m['frames']])
            changed=sum(f['consensus']['changed_pixels'] for f in m['frames']);valid_changes=0
            for fid in m['selected_frames']:
                with np.load(root/k/f'sensor_frames/{fid:06d}.npz') as z:
                    valid_changes+=int(((z['base_labels']!=z['candidate_labels'])&np.isfinite(z['depth'])&(z['depth']>0)).sum())
            result[k]=dict(semantic_miou=sem['miou_fixed_taxonomy'],f_miou=sem['frequency_weighted_iou'],mAcc=sem['mean_accuracy'],accuracy=sem['accuracy'],
                unlabeled=sem['unknown_prediction_fraction'],instance=inst,
                mapping_mean_s=float(timing.mean()),mapping_p50_s=float(np.median(timing)),mapping_p95_s=float(np.percentile(timing,95)),
                supplemental_encoder_mean_s=float(np.mean([f['frontend_s'] for f in m['frames']])),
                map_bytes=m['maps'][k]['serialized']['total_serialized'],object_bank_bytes=m['object_language_bank']['serialized_bytes'],
                total_map_plus_bank_bytes=m['maps'][k]['serialized']['total_serialized']+m['object_language_bank']['serialized_bytes'],
                changed_image_pixels=changed,changed_depth_valid_pixels=valid_changes,
                occupied=m['maps'][k]['statistics']['occupied_components'],free=m['maps'][k]['statistics']['free_components'],
                query_points=aggregates[k]['all']['evaluated_points'])
            if inst is not None:
                fr=[r['scopes']['all']['instance']['fragmentation_merge'] for r in rows[k]]
                result[k]['instance_frame_mean_errors']={name:float(np.mean([v[name] for v in fr]))
                    for name in ('foreground_unlabeled_fraction','fragmentation_error','merge_error')}
        result['paired_delta']={k:result['consensus'][k]-result['control'][k] for k in ('semantic_miou','f_miou','mAcc','accuracy','unlabeled','total_map_plus_bank_bytes')}
        result['geometry_exactly_equal']=True;result['scene_bootstrap95']=None;result['seed_std']=None
        report[dataset]=result;figures(root,out,config['target_names'],aggregates,manifests)
    write(a.output/'summary.json',report)


if __name__=='__main__':main()
