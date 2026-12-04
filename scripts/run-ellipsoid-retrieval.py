#!/usr/bin/env python3
"""Frozen object-feature text retrieval, RGB evidence, and 3D support figures."""
import argparse
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse,Rectangle

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('assets',ROOT/'scripts/navigation-assets.py')
assets=importlib.util.module_from_spec(spec);spec.loader.exec_module(assets)


def sensor_image_path(dataset,frame):
    """The two established sensor adapters intentionally have different APIs."""
    if hasattr(dataset,'_image_path'):return dataset._image_path(frame)
    return dataset.image_path(frame)


def ellipse(ax,mean,cov,color,axes=(0,1),sigma=2,alpha=.25):
    q=cov[np.ix_(axes,axes)];v,r=np.linalg.eigh(q)
    ax.add_patch(Ellipse(mean[list(axes)],2*sigma*np.sqrt(max(v[1],0)),2*sigma*np.sqrt(max(v[0],0)),
                         angle=np.degrees(np.arctan2(r[1,1],r[0,1])),fill=False,edgecolor=color,alpha=alpha,lw=.45))


def run(scene,root,config):
    from gmmapro.navigation.retrieval import rank_objects
    task,source=assets.source(scene);out=root/scene;out.mkdir(parents=True,exist_ok=True)
    if not (out/'geometry.npz').exists():assets.prepare(scene,root,config)
    geo=np.load(out/'geometry.npz');queries=config['retrieval_queries'][scene];tick=time.perf_counter()
    rgb=None;objects=None;model=None;records=[]
    if task['domain']=='indoor':
        import torch
        from transformers import AutoModel,AutoProcessor
        from gmmapro.evaluation.gmm_compression import load_model
        torch.set_num_threads(6)
        checkpoint=Path('/checkpoints/huggingface/google/siglip-large-patch16-384')
        network=AutoModel.from_pretrained(str(checkpoint),local_files_only=True).eval()
        processor=AutoProcessor.from_pretrained(str(checkpoint),local_files_only=True)
        prompts=['a photo of a '+q for q in queries]
        inputs=processor(text=prompts,padding='max_length',truncation=True,return_tensors='pt')
        with torch.inference_mode():text=network.get_text_features(**inputs).float().numpy()
        del network
        objects=np.load(source/'serialized_map/object_table.npz')
        model=load_model(source/'serialized_map/lineage_instance_gmm.bin')
        valid=np.isin(objects['instance_ids'],np.unique(model.records['label']))
        text_seconds=time.perf_counter()-tick;tick=time.perf_counter()
        rankings=[rank_objects(objects['instance_ids'],objects['semantic_embeddings'],f,top_k=3,eligible=valid) for f in text]
        ranking_seconds=time.perf_counter()-tick
        from plyfile import PlyData
        post=json.loads((source/'postprocessed/postprocess.json').read_text())
        v=PlyData.read(post['surface'])['vertex'];stride=max(1,len(v)//45000)
        points=np.column_stack([v[k][::stride] for k in ('x','y','z')]);labels=np.asarray(v['label'])[::stride]
        colors=np.column_stack([v[k][::stride] for k in ('red','green','blue')])/255 if 'red' in v.data.dtype.names else np.full_like(points,.6)
        provenance=dict(encoder='SigLIP large patch16 384',checkpoint=assets.record(checkpoint/'model.safetensors'),
                        object_table=assets.record(source/'serialized_map/object_table.npz'),prompts=prompts)
    else:
        from gmmapro.outdoor.object_language_bank import TrackLanguageBank
        from gmmapro.outdoor.language_query import encode_queries
        bank_path=source/'maps/gmmap/object_language_bank.npz';bank=TrackLanguageBank.load(bank_path)
        text,prompts,encoder=encode_queries(bank.feature_provenance,queries,device='cpu')
        text_seconds=time.perf_counter()-tick;tick=time.perf_counter()
        rankings=[bank.query(f,top_k=3) for f in text];ranking_seconds=time.perf_counter()-tick
        for rr in rankings:
            for r in rr:r['object_id']=int(r['track_id']);r['cosine']=r.get('cosine_similarity',r.get('score'))
        points=geo['occupied_means'];colors=np.full_like(points,.65);labels=None
        provenance=dict(encoder=encoder,bank=assets.record(bank_path),feature_provenance=bank.feature_provenance,prompts=prompts)
    np.savez_compressed(out/'query_features.npz',text=text)
    # world axes: indoor Replica z is vertical; avoid accidental x/z floor plans.
    axes=(0,1) if task['domain']=='indoor' or scene.startswith('kitti360') else (0,2)
    backend=None
    if task['domain']!='indoor':
        from gmmapro.backends.gmmap_instance import GMMapInstanceBackend,AssociationConfig
        backend=GMMapInstanceBackend.from_saved_native_map(str(source/'maps/gmmap/map.gmmap'),config=AssociationConfig())
        from gmmapro.outdoor.field_dataset import FieldDatasetAdapter
        sensor=json.loads((Path('/runs/outdoor-field-v1-full-20260929/sensors')/(scene+'-s0.json')).read_text())
        outdoor_data=FieldDatasetAdapter(sensor['dataset'],'U18',out,'0',0,sensor_job=sensor).make_dataset(None)
    for index,(query,ranking) in enumerate(zip(queries,rankings)):
        render_geo=geo
        if backend is not None and ranking and ranking[0].get('aabb_min') is not None:
            # Global retrieval, target-local rendering. Never silently restrict the ranking
            # to the unrelated navigation crop at the start of the trajectory.
            low=np.asarray(ranking[0]['aabb_min'])-8.;high=np.asarray(ranking[0]['aabb_max'])+8.
            render_geo={}
            for kind,occupied in [('occupied',True),('free',False)]:
                parts=[backend._component_from_native(p) for p in backend._map.query_components(low.astype(np.float32),high.astype(np.float32),occupied)]
                parts=[p for p in parts if np.isfinite(p.covariance_xyz).all() and np.linalg.eigvalsh(p.covariance_xyz).min()>0]
                render_geo[kind+'_means']=np.asarray([p.mean_xyz-geo['origin'] for p in parts]).reshape(-1,3)
                render_geo[kind+'_covariances']=np.asarray([p.covariance_xyz for p in parts]).reshape(-1,3,3)
            points=render_geo['occupied_means'];colors=np.full_like(points,.65)
        fig=plt.figure(figsize=(15,10));ax=fig.add_subplot(221,projection='3d');ap=fig.add_subplot(222)
        ae=fig.add_subplot(223);detail=fig.add_subplot(224)
        ax.scatter(*points.T,c=colors,s=.3,alpha=.15);ap.scatter(points[:,axes[0]],points[:,axes[1]],c=colors,s=.6,alpha=.25)
        palette=['#e63946','#ffb703','#00a6a6'];target_points=[]
        for rank,r in enumerate(ranking):
            oid=r['object_id'];color=palette[rank]
            if labels is not None:
                selected=points[labels==oid]
            elif r.get('aabb_min') is not None:
                low=np.asarray(r['aabb_min'])-geo['origin'];high=np.asarray(r['aabb_max'])-geo['origin']
                selected=points[np.all((points>=low)&(points<=high),axis=1)]
            else:selected=np.empty((0,3))
            if len(selected):
                ax.scatter(*selected.T,color=color,s=2);ap.scatter(selected[:,axes[0]],selected[:,axes[1]],color=color,s=2,label='top {} ID {} cosine {:.3f}'.format(rank+1,oid,float(r['cosine'])))
            target_points.append(selected)
        for kind,color in [('occupied','#277da8'),('free','#999999')]:
            m,q=render_geo[kind+'_means'],render_geo[kind+'_covariances'];stride=max(1,len(m)//700)
            for c,s in zip(m[::stride],q[::stride]):ellipse(ae,c,s,color,axes)
        ae.autoscale_view()
        ae.set_title('Native occupied blue / free gray ellipsoids (2 sigma)')
        if objects is not None and len(target_points[0]):
            # View selection uses predicted target visibility, never GT.
            from PIL import Image
            traj=geo['trajectory'];target=target_points[0];best=(-1,None,None)
            for fi,pose in enumerate(traj):
                camera=(target-pose[:3,3])@pose[:3,:3]
                z=camera[:,2];u=np.rint(600*camera[:,0]/np.maximum(z,1e-8)+599.5).astype(int);v=np.rint(600*camera[:,1]/np.maximum(z,1e-8)+339.5).astype(int)
                good=(z>.1)&(u>=0)&(u<1200)&(v>=0)&(v<680)
                count=int(good.sum())
                if count>best[0]:best=(count,fi,(u[good],v[good],z[good]))
            frame=best[1]*10
            rgb=np.array(Image.open('/data/Replica/'+scene+'/results/frame{:06d}.jpg'.format(frame)))
            depth=np.array(Image.open('/data/Replica/'+scene+'/results/depth{:06d}.png'.format(frame)))/6553.5
            u,v,z=best[2];ok=np.abs(depth[v,u]-z)<.15
            detail.imshow(rgb);detail.scatter(u[ok],v[ok],s=5,c=palette[0],alpha=.7)
            detail.set_title('Predicted top-1 reprojected on RGB; frame '+str(frame));detail.axis('off')
            rframe=frame
        elif backend is not None and ranking[0].get('aabb_min') is not None:
            from PIL import Image
            from itertools import product
            low=np.asarray(ranking[0]['aabb_min']);high=np.asarray(ranking[0]['aabb_max'])
            corners=np.array(list(product(*zip(low,high))));center=(low+high)/2
            h,w=outdoor_data.image_size;k=outdoor_data.intrinsics;best=None
            for frame in sensor['selected_frames']:
                pose=outdoor_data._world_from_camera[frame]
                camera=(corners-pose[:3,3])@pose[:3,:3]
                if np.any(camera[:,2]<.2):continue
                uv=(camera@k.T);uv=uv[:,:2]/uv[:,2:3]
                cu=((center-pose[:3,3])@pose[:3,:3]);uvc=k@cu;uvc=uvc[:2]/uvc[2]
                if not (0<=uvc[0]<w and 0<=uvc[1]<h):continue
                score=float(np.linalg.norm(cu))
                if best is None or score<best[0]:best=(score,frame,uv)
            if best is not None:
                rframe=best[1]
                image_path=sensor_image_path(outdoor_data,rframe)
                rgb=np.asarray(Image.open(image_path))
                detail.imshow(rgb);uv=best[2];mn=uv.min(0);mx=uv.max(0)
                detail.add_patch(Rectangle(mn,*(mx-mn),fill=False,edgecolor=palette[0],lw=2))
                detail.set_xlim(0,w);detail.set_ylim(h,0)
                detail.set_title('Top-1 AABB on RGB, frame {} (no occlusion test)'.format(rframe));detail.axis('off')
            else:
                detail.text(.04,.7,'No selected camera fully sees the predicted AABB.\nID {} cosine {:.3f}'.format(ranking[0]['object_id'],ranking[0]['cosine']))
                detail.axis('off');rframe=None
        else:
            for rank,r in enumerate(ranking):
                detail.text(.02,.9-rank*.23,'Top {}: ID {}\ncosine={:.4f}'.format(rank+1,r['object_id'],r.get('cosine')),color=palette[rank],transform=detail.transAxes)
            detail.set_title('Outdoor track AABB support, not a GT object mask');detail.axis('off');rframe=None
        ax.view_init(elev=35,azim=-65);ax.set_title('Object-level text retrieval: '+query)
        ax.set_xlabel('world x [m]');ax.set_ylabel('world y [m]');ax.set_zlabel('world z [m]')
        for x in (ap,ae):x.set_aspect('equal');x.grid(alpha=.15);x.set_xlabel('world '+str(axes[0])+' [m]');x.set_ylabel('world '+str(axes[1])+' [m]')
        if ap.get_legend_handles_labels()[0]:ap.legend(fontsize=8)
        ap.set_title('Top-3 support; outdoor view centered on top-1')
        fig.suptitle(scene+' | "'+query+'" | frozen features, no GT, cosine is not presence probability')
        fig.tight_layout();fig.savefig(out/('retrieval_{:02d}.png'.format(index)),dpi=160);plt.close(fig)
        records.append(dict(query=query,rankings=ranking,rgb_frame=rframe,rendered_support_points=[len(p) for p in target_points],figure='retrieval_{:02d}.png'.format(index)))
    result=dict(scene=scene,provenance=provenance,queries=records,text_encoding_with_load_s=text_seconds,
                ranking_all_queries_s=ranking_seconds,quantitative_retrieval_accuracy_measured=False,
                note='No GT ranking or prompt tuning. Outdoor rendering uses track AABBs, not final core IDs. No navigation success inferred.')
    (out/'retrieval.json').write_text(json.dumps(result,indent=2)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--root',type=Path,default=Path('/runs/navigation-v3-20261010'))
    a=p.parse_args();config=json.loads((ROOT/'configs/navigation/free_space_v1.json').read_text());run(a.scene,a.root,config)
