#!/usr/bin/env python3
"""Object-ID-grounded Gaussian retrieval figures; no GT, no Gaussian re-fitting."""
import argparse,importlib.util,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gmmapro.navigation.visual_geometry import ellipsoid_surface,select_object_geometry
from gmmapro.navigation.retrieval import rank_objects

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('visual',ROOT/'scripts/run-ellipsoid-retrieval.py')
visual=importlib.util.module_from_spec(spec);spec.loader.exec_module(visual)


def render(scene,out,unfiltered_view=False):
    out=out/scene;out.mkdir(parents=True,exist_ok=True)
    task,run=visual.assets.source(scene);old=Path('/runs/navigation-v3-20261010')/scene
    geo=np.load(old/'geometry.npz');origin=geo['origin']
    if task['domain']=='indoor':
        import torch
        from transformers import AutoModel,AutoProcessor
        from gmmapro.evaluation.gmm_compression import load_model,_covariances_from_records
        torch.set_num_threads(4);checkpoint='/checkpoints/huggingface/google/siglip-large-patch16-384'
        net=AutoModel.from_pretrained(checkpoint,local_files_only=True).eval();processor=AutoProcessor.from_pretrained(checkpoint,local_files_only=True)
        queries=['sofa','couch','red sofa','something to sit on']
        prompts=['a photo of a '+q for q in queries]
        with torch.inference_mode():vectors=net.get_text_features(**processor(text=prompts,padding='max_length',truncation=True,return_tensors='pt')).numpy()
        modelpath=run/'serialized_map/lineage_instance_gmm.bin';model=load_model(modelpath)
        means=model.records['mean'].astype(float);cov=_covariances_from_records(model.records);owners=model.records['label']
        bankpath=run/'serialized_map/object_table.npz';bank=np.load(bankpath)
        ranks=[rank_objects(bank['instance_ids'],bank['semantic_embeddings'],v,top_k=3,eligible=np.isin(bank['instance_ids'],owners)) for v in vectors]
        unfiltered=ranks
        geometry_kind='stored incremental instance GMM';poses={i*10:p for i,p in enumerate(geo['trajectory'])};k=np.array([[600,0,599.5],[0,600,339.5],[0,0,1.]])
        images=lambda f:Path('/data/Replica')/scene/'results'/('frame%06d.jpg'%f)
        size=(680,1200);encoder='SigLIP-large-patch16-384';axes=(0,1)
    else:
        from gmmapro.outdoor.object_language_bank import TrackLanguageBank
        from gmmapro.outdoor.language_query import encode_queries
        from gmmapro.outdoor.field_dataset import FieldDatasetAdapter
        bankpath=run/'field_map/field_language_bank.npz';bank=TrackLanguageBank.load(bankpath)
        queries=['car','automobile','black car','a vehicle for transporting people']
        vectors,prompts,encoder=encode_queries(bank.feature_provenance,queries,device='cpu')
        modelpath=run/'field_map/field_query.npz';field=np.load(modelpath)
        means=field['means']-origin;cov=field['covariance'];owners=field['base_ids']
        unfiltered=[bank.query(v,top_k=3) for v in vectors]
        for ranked in unfiltered:
            for r in ranked:
                r['object_id']=int(r['track_id']);r['cosine']=r['score']
        # A navigation target must have published spatial support. Preserve the
        # unconstrained answers too; never quietly substitute a different ID.
        ranks=[rank_objects(field['feature_ids'],field['features'],v,top_k=3,
            eligible=np.isin(field['feature_ids'],owners)) for v in vectors]
        if unfiltered_view:ranks=unfiltered
        assert np.array_equal(np.asarray([r['track_id'] for r in bank.records(stable_only=True)]),field['feature_ids'])
        geometry_kind='occupied parents with stored dominant track ID (not exclusive local support)'
        job=json.loads((Path('/runs/outdoor-field-v1-full-20260929/sensors')/(scene+'-s0.json')).read_text())
        data=FieldDatasetAdapter(job['dataset'],'U18',out,'0',0,sensor_job=job).make_dataset(None)
        poses={f:data._world_from_camera[f] for f in job['selected_frames']};k=data.intrinsics;size=data.image_size
        images=lambda f:visual.sensor_image_path(data,f);axes=(0,2) if scene.startswith('semantickitti') else (0,1)
    types=['category','synonym','visual_attribute','functional_affordance'];rows=[]
    for qi,(query,ranked,kind) in enumerate(zip(queries,ranks,types)):
        target=ranked[0]['object_id'];m,c,indices=select_object_geometry(means,cov,owners,target)
        fig=plt.figure(figsize=(14,11));ax=fig.add_subplot(221,projection='3d');plan=fig.add_subplot(222)
        context=fig.add_subplot(223);rgb=fig.add_subplot(224)
        colors=['#d62728','#e5a900','#008b8b']
        for ri,r in enumerate(ranked):
            mm,cc,ii=select_object_geometry(means,cov,owners,r['object_id'],limit=160)
            for center,shape in zip(mm,cc):
                surface=ellipsoid_surface(center,shape)
                ax.plot_wireframe(surface[:,:,0],surface[:,:,1],surface[:,:,2],rstride=2,cstride=3,color=colors[ri],alpha=.4 if ri==0 else .12,linewidth=.45)
                visual.ellipse(plan,center,shape,colors[ri],axes,alpha=.6 if ri==0 else .2)
            plan.plot([],[],color=colors[ri],label='ID {} cosine {:.3f}; {} components'.format(r['object_id'],r['cosine'],int(np.sum(owners==r['object_id']))))
        if len(m):
            extent=2*np.sqrt(np.diagonal(c,axis1=1,axis2=2));lo=(m-extent).min(0);hi=(m+extent).max(0)
            center=(lo+hi)/2;half=np.maximum((hi-lo)/2,.3)*1.15
            ax.set_xlim(center[0]-half[0],center[0]+half[0]);ax.set_ylim(center[1]-half[1],center[1]+half[1]);ax.set_zlim(center[2]-half[2],center[2]+half[2]);ax.set_box_aspect(2*half)
            plan.set_xlim(lo[axes[0]]-.3,hi[axes[0]]+.3);plan.set_ylim(lo[axes[1]]-.3,hi[axes[1]]+.3)
        ax.set_title('Stored 3D ellipsoids; top-1 in red (2 sigma)');ax.view_init(elev=24,azim=-55)
        plan.set_title('Object-ID grounded ellipse projections');plan.legend(fontsize=7);plan.set_aspect('equal')
        # Reuse the immutable navigation geometry; it can be remote from a global query.
        for component,color in [('occupied','#227ca4'),('free','#999999')]:
            mm,cc=geo[component+'_means'],geo[component+'_covariances'];step=max(1,len(mm)//450)
            for center,shape in zip(mm[::step],cc[::step]):visual.ellipse(context,center,shape,color,axes,alpha=.25)
        context.autoscale_view();context.set_aspect('equal');context.set_title('Native occupied blue / free gray\nlocal navigation context, not object ownership')
        frame=None;best=None
        for f,pose in poses.items():
            camera=(m+origin-pose[:3,3])@pose[:3,:3]
            if not len(camera):continue
            uv=camera@k.T;z=uv[:,2];pix=uv[:,:2]/np.maximum(z[:,None],1e-8)
            ok=(z>.2)&(pix[:,0]>=0)&(pix[:,0]<size[1])&(pix[:,1]>=0)&(pix[:,1]<size[0])
            score=int(ok.sum())
            if score and (best is None or score>best[0]):best=(score,f,pose)
        if best is not None:
            from PIL import Image
            frame=best[1];rgb.imshow(Image.open(images(frame)))
            for center,shape in zip(m,c):
                # Ellipsoid wire curves, not a claimed segmentation or visibility mask.
                surface=ellipsoid_surface(center+origin,shape)
                for curve in list(surface[::3])+list(surface[:,::5].transpose(1,0,2)):
                    camera=(curve-best[2][:3,3])@best[2][:3,:3];uv=camera@k.T
                    valid=(uv[:,2]>.2);pix=uv[:,:2]/np.maximum(uv[:,2,None],1e-8);pix[~valid]=np.nan
                    rgb.plot(pix[:,0],pix[:,1],color=colors[0],alpha=.45,lw=.55)
            rgb.set_xlim(0,size[1]);rgb.set_ylim(size[0],0)
            rgb.set_title('Predicted ellipsoid projection; frame {}\nNo occlusion test; not a mask'.format(frame))
        else:rgb.text(.1,.5,'No visible stored support for top-1');rgb.set_title('Explicit retrieval support failure')
        rgb.axis('off');ax.set_xlabel('world x [m]');ax.set_ylabel('world y [m]');ax.set_zlabel('world z [m]')
        for a in (plan,context):a.set_xlabel('world axis {} [m]'.format(axes[0]));a.set_ylabel('world axis {} [m]'.format(axes[1]))
        condition='unfiltered semantic candidates' if unfiltered_view and task['domain']!='indoor' else 'spatially grounded candidates'
        fig.suptitle('{} | {}: "{}" | {}\n{}'.format(scene,kind,query,condition,geometry_kind),fontsize=12)
        fig.tight_layout();name='ellipsoid_query_%02d.png'%qi;fig.savefig(out/name,dpi=135);plt.close(fig)
        rows.append(dict(type=kind,query=query,ranking=ranked,unfiltered_ranking=unfiltered[qi],target_component_rows=indices.tolist(),target_component_count=int(np.sum(owners==target)),rgb_frame=frame,figure=name))
    result=dict(scene=scene,queries=rows,geometry_kind=geometry_kind,geometry=visual.assets.record(modelpath),language=visual.assets.record(bankpath),
        encoder=encoder,prompts=prompts,sigma=2.,render_limit=240,ground_truth_used=False,accuracy_measured=False,unfiltered_view=unfiltered_view,
        eligibility='stored instance GMM ID indoors; stored dominant occupied-parent ID outdoors. Unfiltered outdoor top-3 retained; sparse/non-dominant support is not claimed absent.',
        note='Attribute/affordance are exploratory cosine queries, not verified grounded reasoning. No shape refitting or AABB ownership.')
    (out/'retrieval.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--out',type=Path,default=Path('/runs/retrieval-ellipsoids-20261013'))
    p.add_argument('--unfiltered',action='store_true',help='Keep unsupported outdoor semantic hits visible as failures.')
    a=p.parse_args();render(a.scene,a.out,a.unfiltered)
