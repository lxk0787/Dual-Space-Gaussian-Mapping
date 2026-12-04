#!/usr/bin/env python3
"""Fixed-query qualitative panels; no best-case selection or score changes."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Patch
from gmmapro.outdoor import Kitti360Dataset,Kitti360DatasetConfig,SemanticKittiDataset,SemanticKittiDatasetConfig
from gmmapro.evaluation.semantic_kitti import remap_official
from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,default=Path('/runs/outdoor-static-matched-export-v3-20260922'))
    p.add_argument('--output',type=Path,default=ROOT/'reports/latest/outdoor_static_matched_export_v3')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    frozen=json.loads((ROOT/'reports/latest/outdoor_static_unified_v2/manifests.json').read_text());metadata=[]
    methods=['U18','OVI-adapted','RayFronts','NACLIP-3D','Trident-3D','ConceptFusion','OVO-SLAM']
    for dataset in ['kitti360','semantickitti']:
        source=frozen[dataset];tax={int(k):v for k,v in source['native_taxonomy'].items()}
        color={cid:plt.get_cmap('tab20')(i) for i,cid in enumerate(tax)};color[0]=(.05,.05,.05,1)
        semantic=(lambda x:x) if dataset=='kitti360' else remap_official
        ep=Path('/runs/outdoor-u18-road-odds-20260922')/('full-'+dataset)/'raw_predictions/gmmap_ellipsoids.npz'
        with np.load(ep) as z:ell={k:z[k] for k in ['means','covariances','is_free','component_ids']}
        for ordinal in [0,15,31]:
            frame=source['selected_frames'][ordinal]
            if dataset=='kitti360':
                data=Kitti360Dataset(Kitti360DatasetConfig(Path('/data/datasets/kitti360'),start=frame,end=frame+1,step=1,max_depth_m=80))
            else:
                data=SemanticKittiDataset(SemanticKittiDatasetConfig(Path('/data/datasets/semantic_kitti'),start=frame,end=frame+1,step=1,max_depth_m=80))
            f=next(iter(data));pose=f.world_from_camera;rotation=pose[:3,:3].T
            with np.load(source['query_packets'][ordinal]['path']) as z:packet={k:z[k] for k in z.files}
            gt=semantic(packet['gt_semantic_raw'])
            valid=packet['static_mask']&packet['observed_mask']&np.isin(gt,list(tax))&(packet['ranges_m']<=80)
            selection=np.flatnonzero(valid);selection=selection[np.linspace(0,len(selection)-1,min(8000,len(selection)),dtype=int)] if len(selection) else selection
            local=(packet['query_xyz']-pose[:3,3])@rotation.T
            fig,axes=plt.subplots(3,4,figsize=(18,13),layout='constrained');axes=axes.ravel()
            arrays=[('GT',gt)];records=[]
            for method in methods:
                directory='evaluation-semantic-first-sparse-fp32-ovo' if method=='OVO-SLAM' else 'evaluation-semantic-first'
                path=a.runs/directory/dataset/method/'projected_predictions'/f'{frame:06d}-0.5m.npz'
                if path.exists():
                    with np.load(path) as z:labels=semantic(z['semantic'])
                    arrays.append((method,labels));records.append(record(path))
                else:arrays.append((method,None))
            for ax,(name,labels) in zip(axes,arrays):
                ax.set_title(name)
                if labels is None:ax.text(.5,.5,'NOT AVAILABLE',transform=ax.transAxes,ha='center')
                else:ax.scatter(local[selection,0],local[selection,2],c=[color.get(int(v),color[0]) for v in labels[selection]],s=1,rasterized=True)
            means=(ell['means']-pose[:3,3])@rotation.T
            within=(means[:,2]>0)&(means[:,2]<80)&(np.abs(means[:,0])<45)
            chosen=[]
            for ax,free in zip(axes[8:10],[False,True]):
                idx=np.flatnonzero(within&(ell['is_free']==free));count=len(idx)
                if len(idx)>300:idx=idx[np.linspace(0,len(idx)-1,300,dtype=int)]
                chosen.append(dict(free=free,available=count,shown_component_ids=ell['component_ids'][idx].tolist()))
                for i in idx:
                    cov=rotation@ell['covariances'][i]@rotation.T
                    values,vectors=np.linalg.eigh(cov[np.ix_([0,2],[0,2])]);values=np.maximum(values,0)
                    major=vectors[:,1];angle=np.degrees(np.arctan2(major[1],major[0]))
                    ax.add_patch(Ellipse(means[i,[0,2]],4*np.sqrt(values[1]),4*np.sqrt(values[0]),angle=angle,
                                         facecolor='none',edgecolor='#009e73' if free else '#0072b2',lw=.55,alpha=.55))
                ax.set_title(('Free' if free else 'Occupied')+f' GMM: 2-sigma footprints ({len(idx)}/{count})')
                if count==0:ax.text(.5,.5,'NO COMPONENTS IN VIEW',transform=ax.transAxes,ha='center')
            for ax in axes[:10]:
                ax.set_xlim(-45,45);ax.set_ylim(0,80);ax.set_aspect('equal');ax.grid(alpha=.15)
                ax.set_xlabel('Camera right X (m)');ax.set_ylabel('Camera forward Z (m)')
            for ax in axes[10:]:ax.axis('off')
            axes[10].legend(handles=[Patch(color=color[k],label=v) for k,v in tax.items()]+[Patch(color=color[0],label='unknown / outside vocabulary')],loc='center',fontsize=9,ncol=2)
            axes[11].text(0,.9,'Fixed query ordinal '+str(ordinal)+'/31\nSame static/visible GT points in every panel.\nMax 8000 deterministic displayed points.\nEllipses: projected covariance, not rendered surfaces.\nMax 300 components/type; not occlusion culled.\nAxes are camera X/Z (not image Y).\nNot a causal online map snapshot.',va='top',fontsize=11)
            fig.suptitle(f'{dataset} frame {frame} | final-map query | shared 0.5m export, 5-NN 0.5m')
            out=a.output/f'qualitative_{dataset}_{frame:06d}.png';fig.savefig(out,dpi=130);plt.close(fig)
            metadata.append(dict(dataset=dataset,frame=frame,query_ordinal=ordinal,query=source['query_packets'][ordinal],
                predictions=records,ellipsoid_source=record(ep),ellipse_selection=chosen,image=record(out)))
    (a.output/'qualitative_manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')

if __name__=='__main__':main()
