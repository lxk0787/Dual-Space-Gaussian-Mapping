#!/usr/bin/env python3
"""GT-free audit of native tangent coverage lost by an even short-axis grid."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from gmmapro.outdoor.surface_sampling import centered_tangent_offsets
from gmmapro.outdoor.findanything_gt_input import record


def legacy_offsets(radii,spacing=.5,budget=25):
    counts=np.minimum(int(np.sqrt(budget)),np.maximum(1,np.ceil(2*radii/spacing).astype(int)+1))
    coords=[np.zeros(1) if n==1 else np.linspace(-r,r,int(n)) for r,n in zip(radii,counts)]
    u,v=np.meshgrid(*coords,indexing='ij');p=np.stack((u.ravel(),v.ravel()),axis=1)
    normalized=np.divide(p,radii,out=np.zeros_like(p),where=radii>1e-12)
    p=p[np.sum(normalized*normalized,axis=1)<=1+1e-12]
    if not np.any(np.all(np.isclose(p,0),axis=1)):p=np.concatenate((np.zeros((1,2)),p))
    return p


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    rows=[];fig,axs=plt.subplots(2,5,figsize=(18,6))
    for column,key in enumerate(('kitti360','semantickitti','Downtown','Gascola','SeasonalForestAutumn')):
        source=Path('/runs/outdoor-common-environments-v1')/f'full-U7-{key}/raw_predictions/gmmap_ellipsoids.npz'
        with np.load(source) as z:
            mask=(~z['is_free'].astype(bool))&(z['semantic_labels']>0)
            ids=z['component_ids'][mask];values=np.maximum(np.linalg.eigvalsh(z['covariances'][mask]),0)
        radii=2*np.sqrt(values[:,::-1][:,:2]);counts=np.minimum(5,np.maximum(1,np.ceil(2*radii/.5).astype(int)+1))
        # With short count=2 every inside point has long coordinate zero.
        lost=(counts[:,1]==2)&(radii[:,0]>.25)
        eligible=np.flatnonzero(lost)
        row=dict(scene=key,source=record(source),gt_read=False,labeled_occupied_parents=len(ids),
            long_axis_erased_parents=int(lost.sum()),fraction=float(lost.mean()) if len(ids) else None,
            selection='median stable-ID rank among affected labeled occupied parents, not GT or metric-selected')
        rows.append(row)
        if not len(eligible):continue
        index=eligible[len(eligible)//2];rad=radii[index]
        old=legacy_offsets(rad);new=centered_tangent_offsets(rad,.5,25)
        row.update(example_component_id=int(ids[index]),radii=rad.tolist(),old_samples=len(old),new_samples=len(new))
        for ax,points,label in ((axs[0,column],old,'legacy'),(axs[1,column],new,'centered')):
            ax.add_patch(Ellipse((0,0),2*rad[0],2*rad[1],fill=False,color='black'))
            ax.scatter(points[:,0],points[:,1],s=18,c='tab:orange' if label=='legacy' else 'tab:blue')
            ax.set(xlim=(-1.1*rad[0],1.1*rad[0]),ylim=(-1.2*rad[1],1.2*rad[1]),
                   title=key+' / '+label+f' ({len(points)} points)',xlabel='Major tangent (m)',ylabel='Minor tangent (m)')
            ax.grid(alpha=.2)
    fig.suptitle('Same native ellipse and max25 budget; independently scaled axes for legibility, not GT accuracy')
    fig.tight_layout();fig.savefig(a.output/'tangent-grid-failure.png',dpi=160);plt.close(fig)
    result=dict(rows=rows,spacing_m=.5,per_mode_budget=25,changes_geometry=False,
                limitation='Sampling coverage diagnostic, not actual sensor surface accuracy or proof of semantic gain')
    (a.output/'sampling_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
