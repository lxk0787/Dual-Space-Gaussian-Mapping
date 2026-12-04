#!/usr/bin/env python3
"""Render independent same-GPU timing and physical/model-gap evidence."""
import json,runpy
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Ellipse,Polygon,Rectangle
from gmmapro.navigation.ompl_common import save,sha
from gmmapro.navigation.ground_splat_free import ground_slice

REPO=Path(__file__).resolve().parents[1];OUT=REPO/'reports/latest/navigation_ground_complex_20261028'
read=lambda p:json.loads(Path(p).read_text())

def main():
    code=runpy.run_path(str(REPO/'scripts/report-ground-splat.py'));timing=read(OUT/'timing_crossover.json');witnesses=read(OUT/'collision_witnesses.json')['rows']
    with code['PdfPages'](OUT/'mechanism_audit.pdf') as pdf:
        fig,axes=plt.subplots(2,2,figsize=(19,12));keys=['times_astar','times_collision_set','times_polytope','times_opt'];names=['seed','collision set','polytope','QP'];colors=['#749ac3','#deac68','#72b79d','#ad8fc2']
        for ax,s in zip(axes.flat,timing['scenes']):
            rows=[r for r in timing['scene_wise'] if r['scene']==s];bottom=np.zeros(len(rows))
            for key,name,color in zip(keys,names,colors):
                value=np.array([r['phases'][key] for r in rows]);ax.bar(np.arange(len(rows)),value,bottom=bottom,label=name,color=color);bottom+=value
            residual=np.maximum(0,np.array([r['query_mean_s'] for r in rows])-bottom);ax.bar(np.arange(len(rows)),residual,bottom=bottom,label='conversion / wrapper',color='#c4c4c4')
            ax.set_xticks(np.arange(len(rows)),[r['method'].replace('splat_ground','Splat').replace('_free_corridor',' + corridor').replace('_free',' + free') for r in rows],rotation=15);ax.set_ylabel('Measured mean seconds');ax.set_title(s);ax.legend(fontsize=7)
        fig.suptitle('Same GPU, sequential Latin-cycle timing | four predeclared development scenes\n72 timed queries + equal warmup; this control does not replace full 30-scene metrics',fontsize=16);fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(OUT/'same_gpu_phase_breakdown.png',dpi=170);pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(1,len(witnesses),figsize=(20,7));axes=np.atleast_1d(axes)
        for ax,row in zip(axes,witnesses):
            inp=Path('/runs/navigation-ground-field-v1/inputs')/row['scene'];packet=read(inp/'tasks.json');meta=read(inp/'geometry.json')
            for obj in meta['parts']:
                xy=np.array(obj['center'][:2]);size=np.array(obj['size'][:2])
                if obj.get('shape')=='cylinder':
                    angles=np.arange(32)*2*np.pi/32;vertices=xy+obj['radius']*np.c_[np.cos(angles),np.sin(angles)]
                    ax.add_patch(Polygon(vertices,facecolor='#879eac',edgecolor='#536878',alpha=.75))
                else:ax.add_patch(Rectangle(xy-size/2,*size,facecolor='#b7c1c8',edgecolor='#6e7b85',alpha=.75))
            ax.set_aspect('equal');ax.set_xlabel('x / m');ax.set_ylabel('y / m');ax.grid(alpha=.15)
            center=np.array(row['sampled_center']);occ=np.load(inp/'occupied_geometry.npz');ids=np.flatnonzero(np.linalg.norm(occ['means'][:,:2]-center[:2],axis=1)<.8)
            for i in ids[:100]:
                sliced=ground_slice(occ['means'][i],occ['covariances'][i],center[2],sigma=2.)
                if sliced is None:continue
                c,q=sliced;w,v=np.linalg.eigh(q)
                if w[0]<=0:continue
                angle=np.degrees(np.arctan2(v[1,1],v[0,1]));ax.add_patch(Ellipse(c,2*np.sqrt(w[1]),2*np.sqrt(w[0]),angle=angle,fill=False,edgecolor='seagreen',linewidth=.8,alpha=.65))
            ax.add_patch(Circle(center[:2],.23,facecolor='darkorange',edgecolor='darkorange',alpha=.25));ax.scatter(*center[:2],c='darkorange',s=22)
            ax.set_xlim(center[0]-.42,center[0]+.42);ax.set_ylim(center[1]-.42,center[1]+.42)
            ax.set_title(row['scene']+'\n'+row['method']+f"\nactual surface penetration {row['sampled_penetration_m']*1000:.2f} mm",fontsize=10)
        fig.suptitle('Original solid (gray) vs occupied 2-sigma slices (green) vs sphere (orange)\nAll three complete curves pass the Gaussian model certificate but collide with the physical mesh; slices are illustrative',fontsize=14);fig.tight_layout(rect=[0,0,1,.90]);fig.savefig(OUT/'gaussian_physical_gap.png',dpi=180);pdf.savefig(fig);plt.close(fig)
    save(OUT/'mechanism_audit_manifest.json',dict(script_sha256=sha(__file__),timing_sha256=sha(OUT/'timing_crossover.json'),collision_sha256=sha(OUT/'collision_witnesses.json'),pdf_sha256=sha(OUT/'mechanism_audit.pdf')))

if __name__=='__main__':main()
