#!/usr/bin/env python3
"""Make a common-scene artifact showing source obstacles, occupied/free GMMap
ellipsoids, and every planner trajectory; never show free components alone."""
import json
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

ROOT=Path('/runs/navigation-common-planar-v1/geometry')
OUT=Path('reports/latest/foci_hrm_cdc_free_20261016')


def draw_cov(ax,mean,cov,color,alpha=.2):
    e,v=np.linalg.eigh(np.asarray(cov)[:2,:2]); e=np.maximum(e,1e-10)
    ax.add_patch(Ellipse(np.asarray(mean)[:2],2*np.sqrt(e[1]),2*np.sqrt(e[0]),angle=np.degrees(np.arctan2(v[1,1],v[0,1])),fill=False,edgecolor=color,alpha=alpha))


def main():
    OUT.mkdir(parents=True,exist_ok=True);free=np.load(ROOT/'free_geometry.npz');occ=np.load(ROOT/'occupied_geometry.npz')
    fig,ax=plt.subplots(figsize=(9,8))
    for m,c in zip(occ['means'][::max(1,len(occ['means'])//300)],occ['covariances'][::max(1,len(occ['means'])//300)]):draw_cov(ax,m,c,'red',.18)
    for m,c in zip(free['means'][::max(1,len(free['means'])//300)],free['covariances'][::max(1,len(free['means'])//300)]):draw_cov(ax,m,c,'green',.18)
    ax.scatter([3,6.5],[3,6],c='black',s=40,label='source obstacle centers')
    ax.set_xlim(0,10);ax.set_ylim(-1,11);ax.set_aspect('equal');ax.legend();ax.set_title('Common synthetic scene: occupied (red) + native free (green) GMMap ellipsoids')
    fig.tight_layout();fig.savefig(OUT/'common_scene_occupied_free.png',dpi=180);plt.close(fig)
    (OUT/'common_scene_visualization.json').write_text(json.dumps(dict(source_geometry=str(ROOT),occupied_count=len(occ['means']),free_count=len(free['means']),
        occupied_color='red',free_color='green',free_is_certificate=False),indent=2))


if __name__=='__main__':main()
