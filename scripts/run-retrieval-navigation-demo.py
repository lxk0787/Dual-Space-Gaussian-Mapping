#!/usr/bin/env python3
"""Qualitative text -> object -> standoff-goal demonstration, no GT selection."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gmmapro.navigation.ellipsoid_planner import DualSpace,DualCertificateGraph
from gmmapro.navigation.object_goal import approach_object


def run(root):
    config=json.loads(Path('configs/navigation/free_space_v1.json').read_text());rows=[]
    spec=importlib.util.spec_from_file_location('visual',Path('scripts/run-ellipsoid-retrieval.py'))
    visual=importlib.util.module_from_spec(spec);spec.loader.exec_module(visual)
    for scene in config['scenes']:
        folder=root/scene;geo=np.load(folder/'geometry.npz');retrieval=json.loads((folder/'retrieval.json').read_text())
        space=DualSpace(geo['occupied_means'],geo['occupied_covariances']*config['occupied_sigma']**2,
              geo['free_means'],geo['free_covariances']*config['free_sigma']**2,np.diag(np.array(config['robot_semiaxes_m'])**2))
        positions=geo['trajectory'][:,:3,3];supported=space.contains_free(positions);indices=np.flatnonzero(supported)
        if not len(indices):
            for q in retrieval['queries']:rows.append(dict(scene=scene,query=q['query'],success=False,reason='no_supported_camera_start'))
            continue
        start=positions[indices[0]];planner=DualCertificateGraph(space,config['roadmap_neighbors'],config['roadmap_nodes'])
        if scene in ('office0','room0'):
            from plyfile import PlyData
            source=Path(json.loads((folder/'assets.json').read_text())['original_run'])
            p=json.loads((source/'postprocessed/postprocess.json').read_text())['surface'];v=PlyData.read(p)['vertex']
            stride=max(1,len(v)//60000);points=np.column_stack([v[k][::stride] for k in ('x','y','z')]);labels=np.array(v['label'])[::stride]
        else:points=geo['occupied_means'];labels=None
        axes=(0,2) if scene.startswith('semantickitti') else (0,1)
        for index,q in enumerate(retrieval['queries']):
            top=q['rankings'][0]
            if labels is not None:target=points[labels==top['object_id']]
            else:
                low=np.array(top['aabb_min'])-geo['origin'];high=np.array(top['aabb_max'])-geo['origin']
                target=points[np.all((points>=low)&(points<=high),axis=1)]
            result=approach_object(planner,start,target)
            result.update(scene=scene,query=q['query'],object_id=top['object_id'],start_pose_index=int(indices[0]),
                start_selection='first collision-checked supported camera position, qualitative demo only',
                semantic_correctness_evaluated=False)
            rows.append(result)
            fig,ax=plt.subplots(figsize=(10,8))
            for kind,color in [('occupied','#7b7b7b'),('free','#6bb7bc')]:
                m,cv=geo[kind+'_means'],geo[kind+'_covariances'];step=max(1,len(m)//700)
                for c,s in zip(m[::step],cv[::step]):visual.ellipse(ax,c,s,color,axes,alpha=.16)
            if len(target):ax.scatter(target[:,axes[0]],target[:,axes[1]],s=4,c='#e63946',label='retrieved object support')
            ax.scatter(start[axes[0]],start[axes[1]],c='black',marker='o',s=65,label='supported camera start')
            if result['success']:
                path=np.array(result['path']);ax.plot(path[:,axes[0]],path[:,axes[1]],c='#004e98',lw=3,label='continuous checked path')
                ax.scatter(*path[-1,list(axes)],c='#004e98',marker='*',s=130,label='standoff goal (not object centroid)')
            ax.autoscale_view();ax.set_aspect('equal');ax.legend(fontsize=8)
            ax.set_title(scene+' | '+q['query']+' | '+('path found' if result['success'] else result['reason']))
            ax.set_xlabel('world axis '+str(axes[0])+' [m]');ax.set_ylabel('world axis '+str(axes[1])+' [m]')
            fig.tight_layout();fig.savefig(folder/('object_goal_{:02d}.png'.format(index)),dpi=160);plt.close(fig)
    (root/'retrieval_navigation_demo.json').write_text(json.dumps(rows,indent=2)+'\n')
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/navigation-v3-20261010'))
    run(p.parse_args().root)
