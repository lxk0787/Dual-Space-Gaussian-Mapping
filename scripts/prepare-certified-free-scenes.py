#!/usr/bin/env python3
"""Reuse 18 immutable maps; add three prespecified constructed 3D scenes.

These are mechanism tests, not real outdoor datasets. Source meshes are only
used for synthetic depth generation, task sampling and independent evaluation.
"""
import argparse
import importlib.util
from pathlib import Path
import subprocess
import numpy as np
from gmmapro.navigation.ompl_common import save,sha

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/certified-free-inputs-v1'));a=p.parse_args()
    import open3d as o3d
    scenes=a.root/'scenes';assets=a.root/'assets';scenes.mkdir(parents=True,exist_ok=True);assets.mkdir(exist_ok=True)
    old=Path('/runs/navigation-paper-dense-v3/scenes')
    for source in sorted(old.iterdir()):
        if (source/'tasks.json').exists() and not (scenes/source.name).exists():(scenes/source.name).symlink_to(source.resolve())
    exporter=a.root/'assimp_mesh'
    subprocess.run(['g++','-O2',str(ROOT/'scripts/navigation_assimp_mesh.cpp'),'-lassimp','-o',str(exporter)],check=True)
    spec=importlib.util.spec_from_file_location('prepare',ROOT/'scripts/prepare-ompl-native-benchmark.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    names=['constructed_courtyard','constructed_warehouse','constructed_pillar_grove']
    for name in names:
        if (scenes/name/'manifest.json').exists():continue
        mesh=o3d.geometry.TriangleMesh()
        def box(center,size):
            nonlocal mesh
            m=o3d.geometry.TriangleMesh.create_box(*size);m.translate(np.asarray(center)-np.asarray(size)/2);mesh+=m
        box([5,5,-.1],[10.4,10.4,.2])
        if name=='constructed_warehouse':
            for x,y,l in [(3.,3.5,7.),(6.5,6.5,7.)]:box([x,y,2],[.25,l,4.])
            for x,y in [(1.5,4),(4.6,8.5),(8.5,6)]:box([x,y,1.],[1.,1.8,2.])
            box([5,-.1,2],[10.4,.2,4]);box([5,10.1,2],[10.4,.2,4])
            box([-.1,5,2],[.2,10.4,4]);box([10.1,5,2],[.2,10.4,4])
        elif name=='constructed_courtyard':
            for x,y in [(2,2),(2,8),(8,2),(8,8)]:box([x,y,1.2],[1.6,1.6,2.4])
            box([5,5,.5],[2.4,2.4,1.]);box([5,1.3,.4],[3.5,.45,.8]);box([5,8.7,.4],[3.5,.45,.8])
        else:
            for row,y in enumerate(np.linspace(1.4,8.6,6)):
                for x in np.linspace(1.2,8.2,6)+.45*(row%2):
                    m=o3d.geometry.TriangleMesh.create_cylinder(radius=.24,height=4.,resolution=16,split=1)
                    m.translate([x,y,2.]);mesh+=m
        path=assets/(name+'.ply');o3d.io.write_triangle_mesh(str(path),mesh)
        lines=['[problem]','world = '+path.name]
        for prefix,xyz in [('volume.min',[0,0,0]),('volume.max',[10,10,4]),('start',[.5,.5,1]),('goal',[9.5,9.5,1])]:
            lines.extend(prefix+'.'+axis+' = '+str(value) for axis,value in zip('xyz',xyz))
        (assets/(name+'.cfg')).write_text('\n'.join(lines)+'\n')
        mod.prepare(scenes,name,exporter,views=192,episodes=20,width=160,height=120,source_dir=assets)
    save(a.root/'manifest.json',dict(script_sha256=sha(__file__),prespecified_constructed_scenes=names,
        inherited=str(old),scenes=[p.name for p in sorted(scenes.iterdir())],
        note='Three analytic constructed navigation fixtures; NOT real outdoor reconstructions; no result-based selection.'))


if __name__=='__main__':main()
