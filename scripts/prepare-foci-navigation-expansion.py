#!/usr/bin/env python3
"""Add official Replica assets and a disclosed FOCI GSplat geometry proxy.

Not original dataset navigation scores: common synthetic observations/tasks.
No scene selection based on planner results. No downloads.
"""
import importlib.util
import json
from pathlib import Path
import subprocess
import numpy as np
from gmmapro.navigation.ompl_common import AXES, distance, ray_scene, save, sha

ROOT = Path(__file__).resolve().parents[1]
OUT = Path('/runs/foci-gmmap-inputs-v1')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def main():
    import open3d as o3d
    assets, scenes = OUT/'assets', OUT/'scenes'
    assets.mkdir(parents=True, exist_ok=True); scenes.mkdir(exist_ok=True)
    old = Path('/runs/certified-free-inputs-v1/scenes')
    for p in sorted(old.iterdir()):
        if (p/'manifest.json').exists() and not (scenes/p.name).exists():
            (scenes/p.name).symlink_to(p.resolve())
    exporter = Path('/runs/certified-free-inputs-v1/assimp_mesh')
    original = ROOT/'scripts/prepare-ompl-native-benchmark.py'
    module = load('native_prepare', original)
    # New scenes only: a deterministic camera indexing collision can select
    # its own origin. Retain all frames, choose the next distinct target.
    source = original.read_text()
    source = source.replace('target=pool[(i*353+711)%len(pool)]',
        'target=pool[(i*353+711)%len(pool)]\n        if np.linalg.norm(target-origin)<1e-10:\n            target=pool[((i*353+711)+1)%len(pool)]')
    exec(compile(source,str(original)+'[distinct-camera-target]','exec'),module.__dict__)
    prepare = module.prepare
    names = ['Replica_'+s for s in ['office0','office1','office2','office3','office4','room0','room1','room2']]+['FOCI_Stonehenge_proxy']
    for name in names:
        if (scenes/name/'manifest.json').exists():
            continue
        if name.startswith('Replica_'):
            src = Path('/data/Replica')/(name[8:]+'_mesh.ply')
            asset = assets/(name+'.ply')
            if not asset.exists(): asset.symlink_to(src)
            origin = dict(dataset='Replica official scene mesh (existing local copy)', source=str(src),
                          source_sha256=sha(src), proxy=False,
                          official_url='https://github.com/facebookresearch/Replica-Dataset')
        else:
            src = Path('/data/external/navigation_benchmarks/stonehenge/foci_official.ply')
            assert sha(src)=='b81e2505eecc6f84977f54af0b08010a0bf2d73077ed6f97eccc2a235fe28ce7', 'FOCI LFS asset mismatch'
            asset = assets/(name+'.ply')
            if not asset.exists():
                ply = load('foci_ply', Path('/data/external/navigation_references/foci/foci/utils/ply.py'))
                means, covs, _, _ = ply.extract_splat_data(str(src))
                # Entire official asset, no component subsampling. 2sigma
                # tessellation is a synthetic reference, NOT a true mesh.
                unit = o3d.geometry.TriangleMesh.create_sphere(resolution=4)
                u, faces = np.asarray(unit.vertices), np.asarray(unit.triangles)
                # Extremely flat splats can give tiny negative eigenvalues
                # after covariance reconstruction. Use original positive
                # scale/rotation factors, never prune or inflate components.
                from plyfile import PlyData
                from numpy.lib.recfunctions import structured_to_unstructured
                from scipy.spatial.transform import Rotation
                data = PlyData.read(str(src))['vertex']
                scales = np.exp(structured_to_unstructured(data[['scale_0','scale_1','scale_2']]).astype(float))
                quat = structured_to_unstructured(data[['rot_1','rot_2','rot_3','rot_0']]).astype(float)
                factor = Rotation.from_quat(quat).as_matrix()*scales[:,None,:]
                points = np.einsum('nj,kij->kni',u,2*factor)+means[:,None,:]
                assert np.isfinite(points).all()
                indices = (faces[None]+np.arange(len(means))[:,None,None]*len(u)).reshape(-1,3)
                mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(points.reshape(-1,3)),o3d.utility.Vector3iVector(indices))
                o3d.io.write_triangle_mesh(str(asset),mesh)
            origin = dict(dataset='FOCI official Stonehenge Gaussian asset', source=str(src), source_sha256=sha(src),
                          proxy=True, official_url='https://github.com/leggedrobotics/foci',
                          warning='2sigma resolution4 tessellation of ALL original splats; no independent real-world GT mesh. Separate diagnostic cohort.')
        # Replica PLY polygons are not reliably triangulated by Open3D. Use
        # the same full Assimp importer as integration, never partial meshes.
        raw = assets/(name+'_triangles.bin')
        subprocess.run([str(exporter),str(asset),str(raw)],check=True)
        tri = np.fromfile(raw,np.float32).reshape(-1,3,3).astype(float)
        vertices = tri.reshape(-1,3)
        lo, hi = vertices.min(0), vertices.max(0)
        scale = 10./max(hi-lo)
        rng = np.random.default_rng(20261023)
        pool = rng.uniform(AXES, (hi-lo)*scale-AXES, (12000,3))
        pool = pool[distance(ray_scene((tri-lo)*scale/AXES), pool/AXES)>1.5]
        if len(pool)<100: raise RuntimeError('Insufficient endpoints: '+name)
        start = pool[0]/scale+lo
        goal = pool[np.argmax(np.linalg.norm(pool-pool[0],axis=1))]/scale+lo
        lines = ['[problem]','world = '+asset.name]
        for key, values in [('volume.min',lo),('volume.max',hi),('start',start),('goal',goal)]:
            lines += [key+'.'+a+' = '+str(x) for a,x in zip('xyz',values)]
        (assets/(name+'.cfg')).write_text('\n'.join(lines)+'\n')
        save(assets/(name+'_source.json'),origin)
        prepare(scenes,name,exporter,views=192,episodes=20,width=160,height=120,source_dir=assets)
        save(scenes/name/'asset_provenance.json',origin)
        del vertices, tri
    save(OUT/'manifest.json',dict(new_scenes=names,existing_scenes=[p.name for p in old.iterdir()],
        script_sha256=sha(__file__),cohorts=['OMPL-derived stress tests','Replica real-scene mesh','constructed fixtures','FOCI GSplat proxy diagnostic']))


if __name__=='__main__':main()
