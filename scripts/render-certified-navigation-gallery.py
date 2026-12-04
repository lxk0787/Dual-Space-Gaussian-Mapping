#!/usr/bin/env python3
"""Regenerate scene-readable views from frozen audited results; no planning."""
import argparse
import html
import json
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from gmmapro.navigation.ompl_common import sha, save, AXES
from gmmapro.navigation.scene_visualization import camera, project, render, cutaway, ellipsoid_mesh, rings

LABELS = dict(splat='Splat-Nav', sfc1='SFC-1', sfc2='SFC-2', sfc3='SFC-3', sfc4='SFC-4',
              rrtstar='RRT* + ellipsoid kernel (5 s)', nerfnav_gmm='NeRF-Nav-on-GMM [diagnostic]',
              native_free_seed='Native-free seed', native_free_constraints='Native-free hard corridor',
              foci_common='FOCI common-task adapter', foci_free_seed='FOCI + certified-free seed',
              foci_free_field='FOCI + differentiable free support')


def panel(ax, image, title):
    ax.imshow(image); ax.set_title(title, fontsize=11); ax.axis('off')


def lines(ax, curves, cam, color, alpha=.6, width=.6):
    uv = project(curves, cam)
    ax.add_collection(LineCollection(uv, colors=color, linewidths=width, alpha=alpha))


def one_scene(name, report, out, manifest, cfg):
    source = Path(cfg['input_root'])/name
    dest = out/name; dest.mkdir(parents=True, exist_ok=True)
    mesh = np.load(source/'mesh.npz')['triangles']
    task = json.loads((source/'tasks.json').read_text())
    lo, hi = np.array(task['bounds']['lo']), np.array(task['bounds']['hi'])
    center, span = (lo+hi)/2, float(np.max(hi-lo))
    cam = camera(center+span*np.array([.85, -1.15, 1.15]), center)
    zcut = float(lo[2]+.72*(hi[2]-lo[2]))
    clipped = cutaway(mesh, zcut)
    original = render(mesh, cam); section = render(clipped, cam)
    occ, free = np.load(source/'occupied_geometry.npz'), np.load(source/'free_geometry.npz')
    ell = ellipsoid_mesh(occ['means'], occ['covariances'], 2.)
    occ_image = render(ell, cam, (.84, .59, .34))
    occ_cut = render(cutaway(ell, zcut), cam, (.84, .59, .34))
    # Fixed sensor frame zero, selected independently of planner results.
    obs = np.load(source/'observations.npz'); pose = obs['poses'][0]
    # Original observations use fx=width/2; increase image resolution only.
    sensor = dict(eye=pose[:3, 3], rotation=pose[:3, :3], width=640, height=480, focal=320.)
    first_person = render(mesh, sensor)
    rgb_path = Path('/data/Replica')/name[len('Replica_'):]/'results/frame000000.jpg'
    dataset_rgb = plt.imread(rgb_path) if name.startswith('Replica_') and rgb_path.exists() else None
    inputs = {k: sha(source/k) for k in ['mesh.npz', 'tasks.json', 'occupied_geometry.npz',
                                       'free_geometry.npz', 'observations.npz', 'manifest.json']}
    fig, axes = plt.subplots(2, 3, figsize=(18, 9.5))
    titles = ['Original geometry | synthetic shaded render',
              f'Original geometry | CUTAWAY z <= {zcut:.3f}',
              ('Dataset RGB frame 000000 | reference view, NOT planning camera' if dataset_rgb is not None else
               'Observation camera #0 | synthetic render, NOT real RGB'),
              f'Occupied 2-sigma | ALL {len(occ["means"])} components',
              'Occupied 2-sigma | SAME cutaway / camera',
              f'Free 1-sigma rings | ALL {len(free["means"])} | X-RAY overlay']
    for ax, im, title in zip(axes.flat, [original, section, dataset_rgb if dataset_rgb is not None else first_person, occ_image, occ_cut, section], titles):
        panel(ax, im, title)
    lines(axes[1, 2], rings(free['means'], free['covariances']), cam, '#168980', .12, .35)
    fig.suptitle(name+' | Geometry colors are illustrative, NOT RGB or semantic labels', fontsize=16)
    fig.text(.5, .01, 'Cutaway affects pictures ONLY. Full maps and all collision/evaluation results are unchanged. Units: normalized, NOT meters.', ha='center')
    fig.tight_layout(rect=[0, .03, 1, .95]); fig.subplots_adjust(hspace=.18)
    fig.savefig(dest/'scene.png', dpi=130); plt.close(fig)
    for n, im in [('original', original), ('cutaway', section), ('sensor_000', first_person), ('occupied', occ_image)]:
        plt.imsave(dest/(n+'.png'), im)
    if dataset_rgb is not None:plt.imsave(dest/'dataset_rgb_000000.png',dataset_rgb)
    methods = [(m,label) for m,label in LABELS.items() if m in manifest[name]]
    nrows = int(np.ceil(len(methods)/3))
    fig, axes = plt.subplots(nrows, 3, figsize=(18, 4.7*nrows), squeeze=False)
    result_refs = {}; summaries = {}
    for ax, (method, label) in zip(axes.flat, methods):
        ref = next(x for x in manifest[name][method] if x['manifest']['seed'] == 0)
        path = Path(ref['path']); assert sha(path) == ref['sha256'], str(path)
        data = json.loads(path.read_text()); rows = data['rows']
        assert data['complete'] and len(rows) == cfg['limit']
        for k, h in data['contract']['input_hashes'].items():
            assert sha(source/k) == h, (name, method, k)
        rows = sorted(rows, key=lambda r: r['task'])
        panel(ax, section, label+f' | seed 0: {sum(r["success"] for r in rows)}/{len(rows)} valid')
        for r in rows:
            if r['samples'] is not None:
                p = project(np.array(r['samples'])[:, :3], cam)
                ax.plot(p[:, 0], p[:, 1], color='#168249' if r['success'] else '#d82f45',
                        alpha=.6 if r['success'] else .4, lw=1.)
        first = rows[0]
        if first['samples'] is not None:
            p = np.array(first['samples'])[:, :3]; uv = project(p, cam)
            ax.plot(uv[:, 0], uv[:, 1], color='#203bd9', lw=2., alpha=.9)
            robots = p[np.linspace(0, len(p)-1, 5, dtype=int)]
        else:
            robots = np.array([task['seeds']['0'][0]['start'][:3]])
        lines(ax, rings(robots, np.tile(np.diag(AXES**2), (len(robots), 1, 1))), cam, '#203bd9', .9, .6)
        for key, marker, color in [('start', 'o', '#ef9b14'), ('goal', '*', '#a323cd')]:
            uv = project(np.array([task['seeds']['0'][0][key][:3]]), cam)[0]
            ax.scatter(*uv, c=color, marker=marker, s=60, edgecolors='white', linewidths=.5)
        reason = first['validation'].get('reason', '')
        ax.text(.01, .02, f'Task 0: {"VALID" if first["success"] else "FAIL"} / {reason}',
                transform=ax.transAxes, fontsize=9, bbox=dict(facecolor='white', alpha=.85, edgecolor='none'))
        summaries[method] = dict(valid=sum(r['success'] for r in rows), total=len(rows), task0_success=first['success'])
        result_refs[method] = dict(path=str(path), sha256=ref['sha256'])
    fig.suptitle(name+' | Identical camera + original scene cutaway | Paths shown through walls (X-RAY)', fontsize=15)
    fig.text(.5, .01, 'Green: valid paths | red: rejected paths | blue: fixed task 0 (NOT a success label) + robot ellipsoids | orange start / purple goal', ha='center')
    fig.tight_layout(rect=[0, .03, 1, .96]); fig.subplots_adjust(hspace=.18)
    fig.savefig(dest/'methods.png', dpi=130)
    for ax in list(axes.flat)[len(methods):]:ax.axis('off')
    for ax in list(axes.flat)[:len(methods)]:
        ax.images[0].set_data(occ_cut)
    fig.suptitle(name+' | SAME paths + camera | Occupied 2-sigma cutaway | X-RAY overlays', fontsize=15)
    fig.savefig(dest/'methods_ellipsoids.png', dpi=130); plt.close(fig)
    meta = dict(scene=name, real_rgb_available=False, appearance='synthetic normal-shaded geometry, no recovered texture',
                dataset_rgb_reference=dict(path=str(rgb_path),sha256=sha(rgb_path),frame=0,
                    note='Replica benchmark RGB reference, not planning camera, not asserted to be a recorded real photograph') if dataset_rgb is not None else None,
                source=json.loads((source/'manifest.json').read_text())['source'],
                input_hashes=inputs, results=result_refs, seed=0, displayed_tasks=list(range(cfg['limit'])),
                camera={k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in cam.items()},
                cutaway_z=zcut, cutaway_display_only=True, paths_xray=True, sensor_view=0,
                occupied_sigma=2., free_display_sigma=1., no_component_subsampling=True,
                tessellation_sphere_resolution=8, methods=summaries,
                output_hashes={p.name: sha(p) for p in sorted(dest.glob('*.png'))})
    save(dest/'manifest.json', meta)
    print(name+' rendered and source hashes verified', flush=True)
    return meta


def main():
    p = argparse.ArgumentParser(); p.add_argument('--report', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--scenes')
    p.add_argument('--reuse-gallery',type=Path,help='Reuse only hash-verified, identical scene/result images')
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((a.report/'config.resolved.json').read_text())
    manifest = json.loads((a.report/'manifest.json').read_text())
    names = a.scenes.split(',') if a.scenes else cfg['scenes']
    stats = [(reuse_scene(n,a.reuse_gallery,a.out,manifest,cfg) if a.reuse_gallery else
              one_scene(n, a.report, a.out, manifest, cfg)) for n in names]
    save(a.out/'manifest.json', dict(script_sha256=sha(__file__),
        renderer_sha256=sha(Path(__file__).resolve().parents[1]/'src/gmmapro/navigation/scene_visualization.py'),
        report_manifest_sha256=sha(a.report/'manifest.json'), scenes=stats,
        reused_gallery_manifest_sha256=sha(a.reuse_gallery/'manifest.json') if a.reuse_gallery else None,
        note='Visualization-only; frozen maps, paths, metrics unchanged. No GPU or replanning.'))
    header = ('# 可辨认场景与同视角路径画廊\n\n'
              '本页是已有冻结实验的可视化补充，**没有重跑规划或改变指标**。\n\n'
              '原场景几何图为三角网格光照渲染，**不是实拍 RGB，也不是恢复的纹理**。'
              '颜色仅用于识别表面方向，不代表语义。剖切仅用于展示，不改变碰撞几何。\n\n'
              '每场景提供原场景、剖切、固定第 0 个观测视角、全部 occupied 2σ、全部 free 1σ，'
              '以及报告中全部方法的同视角路径。free 1σ 仅是显示范围，不是安全证书范围。'
              '路径使用透视叠加（X-RAY），遮挡后的路径仍可见，不表示穿墙。'
              '所有 seed 0 的 20 个任务均显示；蓝色突出固定 task 0，不按结果择优。'
              '失败/无路径在图中标注，完整三 seed 指标仍见上级报告。\n\n')
    a.out.joinpath('README.md').write_text(header+'\n'.join(
        f'## {n}\n\n![原场景与椭球]({n}/scene.png)\n\n![全部方法]({n}/methods.png)\n\n![相同路径与椭球]({n}/methods_ellipsoids.png)\n' for n in names))
    a.out.joinpath('index.html').write_text('<!doctype html><meta charset="utf-8"><title>GMMap navigation gallery</title>'
        '<style>body{font:17px sans-serif;max-width:1400px;margin:30px auto;background:#f5f7fa}img{width:100%}section{margin:35px 0}a{color:#165daa}</style>'
        '<h1>原场景 → GMMap → 同视角规划结果</h1><p>合成光照渲染，不是实拍 RGB。剖切仅用于显示。路径为 X-RAY 叠加；蓝色固定 task 0，不保证成功。全部方法使用同一视角。</p>'
        +'<nav>'+' | '.join(f'<a href="#{html.escape(n)}">{html.escape(n)}</a>' for n in names)+'</nav>'
        +''.join(f'<section id="{html.escape(n)}"><h2>{html.escape(n)}</h2><a href="{n}/scene.png"><img loading="lazy" src="{n}/scene.png"></a>'
                  f'<a href="{n}/methods.png"><img loading="lazy" src="{n}/methods.png"></a>'
                  f'<details><summary>同一批路径叠加在 occupied 椭球上</summary><a href="{n}/methods_ellipsoids.png"><img loading="lazy" src="{n}/methods_ellipsoids.png"></a></details></section>' for n in names))


def reuse_scene(name, previous, out, manifest, cfg):
    """No rerender and no best-run substitution; reject stale figures."""
    source=previous/name
    meta=json.loads((source/'manifest.json').read_text())
    assert meta['scene']==name and meta['seed']==0
    assert meta['displayed_tasks']==list(range(cfg['limit']))
    for file,digest in meta['input_hashes'].items():
        assert sha(Path(cfg['input_root'])/name/file)==digest,(name,file)
    assert set(meta['results'])==set(manifest[name])
    for method,ref in meta['results'].items():
        expected=next(x for x in manifest[name][method] if x['manifest']['seed']==0)
        assert ref['sha256']==expected['sha256']==sha(expected['path']),(name,method)
    for file,digest in meta['output_hashes'].items():
        assert Path(file).name==file and sha(source/file)==digest,(name,file)
    dest=out/name;dest.mkdir(parents=True,exist_ok=True)
    for file in [*meta['output_hashes'],'manifest.json']:
        shutil.copy2(source/file,dest/file)
    print(name+' verified image reuse',flush=True)
    return meta


if __name__ == '__main__':
    main()
