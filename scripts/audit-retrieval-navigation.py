#!/usr/bin/env python3
"""Publish retrieval geometry and a non-mutating audit of frozen navigation trials."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/'reports/latest/navigation_retrieval_v1_20261010'
RAW = Path('/runs/navigation-v3-20261010')
SCENES = ['office0', 'room0', 'kitti360-0000', 'semantickitti-0008']


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def record(path):
    p = Path(path)
    return dict(path=str(p), bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def audit(out):
    out.mkdir(parents=True, exist_ok=True)
    diagnostics = read(OLD/'endpoint_diagnostics.json')
    rows = read(OLD/'scene_wise.json')
    failures = []
    geometry = []
    snippets = []
    sources = [record(OLD/'scene_wise.json'), record(OLD/'endpoint_diagnostics.json')]
    for scene in SCENES:
        packet = np.load(RAW/scene/'geometry.npz')
        means, cov = packet['occupied_means'], packet['occupied_covariances']
        inverse = np.linalg.inv(cov)
        poses = packet['trajectory'][:, :3, 3]
        inside = []
        examples = []
        for index, point in enumerate(poses):
            delta = point-means
            squared = np.einsum('ni,nij,nj->n', delta, inverse, delta)
            selected = np.flatnonzero(squared <= 4.)
            inside.append(len(selected))
            if index == 0:
                for i in selected[:8]:
                    examples.append(dict(component_id=int(packet['occupied_ids'][i]),
                        mean_local_m=means[i].tolist(), semiaxes_2sigma_m=(2*np.sqrt(np.linalg.eigvalsh(cov[i]))).tolist(),
                        mahalanobis_squared=float(squared[i])))
        geometry.append(dict(scene=scene,poses=len(poses),
            points_inside_raw_occupied_2sigma=sum(x > 0 for x in inside),
            containing_components_per_pose=inside,first_pose_examples=examples,
            robot_inflation_used=False,geometry_mutated=False))
        sources.append(record(RAW/scene/'geometry.npz'))
        folder = Path('/runs/retrieval-ellipsoids-20261013')/scene
        if scene not in ('office0','room0'):
            folder = Path('/runs/retrieval-ellipsoids-grounded-20261013')/scene
        metadata = read(folder/'retrieval.json')
        assert len(metadata['queries']) == 4
        dest = out/scene
        dest.mkdir(exist_ok=True)
        shutil.copy2(folder/'retrieval.json', dest/'retrieval.json')
        sources.append(record(folder/'retrieval.json'))
        snippets.append('<h2>'+html.escape(scene)+'</h2>')
        for q in metadata['queries']:
            shutil.copy2(folder/q['figure'], dest/q['figure'])
            snippets.append('<h3>'+html.escape(q['type']+': '+q['query'])+'</h3><img loading="lazy" src="'+scene+'/'+q['figure']+'">')
            if q['rgb_frame'] is None:
                failures.append(dict(scene=scene,query=q['query'],reason='no visible stored target support in selected RGB frames'))
        if scene not in ('office0','room0'):
            # Keep first unfiltered visualization, including empty top-1 support.
            raw_folder=Path('/runs/retrieval-ellipsoids-20261013')/scene
            shutil.copy2(raw_folder/'retrieval.json',dest/'unfiltered_diagnostic.json')
            shutil.copy2(raw_folder/'ellipsoid_query_00.png',dest/'unfiltered_diagnostic.png')
            snippets.append('<h3>Unfiltered top-1 diagnostic (not hidden)</h3><img loading="lazy" src="'+scene+'/unfiltered_diagnostic.png">')
    metrics=[]
    for r in rows:
        metrics.append(dict(scene=r['scene'],method=r['method'],task_family=r['query_family'],
            requests=r['requests'],successes=r['successes'],geometric_success_rate=r['success_rate'],
            length_success_mean_m=r['mean_path_length_m'],query_all_mean_ms=r['query_all_mean_ms'],
            query_success_mean_ms=r['query_success_mean_ms'],query_p95_ms=r['query_all_p95_ms'],
            preprocessing_mean_s=r['preprocessing_mean_s'],graph_bytes=r['graph_bytes_mean'],
            failure_reasons=r['failure_reasons'],minimum_signed_clearance_m=None,dynamic_success_rate=None,
            official_baseline=False,query_scope='polyline graph search, no dynamics or optimization; not full trajectory solve'))
    write(out/'metrics_audit.json',metrics)
    write(out/'raw_gaussian_conflicts.json',geometry)
    write(out/'endpoint_diagnostics.json',diagnostics)
    write(out/'retrieval_failures.json',failures)
    contract=ROOT/'configs/navigation/paper_comparison_contract_v1.json'
    shutil.copy2(contract,out/'paper_comparison_contract.json')
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    x=np.arange(4)
    base=np.zeros(4)
    for key,color in [('supported','#30958a'),('occupied_conflict','#cc5555'),('unknown_or_eroded_free_gap','#d1a64d')]:
        values=np.array([d['camera_pose_classification'].get(key,0)/sum(d['camera_pose_classification'].values()) for d in diagnostics])*100
        axs[0].bar(x,values,bottom=base,label=key,color=color);base+=values
    axs[0].set_title('Camera-pose validity, robot + known-free check');axs[0].set_ylabel('% poses');axs[0].legend(fontsize=7)
    axs[1].bar(x-.18,[d['free_components_raw'] for d in diagnostics],.36,label='raw free')
    axs[1].bar(x+.18,[d['free_components_after_robot_erosion'] for d in diagnostics],.36,label='after body erosion')
    axs[1].set_title('Free component count (not free-space volume)');axs[1].legend()
    for ax in axs:ax.set_xticks(x);ax.set_xticklabels(SCENES,rotation=15,fontsize=8)
    fig.tight_layout();fig.savefig(out/'outdoor_failure_diagnosis.png',dpi=160);plt.close(fig)
    (out/'gallery.html').write_text('<meta charset="utf-8"><style>body{max-width:1300px;margin:auto;font-family:sans-serif}img{width:100%}</style><h1>Object-grounded ellipsoid retrieval</h1><p>Exploratory cosine retrieval; not GT-scored accuracy. Outdoor grounded ranking is restricted to IDs with stored dominant-parent support; unconstrained results remain below. No AABB ownership or new Gaussian fitting.</p>'+''.join(snippets))
    validation=[]
    for name in ('pytest','ctest'):
        log=Path('/runs/retrieval-navigation-audit-'+name+'.log')
        if log.exists():
            shutil.copy2(log,out/(name+'.log'))
            validation.append(record(log))
    write(out/'manifest.json',dict(schema='retrieval_navigation_audit_v1',
        integration_parent_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        raw_navigation=str(RAW),device='CPU; no mapping rerun',sources=sources,validation=validation,
        source_files=[record(ROOT/p) for p in ['scripts/render-object-ellipsoid-retrieval.py','scripts/audit-retrieval-navigation.py','src/gmmapro/navigation/visual_geometry.py','configs/navigation/paper_comparison_contract_v1.json']],
        failed_attempts=['/runs/retrieval-ellipsoids-office0.log: keyword-only top_k corrected before retry'],
        official_planner_runs=False,map_or_planner_parameters_changed=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'reports/latest/retrieval_navigation_audit_20261013')
    audit(p.parse_args().out)
