#!/usr/bin/env python3
"""Complete objective-ablation report: all requests, paired common successes."""
import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

REPO=Path(__file__).resolve().parents[1]
INPUTS=Path('/runs/navigation-ground-field-v1/inputs')
ASSETS=Path('/runs/navigation-ground-assets-v3/inputs')
ARCHIVE=Path('/runs/navigation-matched-complete-v2-20261106')
ATLAS=Path('/runs/navigation-free-equations-atlas-v1/ab1949fcee26')
METHOD='splat_clearance_conic'
VARIANTS=['full','no_metric','no_clearance','isotropic']


def read(p):return json.loads(Path(p).read_text())
def write(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def bootstrap(values):
    """10,000 deterministic scene-level resamples, never request-level i.i.d."""
    a=np.asarray(values,float)
    if not len(a):return dict(scenes=0,mean=None,std=None,ci95=None)
    b=a[np.random.default_rng(0).integers(len(a),size=(10000,len(a)))].mean(axis=1)
    return dict(scenes=len(a),mean=float(a.mean()),std=float(a.std(ddof=1)) if len(a)>1 else 0.,
                ci95=np.quantile(b,[.025,.975]).tolist())


def paired(index, scenes, name, common_all=False):
    rows=[]
    for scene in scenes:
        keys=[(scene,s,t) for s in range(3) for t in range(10)]
        qualifying=[k for k in keys if all(index[k+(m,)]['success'] for m in (VARIANTS if common_all else ['full',name]))]
        result={'scene':scene,'common_success_requests':len(qualifying)}
        for field in ['arc_length_m','sampled_surface_clearance_min_m']:
            if not qualifying:
                result[field]={'full':None,'variant':None,'delta':None};continue
            a=np.array([index[k+('full',)][field] for k in qualifying]);b=np.array([index[k+(name,)][field] for k in qualifying]);
            result[field]={'full':float(a.mean()),'variant':float(b.mean()),'delta':float((b-a).mean())}
        rows.append(result)
    output={'common_success_requests':sum(r['common_success_requests'] for r in rows),'scene_rows':rows}
    for field in ['arc_length_m','sampled_surface_clearance_min_m']:
        output[field]={key:bootstrap([r[field][key] for r in rows if r[field][key] is not None]) for key in ['full','variant','delta']}
    return output


def protocol(out, scenes):
    config=read(REPO/'configs/navigation/free_clearance_v2.json');metric=read(REPO/'configs/navigation/free_equations_v1.json')
    archive=read(ARCHIVE/'manifest.json')['contract'];rows=[];seed_paths={};seed_planes={};seed_components={}
    for s in scenes:
        geom=read(INPUTS/s/'geometry.json');task=read(INPUTS/s/'tasks.json');mp=read(INPUTS/s/'manifest.json');asset=read(ASSETS/s/'manifest.json');atlas=read(ATLAS/s/'manifest.json');sp=asset['contract']['spec'];
        rows.append(dict(scene=s,difficulty=sp['difficulty'],family_id=sp['family_id'],family=sp['family'],geometry_spec=sp,
            bounds_m=task['bounds'],physical_stair_details=None if not sp.get('stair_kind') else dict(raw_asset_bounds_m=[12,8,5.4],xy_scaling=2,
                riser_m=geom['stair_rise_m'],tread_m=geom['stair_tread_m']*2,width_m=geom['stair_width_m']*2,floor_height_m=geom['floor_height_m'],
                flights=2 if sp['stair_kind'] in ['dual','switchback'] else 1,steps_per_route=16,switchback_flights=2 if sp['stair_kind']=='switchback' else None),
            task_rng_seed=19370+sp['family_id'],tasks=task['tasks'],formal_metric_and_clearance_development_scene=s in config['development_scenes'],
            physical_witness_detour_min=asset['reference_detour_min'],asset_manifest_sha256=sha(ASSETS/s/'manifest.json'),
            generator=asset['contract'],map_contract=mp['contract'],map_native_config=mp['native_config'],
            atlas_contract=atlas['contract'],atlas_sha256=atlas['pickle_sha'],input_hashes=archive['inputs'][s]))
        # These are diagnostic IDs only and are not used to select outcomes.
        for p in sorted((ARCHIVE/'workers'/s/METHOD).glob('query-*.json')):
            raw=read(p);d=raw['details'];key=(s,raw['task'])
            for target,value in [(seed_paths,d['official']['path']),(seed_planes,d['official']['polytopes']),(seed_components,d['equations']['free_component_ids'])]:
                target.setdefault(key,set()).add(hashlib.sha256(json.dumps(value,separators=(',',':')).encode()).hexdigest())
    seed_effects={label:{'unique_per_pair_histogram':{str(n):sum(len(v)==n for v in dd.values()) for n in [1,2,3]},'total_unique_pair_variants':sum(map(len,dd.values()))} for label,dd in [('seed_paths',seed_paths),('corridor_planes',seed_planes),('free_component_assignments',seed_components)]}
    data=dict(protocol='complete archived-domain objective ablation',scenes=rows,scene_ids=scenes,
        formal_development_scenes=config['development_scenes'],formal_development_tasks=config['development_tasks'],formal_development_seed=config['development_seed'],
        final_eval_scenes=scenes,previous_development_exposure='All 30 evaluated scenes were inspected in earlier iterations; not an independent held-out test. The other 26 are exploratory outside the formal four-scene parameter gate.',
        metric_search=metric,metric_selection_receipt=read(REPO/'reports/latest/navigation_free_equations_20261105/development_selection.json'),
        clearance_config=config,clearance_development_gate=read(REPO/'reports/latest/navigation_free_clearance_20261105/development_gate.json'),planner_seeds=[0,1,2],
        seed_role='One frozen geometry and ten distinct start-goal pairs per scene. Matched worker calls torch.manual_seed for each request; fallback collision-set bounding box uses torch.randn plus Gram-Schmidt to choose the perpendicular local frame. RRT seeds alter its random search. Native atlas and task geometry do not change.',
        observed_seed_effects=seed_effects,geometry_seed_role='Catalog labels seed=7100+family_id; the actual flat and stair geometry constructors are deterministic and do not draw from this seed. Tasks use NumPy default_rng(19370+family_id).',
        input_design='0.1m grid snapping; flat endpoint offsets uniformly drawn in ±0.30m, stairs ±0.20m. Ten distinct start-goal pairs accepted only if direct segment obstructed, physical reference witness continuously valid, detour>=1.15; reference witness not available to solver.',
        camera_generator='NumPy default_rng(20261028), 30,000 spatial camera candidates, valid centers >0.20m from solid surfaces and workspace bounds; flat camera height 0.95m; greedy farthest-point spatial coverage 60 origins x six cardinal directions. 360 synthetic depth views, 640x480, fx=fy=320 px, principal point (319.5,239.5), max depth=workspace diagonal+1 m; native three_branch_indoor_v1 depth integration; two CPU threads.',
        final_settings=dict(radius_m=.23,occupied_sigma=2,free_sigma=3,grid_m=.1,max_free_cells=1024,degree=6,metric_weight=.001,clearance_margin_m=.023,clearance_weight=100,clearance_faces_per_segment=8),
        source_files={name:sha(REPO/name) for name in ['scripts/prepare-ground-navigation.py','scripts/prepare-navigation-indoor-field.py','src/gmmapro/navigation/ground_benchmark.py','src/gmmapro/navigation/narrow_benchmark.py','scripts/run-navigation-matched-complete.py','scripts/run-free-equations-navigation.py','scripts/run-free-clearance-navigation.py','src/gmmapro/navigation/sparse_free_spline.py','src/gmmapro/navigation/free_metric_qp.py','src/gmmapro/navigation/free_conic_splat.py']},
        official_splat_commit=archive['official_splat_commit'])
    write(out/'scene_protocol.json',data)
    return data


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    root=a.root.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    scenes=read(ARCHIVE/'manifest.json')['contract']['scenes'];rows=[];scene_rows=[]
    for s in scenes:
        rr=read(root/'evaluation'/s/'queries.json');assert len(rr)==120
        rows.extend(rr)
    index={(r['scene'],r['seed'],r['task'],r['variant']):r for r in rows}
    assert len(index)==len(rows)==3600
    assert all(index[(s,k,t,m)]['domain_sha256']==index[(s,k,t,'full')]['domain_sha256'] for s in scenes for k in range(3) for t in range(10) for m in VARIANTS)
    # Explicitly verify the replay's physical successes and metrics against
    # those of the original full-objective campaign.
    replay_max={'control_m':0.,'arc_length_m':0.,'sampled_clearance_m':0.};replay_mismatches=[]
    for s in scenes:
        for k in range(3):
            for t in range(10):
                row=index[(s,k,t,'full')];old=read(ARCHIVE/'evaluated'/s/METHOD/f'query-{k}-{t:02d}.json')
                if old['success']!=row['success']:replay_mismatches.append((s,k,t))
                replay_max['control_m']=max(replay_max['control_m'],row['replay_full_control_max_error_m'])
                replay_max['arc_length_m']=max(replay_max['arc_length_m'],abs(row['arc_length_m']-old['quality']['arc_length_m']))
                replay_max['sampled_clearance_m']=max(replay_max['sampled_clearance_m'],abs(row['sampled_surface_clearance_min_m']-old['quality']['sampled_surface_clearance_min_m']))
    assert not replay_mismatches, replay_mismatches
    fields=['scene','seed','task','variant','domain_sha256','solver_success','solver_status','success','arc_length_m','sampled_surface_clearance_min_m',
            'optimizer_wall_s','assembly_s','solve_s','conic_segments','soc_constraints','metric_segments','clearance_auxiliaries','metric_weight','clearance_weight',
            'replay_full_control_max_error_m','archived_raw_sha256','archived_full_prediction_sha256','prediction_sha256']
    with (out/'per_request.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    for s in scenes:
        rr=[r for r in rows if r['scene']==s]
        for m in VARIANTS:
            v=[r for r in rr if r['variant']==m];good=[r for r in v if r['success']]
            scene_rows.append(dict(scene=s,difficulty=s.split('_')[0],variant=m,requests=30,successes=len(good),solver_successes=sum(r['solver_success'] for r in v),success_rate=len(good)/30,
                arc_length_m=float(np.mean([r['arc_length_m'] for r in good])) if good else None,
                sampled_surface_clearance_min_m=float(np.mean([r['sampled_surface_clearance_min_m'] for r in good])) if good else None))
    write(out/'scene_wise.json',scene_rows)
    dev=set(read(REPO/'configs/navigation/free_clearance_v2.json')['development_scenes']);groups={'all30':scenes,'formal_development4':sorted(dev),'other_previously_seen26':[s for s in scenes if s not in dev]}
    groups.update({g:[s for s in scenes if s.startswith(g+'_')] for g in ['easy','medium','hard']})
    aggregate={}
    for g,ss in groups.items():
        group={};pairs={};common={}
        for m in VARIANTS:
            v=[r for r in scene_rows if r['scene'] in ss and r['variant']==m]
            group[m]=dict(requests=sum(r['requests'] for r in v),successes=sum(r['successes'] for r in v),solver_successes=sum(r['solver_successes'] for r in v),
                          success_rate=bootstrap([r['success_rate'] for r in v]))
            pairs[m]=paired(index,ss,m);common[m]=paired(index,ss,m,True)
        aggregate[g]=dict(methods=group,paired_vs_full=pairs,common_all_four=common)
    data=dict(scene_bootstrap_replicates=10000,scene_bootstrap_seed=0,groups=aggregate,method_order=VARIANTS,
              all_full_replay_successes_match_original=True,maximum_full_replay_errors=replay_max,
              unique_domains=sum(r['unique_domains'] for r in read(root/'solve-complete.json')),
              physical_failure_rows=[{k:r.get(k) for k in ['scene','seed','task','variant','solver_status','physical_validation','domain_sha256']} for r in rows if not r['success']])
    write(out/'aggregate.json',data)
    cfg=read(REPO/'configs/navigation/free_clearance_v2.json');write(out/'config.resolved.json',dict(protocol='same archived Free-SOCP feasible domains',frozen_config=cfg,
        variants={'full':dict(metric_weight=.001,clearance_weight=100,metric='anisotropic'),'no_metric':dict(metric_weight=0,clearance_weight=100),'no_clearance':dict(metric_weight=.001,clearance_weight=0),'isotropic':dict(metric_weight=.001,clearance_weight=100,metric='trace(W_active)/n times identity, same center, z entry unchanged in fixed-height case')},
        fixed='seed path, corridor sequence and A/b, conic transforms/centers, start/end/continuity/degree; no fallback or tuning; original clearance plane indices and centers retained when objective enabled',
        no_clearance_projection='Removing soft auxiliary slacks leaves the projected feasible control-point domain unchanged; the full model permits arbitrarily large nonnegative slacks.'))
    protocol_data=protocol(out,scenes)
    labels={'full':'Full','no_metric':r'w/o $J_f$ (Eq.~\ref{eq:freecost})','no_clearance':r'w/o $J_c$ (Eq.~\ref{eq:clearance})','isotropic':'Isotropic $W_f$'}
    md=['| Variant | Physical success | Paired common successes | Mean Δ length (m) | Mean Δ min. clearance (mm) |','|---|---:|---:|---:|---:|']
    tex=[];all30=aggregate['all30']
    def show(v,scale=1):return f'{v*scale:+.3f}'
    for m in VARIANTS:
        g=all30['methods'][m];pair=all30['paired_vs_full'][m];l=pair['arc_length_m']['delta'];c=pair['sampled_surface_clearance_min_m']['delta'];n=pair['common_success_requests'];
        md.append(f"| {m} | {g['successes']}/900 ({100*g['successes']/900:.2f}%) | {n} | {show(l['mean'])} [{show(l['ci95'][0])}, {show(l['ci95'][1])}] | {show(c['mean'],1000)} [{show(c['ci95'][0],1000)}, {show(c['ci95'][1],1000)}] |")
        tex.append(f"{labels[m]} & {100*g['successes']/900:.1f} & {n} & {show(l['mean'])} & {show(c['mean'],1000)} \\\\")
    (out/'ablation_table.tex').write_text('\n'.join(tex)+'\n')
    (out/'MANUSCRIPT_TABLE.md').write_text('\n'.join(md)+'\n\nDeltas are variant minus Full, averaged within scene over paired common physical successes and then across scenes. Brackets are 95% scene-bootstrap intervals. Success uses all 900 requests in every arm.\n')
    # Preserve compact file provenance rather than dumping raw geometry.
    archived=read(ARCHIVE/'manifest.json');frozen=archived['contract']['sources']
    source_matches={}
    for name in ['src/gmmapro/navigation/sparse_free_spline.py','src/gmmapro/navigation/free_metric_qp.py',
                 'src/gmmapro/navigation/ground_splat_free.py','src/gmmapro/navigation/pose_spline_contract.py',
                 'src/gmmapro/navigation/trajectory_metrics.py','scripts/run-free-equations-navigation.py',
                 'scripts/run-free-clearance-navigation.py','configs/navigation/free_clearance_v2.json']:
        source_matches[name]=dict(archive=frozen[name],current=sha(REPO/name));assert source_matches[name]['archive']==source_matches[name]['current']
    # The current atlas implementation has later index-acceleration changes.
    # We do not invoke the changed atlas query; verify its only used class is
    # unchanged and all archived atlas cells themselves were hash-verified.
    conic='src/gmmapro/navigation/free_conic_splat.py'
    old=subprocess.check_output(['git','show',archived['integration']+':'+conic],cwd=REPO,text=True)
    new=(REPO/conic).read_text()
    def cell_class(source):
        return ast.dump(next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='ConicFreeCell'),include_attributes=False)
    assert cell_class(old)==cell_class(new)
    source_matches[conic]=dict(archive=frozen[conic],current=sha(REPO/conic),used_ConicFreeCell_AST_equal=True,changed_atlas_index_unused=True)
    manifest=dict(integration_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),archive_manifest_sha256=sha(ARCHIVE/'manifest.json'),
        frozen_solver_and_evaluator_sources=source_matches,
        scripts={x:sha(REPO/x) for x in ['scripts/run-dgmm-free-socp-ablation.py','scripts/report-dgmm-free-socp-ablation.py','src/gmmapro/navigation/sparse_free_spline.py']},
        raw_output=str(root),root_solve_receipt=sha(root/'solve-complete.json'),root_evaluation_receipt=sha(root/'evaluate-complete.json'),
        source_sha256_by_scene={s:dict(solutions=sha(root/'solutions'/s/'queries.json'),evaluation=sha(root/'evaluation'/s/'queries.json')) for s in scenes},
        python=sys.version,numpy=np.__version__,cpu_only=True,device_env=os.environ.get('CUDA_VISIBLE_DEVICES'))
    write(out/'manifest.json',manifest)
    write(out/'validation.json',dict(all3600_requests=True,all900_requests_per_method=True,shared_domain_per_request=True,full_replay_success_matches=True,frozen_solver_evaluator_source_match=True,
        max_full_replay_error=replay_max,unique_domains=data['unique_domains'],artifact_sha256={q.name:sha(q) for q in sorted(out.iterdir()) if q.is_file() and q.name!='validation.json'}))
    print('\n'.join(md));print('max replay differences',replay_max);print('seed effects',protocol_data['observed_seed_effects'])


if __name__=='__main__':main()
