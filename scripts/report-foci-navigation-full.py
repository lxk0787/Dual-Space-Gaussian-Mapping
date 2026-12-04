#!/usr/bin/env python3
"""Failure-inclusive full matrix: reuse verified baselines, enrich path metrics."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gmmapro.navigation.ompl_common import AXES, save, sha

OLD=Path('reports/latest/navigation_certified_free_20261022')
FOCI=Path('/runs/foci-gmmap-full-v1')
BASE=Path('/runs/foci-new-baselines-v1')
FIX=Path('/runs/foci-new-gridfix-v1')
METHODS=['splat','sfc1','sfc2','sfc3','sfc4','rrtstar','nerfnav_gmm',
         'native_free_seed','native_free_constraints','foci_common','foci_free_seed','foci_free_field']
OMPL_SCENES = frozenset(['Abstract','Apartment','Apartment_hard','Easy','Home',
    'Twistycool','Twistycooler','alpha-1.0','alpha-1.1','alpha-1.2','alpha-1.5',
    'bugtrap','cubicles','cubicles_opt','escape','pipedream','pipedream_ring','spirelli'])
EGO_SCENES = frozenset(['EGO_forest_seed1','EGO_forest_seed2','EGO_forest_seed3'])


def stats(values):
    x=np.asarray([v for v in values if v is not None and np.isfinite(v)],float)
    return dict(n=len(x),mean=float(x.mean()) if len(x) else None,
        std=float(x.std()) if len(x) else None,p50=float(np.median(x)) if len(x) else None,
        p95=float(np.percentile(x,95)) if len(x) else None,
        minimum=float(x.min()) if len(x) else None,maximum=float(x.max()) if len(x) else None)


def ci(values):
    x=np.asarray([v for v in values if v is not None and np.isfinite(v)],float)
    if not len(x):return None
    rng=np.random.default_rng(20261023)
    return np.percentile(x[rng.integers(0,len(x),(10000,len(x)))].mean(1),[2.5,97.5]).tolist()


def path_metrics(samples,start,goal):
    if samples is None:return {}
    p=np.asarray(samples,float)[:,:3]
    if len(p)<2 or not np.isfinite(p).all():return {}
    d=np.linalg.norm(np.diff(p,axis=0),axis=1);keep=np.r_[True,d>1e-10];p=p[keep]
    if len(p)<2:return {}
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    length=float(arc[-1]);direct=float(np.linalg.norm(goal[:3]-start[:3]))
    uniform=np.stack([np.interp(np.linspace(0,length,256),arc,p[:,i]) for i in range(3)],1)
    v=np.diff(uniform,axis=0);norm=np.linalg.norm(v,axis=1)
    unit=v/np.maximum(norm[:,None],1e-15)
    angles=np.arccos(np.clip(np.sum(unit[1:]*unit[:-1],axis=1),-1,1))
    return dict(path_length=length,detour_ratio=length/max(direct,1e-12),
        total_turn_rad=float(angles.sum()),max_turn_rad=float(angles.max()),
        bending_proxy=float(np.sum(angles**2)/max(length/255,1e-12)),
        start_error=float(np.linalg.norm(p[0]-start[:3])),goal_error=float(np.linalg.norm(p[-1]-goal[:3])))


def summarize(rows):
    ok=[r for r in rows if r['success']]
    quality=['path_length','detour_ratio','total_turn_rad','max_turn_rad','bending_proxy','start_error','goal_error']
    failure=Counter(str(r.get('error') or (r.get('solver_status') if not r.get('solver_success') else None)
                        or r['validation']['reason']) for r in rows if not r['success'])
    return dict(requests=len(rows),valid=len(ok),success_rate=len(ok)/len(rows),failures=dict(failure),
        quality_valid_only={k:stats([r['path_metrics'].get(k) for r in ok]) for k in quality},
        clearance_whitened_lower_bound_valid=stats([r['validation'].get('minimum_clearance_lower_bound') for r in ok]),
        query_s=stats([r['query_s'] for r in rows]),query_valid_s=stats([r['query_s'] for r in ok]),
        query_and_validation_s=stats([r['query_s']+r['validation_s'] for r in rows]),
        stages_s={k:stats([r.get(k) for r in rows]) for k in ['times_astar','times_collision_set','times_polytope','times_opt','solver_compile_s']},
        first_valid_time_s=None,first_valid_time_note='Not recorded consistently across methods; RRT solve budget is not first-solution time.')


def cohort(name):
    if name.startswith('Replica_'):return 'Replica_official_mesh'
    if name.startswith('FOCI_'):return 'FOCI_GSplat_proxy_diagnostic'
    if name.startswith('constructed_'):return 'constructed_fixture'
    if name in OMPL_SCENES:return 'OMPL_official_asset_derived_tasks'
    if name in EGO_SCENES:return 'EGO_official_generator_surface_adapter'
    raise ValueError('Scene has no audited provenance cohort: '+name)


def select_scenes(names, selection):
    if selection == 'all':return list(names)
    expected=OMPL_SCENES if selection=='ompl' else EGO_SCENES
    selected=[n for n in names if n in expected]
    if set(selected)!=expected or len(selected)!=len(expected):
        raise ValueError('Official navigation table requires entire selected cohort')
    return selected


def paired(a,b):
    left={(r['seed'],r['task']):r for r in a};right={(r['seed'],r['task']):r for r in b}
    assert left.keys()==right.keys()
    keys=[k for k in left if left[k]['success'] and right[k]['success']]
    return dict(common_success=len(keys),recovered=sum(not left[k]['success'] and right[k]['success'] for k in left),
        lost=sum(left[k]['success'] and not right[k]['success'] for k in left),
        success_delta=(sum(r['success'] for r in b)-sum(r['success'] for r in a))/len(a),
        query_delta=stats([right[k]['query_s']-left[k]['query_s'] for k in keys]),
        length_delta=stats([right[k]['path_metrics']['path_length']-left[k]['path_metrics']['path_length'] for k in keys]),
        bending_delta=stats([right[k]['path_metrics']['bending_proxy']-left[k]['path_metrics']['bending_proxy'] for k in keys]))


def main():
    global FOCI,BASE,FIX
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cohort',choices=['all','ompl','ego'],default='all')
    p.add_argument('--foci-root',type=Path,default=FOCI)
    p.add_argument('--baseline-root',type=Path,default=BASE)
    p.add_argument('--fix-root',type=Path,default=FIX);a=p.parse_args()
    FOCI,BASE,FIX=a.foci_root,a.baseline_root,a.fix_root
    cfg=json.loads((FOCI/'config.resolved.json').read_text());names=select_scenes(cfg['scenes'],a.cohort);source_root=Path(cfg['input_root'])
    original=json.loads((OLD/'manifest.json').read_text());all_rows={};manifest={};summaries=[];missing=[]
    for name in names:
        source=source_root/name;packet=json.loads((source/'tasks.json').read_text())
        hashes={p:sha(source/p) for p in ['tasks.json','map.gmmap','occupied_geometry.npz','free_geometry.npz','mesh.npz']}
        groups={};manifest[name]={};costs={}
        for method in METHODS:
            rows=[];refs=[];build=[];rss=[]
            for seed in cfg['seeds']:
                if method.startswith('foci_'):root=FOCI
                elif name in original:
                    ref=next(x for x in original[name][method] if x['manifest']['seed']==seed)
                    path=Path(ref['path']);root=None
                else:root=FIX if method in ['sfc1','sfc2','nerfnav_gmm'] else BASE
                if root is not None:path=root/name/method/('seed-'+str(seed))/'results.json'
                if not path.exists():missing.append(str(path));continue
                h=sha(path)
                if root is None:assert h==ref['sha256']
                data=json.loads(path.read_text());c=data['contract'];m=data['manifest']
                if root is not None:assert c['code']==json.loads((root/'config.resolved.json').read_text())['code']
                assert data['complete'] and c['input_hashes']==hashes and c['limit']==20
                assert c['method']==method and c['seed']==seed
                assert len(data['rows'])==20 and {r['task'] for r in data['rows']}==set(range(20))
                assert m['robot_axes']==AXES.tolist() and m['goal_tolerance']==.1
                assert m['protocol']=='same_native_gmmap_occupied_2sigma_fixed_yaw_v2'
                build.append(m['build_s']);rss.append(data['peak_rss_bytes'])
                for row in data['rows']:
                    task=packet['seeds'][str(seed)][row['task']]
                    row['path_metrics']=path_metrics(row['samples'],np.array(task['start']),np.array(task['goal']))
                    rows.append(row)
                refs.append(dict(path=str(path.resolve()),sha256=h,manifest=m))
            groups[method]=rows;manifest[name][method]=refs
            costs[method]=dict(build_s=stats(build),peak_rss_bytes=stats(rss),map_serialized_bytes=(source/'map.gmmap').stat().st_size,
                peak_total_vram_bytes=None,hardware='GPU FOCI/Warp + CPU initializer' if method.startswith('foci_') else 'CPU 2 threads',
                build_plus_query_amortized_s=(float(np.mean(build))/20+np.mean([r['query_s'] for r in rows])) if len(build)==3 else None)
        all_rows[name]=groups
        if all(len(g)==60 for g in groups.values()):
            src=json.loads((source/'manifest.json').read_text())
            summaries.append(dict(scene=name,cohort=cohort(name),asset_sha256=src['source_sha256'],
                methods={m:dict(summarize(rows),costs=costs[m]) for m,rows in groups.items()},
                paired={m:paired(groups['foci_common'],groups[m]) for m in ['foci_free_seed','foci_free_field']},
                paired_field_vs_seed=paired(groups['foci_free_seed'],groups['foci_free_field'])))
    if missing:
        save(a.out/'incomplete.json',dict(missing=missing,expected_scenes=names));raise SystemExit('Incomplete matrix; no full report published')
    assert len(summaries)==len(names)
    aggregate={}
    sets=dict(all_configurations=summaries,independent_mesh_only=[s for s in summaries if s['cohort']!='FOCI_GSplat_proxy_diagnostic'])
    sets.update({k:[s for s in summaries if s['cohort']==k] for k in sorted({s['cohort'] for s in summaries})})
    for label,subset in sets.items():
        aggregate[label]={}
        for method in METHODS:
            rates=[s['methods'][method]['success_rate'] for s in subset]
            assets={}
            for s in subset:assets.setdefault(s['asset_sha256'],[]).append(s['methods'][method]['success_rate'])
            rows=[r for s in subset for r in all_rows[s['scene']][method]]
            aggregate[label][method]=dict(pooled=summarize(rows),scene_macro=stats(rates),scene_bootstrap95=ci(rates),
                asset_macro=stats([np.mean(v) for v in assets.values()]),asset_bootstrap95=ci([np.mean(v) for v in assets.values()]))
    pairs={}
    for label,subset in sets.items():
        pairs[label]={m:dict(success_delta_macro=stats([s['paired'][m]['success_delta'] for s in subset]),
            success_delta_ci95=ci([s['paired'][m]['success_delta'] for s in subset]),
            common_success_query_delta_macro=stats([s['paired'][m]['query_delta']['mean'] for s in subset]),
            common_success_query_delta_ci95=ci([s['paired'][m]['query_delta']['mean'] for s in subset]),
            common_success_length_delta_macro=stats([s['paired'][m]['length_delta']['mean'] for s in subset])) for m in ['foci_free_seed','foci_free_field']}
    a.out.mkdir(parents=True,exist_ok=True)
    save(a.out/'scene_metrics.json',summaries);save(a.out/'aggregate.json',aggregate);save(a.out/'paired.json',pairs)
    catalog=[]
    for name in names:
        s=source_root/name;m=json.loads((s/'manifest.json').read_text())
        p=s/'asset_provenance.json'
        catalog.append(dict(scene=name,cohort=cohort(name),native_manifest=m,
            asset_provenance=json.loads(p.read_text()) if p.exists() else None))
    save(a.out/'scene_catalog.json',catalog)
    save(a.out/'manifest.json',manifest);save(a.out/'config.resolved.json',dict(cfg,scenes=names,methods=METHODS,
        report_selection=a.cohort,selection_reason='User requested explicit motion-planning assets; no score-based scene filtering',
        original_execution_config=str(FOCI/'config.resolved.json'),original_execution_config_sha256=sha(FOCI/'config.resolved.json')))
    reused=sum(20*len(cfg['seeds']) for n in names for m in METHODS if n in original and not m.startswith('foci_'))
    requests=len(names)*len(METHODS)*20*len(cfg['seeds'])
    save(a.out/'audit.json',dict(complete=True,scenes=len(names),methods=len(METHODS),workers=len(names)*len(METHODS)*len(cfg['seeds']),requests=requests,
        reused_requests=reused,new_requests=requests-reused,report_generation_only=True,
        reuse_note='Counts distinguish previous baseline batches from FOCI/expansion batches; no replanning in this reporter.',
        reporter_sha256=sha(__file__),missing=[],
        limitations=['CPU/GPU timing columns not pure-algorithm ranking',
                     'No independent real-world outdoor validation in the official OMPL cohort',
                     'Fixed yaw; no complete rotating-body navigation or dynamic controller verification',
                     'Failed preflights retained outside frozen full batches']))
    text=[f'# 同一GMMap规划器评测：{len(names)}个场景配置','',
        f'同一GMMap、同一任务与独立验收。12方法×{len(names)}配置×20任务×3seed；全部失败保留。',
        '**这是共同任务适配，不是原论文分数。FOCI为GPU+MUMPS，其他列为CPU适配，不能直接宣布算法加速。**',
        ('主表只含OMPL.app官方路径规划资产：18配置/15独立场景资产。不含Replica、自建场景或GSplat代理。'
         if a.cohort=='ompl' else '新增EGO-Planner官方生成器三份不同随机森林/环障碍地图；显式点云→参考表面适配，不是原论文飞行成绩。'
         if a.cohort=='ego' else '原21配置9方法复用已验证结果；新增8个Replica官方mesh与1个FOCI官方GSplat代理场景。'),
        ('EGO参考世界由官方点云的显式表面适配构成，不是真实GT扫描；长度归一化，净空为机器人白化坐标下界。'
         if a.cohort=='ego' else '代理场景不具备真实GT mesh，单独列组。长度为归一化单位，净空为机器人白化坐标下界。'),
        '路径/平滑性只统计成功输出；比较质量还应看paired.json共同成功任务，不能跨不同成功子集直接判优。',
        '弯曲代理来自256点等弧长重采样，不是时间jerk或动态可执行性。RRT预算不是首次可行解时间。','']
    if a.cohort in ['ompl','ego']:
        text += ['[严格结论与配对增益](CONCLUSIONS.md) · [官方场景来源/适配](SCENE_PROVENANCE.md) · [原场景与全部方案画廊](visual_gallery/README.md)','']
    def fmt(v):return 'NA' if v is None else f'{v:.4f}'
    for label,table in aggregate.items():
        if a.cohort=='ompl' and label!='OMPL_official_asset_derived_tasks':continue
        if a.cohort=='ego' and label!='EGO_official_generator_surface_adapter':continue
        text += ['## '+label,'','| 方法 | 有效/请求 | 成功率±场景std | 95%场景CI | 成功路径长 | 绕行比 | query均值/P50/P95(s) | 成功query(s) |','|---|---:|---|---|---:|---:|---|---:|']
        for m,v in table.items():
            x=v['pooled'];q=x['query_s'];qual=x['quality_valid_only'];ci95=v['scene_bootstrap95']
            text.append(f'| {m} | {x["valid"]}/{x["requests"]} | {fmt(v["scene_macro"]["mean"])} ± {fmt(v["scene_macro"]["std"])} | {fmt(ci95[0])}, {fmt(ci95[1])} | {fmt(qual["path_length"]["mean"])} | {fmt(qual["detour_ratio"]["mean"])} | {fmt(q["mean"])}/{fmt(q["p50"])}/{fmt(q["p95"])} | {fmt(x["query_valid_s"]["mean"])} |')
        text.append('')
    text += ['## 逐场景','', '| 场景 | '+' | '.join(METHODS)+' |','|---|'+'---:|'*len(METHODS)]
    for s in summaries:text.append('| '+s['scene']+' | '+' | '.join(str(s['methods'][m]['valid'])+'/60' for m in METHODS)+' |')
    text += ['', '## 详细质量、代价和失败','']
    for s in summaries:
        text += ['### '+s['scene'],'','| 方法 | 长度 | 绕行比 | 总转角(rad) | 弯曲代理 | 净空下界 | build(s) | 摊销(s) | RSS峰值均值(MiB) | 失败 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for m,x in s['methods'].items():
            q=x['quality_valid_only'];c=x['costs']
            text.append('| '+m+' | '+' | '.join(fmt(v) for v in [q['path_length']['mean'],q['detour_ratio']['mean'],q['total_turn_rad']['mean'],q['bending_proxy']['mean'],x['clearance_whitened_lower_bound_valid']['mean'],c['build_s']['mean'],c['build_plus_query_amortized_s'],c['peak_rss_bytes']['mean']/2**20])+' | '+json.dumps(x['failures'])+' |')
        text.append('')
    text += ['[原场景、椭球与12方法路径画廊](visual_gallery/README.md)','',
             '源码、参数与复现见 docs/89_FOCI可微自由支撑与扩展全场景协议.md。完整数值在scene_metrics.json、aggregate.json、paired.json；manifest定位每个原始预测。']
    (a.out/'README.md').write_text('\n'.join(text)+'\n')
    fig,ax=plt.subplots(figsize=(15,6));x=np.arange(len(METHODS))
    table=aggregate['independent_mesh_only'];rates=[table[m]['scene_macro']['mean'] for m in METHODS]
    ax.bar(x,rates);ax.set_xticks(x);ax.set_xticklabels(METHODS,rotation=30,ha='right')
    ax.set(ylabel='Valid success rate',ylim=(0,1),title=f'{len(sets["independent_mesh_only"])} configurations with independent reference mesh')
    fig.tight_layout();fig.savefig(a.out/'success.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(18,6))
    for ax,metric in zip(axes,['path_length','detour_ratio','bending_proxy']):
        values=[table[m]['pooled']['quality_valid_only'][metric]['mean'] for m in METHODS]
        ax.bar(x,[np.nan if v is None else v for v in values]);ax.set_xticks(x);ax.set_xticklabels(METHODS,rotation=90)
        ax.set_title(metric+' | valid outputs only')
    fig.tight_layout();fig.savefig(a.out/'path_quality.png',dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,6));deadlines=np.array([.02,.05,.1,.2,.5,1,2,5,10,30,60])
    for method in ['splat','rrtstar','native_free_seed','foci_common','foci_free_seed','foci_free_field']:
        rows=[r for s in sets['independent_mesh_only'] for r in all_rows[s['scene']][method]]
        fractions=[sum(r['success'] and r['query_s']<=t for r in rows)/len(rows) for t in deadlines]
        ax.plot(deadlines,fractions,marker='.',label=method)
    ax.set(xscale='log',xlabel='Observed return latency threshold (s), NOT early-stop reruns',ylabel='Fraction of all requests valid AND returned',
        title='Returned-solution latency CDF | FOCI GPU, other columns CPU (different hardware paths)',ylim=(0,1))
    ax.legend();fig.tight_layout();fig.savefig(a.out/'observed_return_latency.png',dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(13,6));x=np.arange(len(names))
    for method,offset in [('foci_free_seed',-.18),('foci_free_field',.18)]:
        ax.bar(x+offset,[s['paired'][method]['success_delta'] for s in summaries],width=.34,label=method+' minus FOCI common')
    ax.set_xticks(x);ax.set_xticklabels(names,rotation=85,fontsize=8);ax.axhline(0,color='black',lw=.7)
    ax.set(ylabel='Paired success-rate difference',title='All scenes; no failures or negative differences removed');ax.legend()
    fig.tight_layout();fig.savefig(a.out/'paired_scene_deltas.png',dpi=140);plt.close(fig)
    print('Complete verified report:',a.out,flush=True)


if __name__=='__main__':main()
