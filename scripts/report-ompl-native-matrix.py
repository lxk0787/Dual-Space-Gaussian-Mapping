#!/usr/bin/env python3
"""Failure-inclusive reporting; scene-bootstrap, paired paths, full provenance."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from gmmapro.navigation.ompl_common import save,sha

METHODS=['voxel_astar','splat','splat_free','foci','foci_free']
LABELS=['Observed voxel A*','Splat-Nav adapted','Splat-Nav + native free','FOCI adapted','FOCI + native free']


def stats(values):
    x=np.asarray([v for v in values if v is not None and np.isfinite(v)],float)
    return dict(n=len(x),mean=float(x.mean()) if len(x) else None,
                std=float(x.std(ddof=1)) if len(x)>1 else (0. if len(x) else None),
                p50=float(np.percentile(x,50)) if len(x) else None,
                p95=float(np.percentile(x,95)) if len(x) else None)


def bootstrap(values):
    x=np.array(values,float);rng=np.random.default_rng(0)
    b=x[rng.integers(0,len(x),(10000,len(x)))].mean(axis=1)
    return dict(mean=float(x.mean()),std=float(x.std(ddof=1)),ci95=np.percentile(b,[2.5,97.5]).tolist(),unit='scene',n=len(x))


def summarize(data,expected):
    rows=data.get('rows',[])
    keys=[(r['seed'],r['task']) for r in rows]
    if len(keys)!=len(set(keys)):raise ValueError('duplicate task result')
    missing=sorted(set(expected)-set(keys));extra=sorted(set(keys)-set(expected))
    if extra:raise ValueError('unexpected tasks '+str(extra))
    failures=Counter(r.get('error',r['validation']['reason']) for r in rows if not r['success'])
    if missing:failures['missing_result']=len(missing)
    successes=[r for r in rows if r['success']]
    returned=[r for r in rows if r.get('samples') is not None]
    def v(row,key,default):
        value=row['validation'].get(key)
        return default if value is None else value
    r=dict(expected=len(expected),present=len(rows),missing=len(missing),
           solver_success=sum(bool(x.get('solver_success')) for x in rows),success=len(successes),
           success_rate=len(successes)/len(expected),failures=dict(failures),
           returned_paths=len(returned),
           endpoint_pass=sum(v(r,'start_error',np.inf)<=.1 and v(r,'goal_error',np.inf)<=.1 for r in returned),
           surface_clearance_pass=sum(v(r,'minimum_clearance_lower_bound',-np.inf)>1e-6 for r in returned),
           overlapping_failures=dict(
               start_error=sum(v(r,'start_error',np.inf)>.1 for r in returned),
               goal_error=sum(v(r,'goal_error',np.inf)>.1 for r in returned),
               surface_margin=sum(v(r,'minimum_clearance_lower_bound',-np.inf)<=1e-6 for r in returned),
               workspace=sum(r['validation']['reason']=='workspace_violation' for r in returned)),
           free_counters_max_observed={k:max((x.get(k,0) for x in rows),default=0) for k in ['free_hits','free_fallbacks','free_used']},
           free_counter_caveat='Cumulative counters recorded on returned queries only; maxima are lower bounds if final queries raise.',
           query_s=stats([x['query_s'] for x in rows]),validation_s=stats([x['validation_s'] for x in rows]),
           path_length_valid=stats([x['validation'].get('path_length') for x in successes]),
           goal_error_returned=stats([x['validation'].get('goal_error') for x in rows]),
           start_error_returned=stats([x['validation'].get('start_error') for x in rows]),
           whitened_clearance_lower_bound_valid=stats([x['validation'].get('minimum_clearance_lower_bound') for x in successes]),
           build_s=data.get('manifest',{}).get('build_s'),peak_rss_bytes=data.get('peak_rss_bytes'),
           per_seed={str(s):sum(x['success'] for x in rows if x['seed']==s)/sum(1 for ss,_ in expected if ss==s) for s in [0,1,2]})
    return r


def wire(ax,means,covs,color,limit=32):
    if not len(means):return
    u=np.linspace(0,2*np.pi,16);v=np.linspace(0,np.pi,8)
    ball=np.stack([np.outer(np.cos(u),np.sin(v)),np.outer(np.sin(u),np.sin(v)),np.outer(np.ones_like(u),np.cos(v))],axis=-1)
    for i in np.linspace(0,len(means)-1,min(limit,len(means)),dtype=int):
        w,r=np.linalg.eigh(covs[i]);xyz=ball@np.diag(np.sqrt(w))@r.T+means[i]
        ax.plot_wireframe(xyz[:,:,0],xyz[:,:,1],xyz[:,:,2],color=color,alpha=.28,linewidth=.4)


def figure(root,scene,data,out):
    source=root/'scenes'/scene;mesh=np.load(source/'mesh.npz')['triangles']
    # Geometry reduction is visualization only; validator always used all faces.
    view=mesh[np.linspace(0,len(mesh)-1,min(2400,len(mesh)),dtype=int)]
    occ=np.load(source/'occupied_geometry.npz');free=np.load(source/'free_geometry.npz')
    packet=json.loads((source/'tasks.json').read_text());hi=np.array(packet['bounds']['hi'])
    fig=plt.figure(figsize=(17,14))
    titles=[f'Source mesh: {len(mesh)} triangles (display <=2400)',
            f"Native occupied: {len(occ['means'])} (show <=32, 2 sigma)",
            f"Native free: {len(free['means'])} (show <=32, not certificates)"]+LABELS
    for i,title in enumerate(titles):
        ax=fig.add_subplot(3,3,i+1,projection='3d')
        ax.add_collection3d(Poly3DCollection(view,facecolor='gray',edgecolor='none',alpha=.15))
        if i==1:wire(ax,occ['means'],occ['covariances']*4,'crimson')
        if i==2:wire(ax,free['means'],free['covariances'],'green')
        if i>=3:
            method=METHODS[i-3];rows=data.get(method,{}).get('rows',[])
            for row in rows:
                if row['seed']!=0 or row.get('samples') is None:continue
                xyz=np.asarray(row['samples'])[:,:3]
                ax.plot(xyz[:,0],xyz[:,1],xyz[:,2],color='tab:green' if row['success'] else 'tab:red',alpha=.7 if row['success'] else .2,lw=1.)
            title+=f"\n seed 0: {sum(r['success'] for r in rows if r['seed']==0)}/20 valid; red=rejected"
        canonical=packet['seeds']['0'][0]
        ax.scatter(*canonical['start'][:3],color='blue',s=22)
        ax.scatter(*canonical['goal'][:3],color='black',marker='*',s=35)
        ax.set(xlim=(0,hi[0]),ylim=(0,hi[1]),zlim=(0,hi[2]),xlabel='x (normalized)',ylabel='y',zlabel='z',title=title)
        ax.set_box_aspect(np.maximum(hi,.1))
    fig.suptitle(scene+' | full mesh, native depth-integrated map, all seed-0 returned paths',fontsize=14)
    fig.tight_layout();fig.savefig(out/(scene+'.png'),dpi=120);plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--partial',action='store_true');p.add_argument('--no-figures',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    config=json.loads((a.root/'matrix_config.json').read_text());scenes=config['scenes'];results=[];details={};manifest={};missing=[]
    expected=[(s,t) for s in [0,1,2] for t in range(20)]
    for scene in scenes:
        source=a.root/'scenes'/scene;maps=json.loads((source/'manifest.json').read_text());data={};detail={}
        for method in METHODS:
            path=a.root/'methods'/scene/method/'results.json'
            if not path.exists():
                missing.append(str(path));data[method]={};detail[method]=summarize({},expected);continue
            data[method]=json.loads(path.read_text());d=data[method]
            if d['manifest']['task_sha256']!=sha(source/'tasks.json') or d['manifest']['map_sha256']!=sha(source/'map.gmmap'):raise ValueError('input hash mismatch '+str(path))
            detail[method]=summarize(d,expected)
            if detail[method]['missing']:missing.append(str(path))
            manifest[scene+'/'+method]=dict(path=str(path),sha256=sha(path),manifest=d['manifest'])
        sizes={f.name:f.stat().st_size for f in source.iterdir() if f.name in ['map.gmmap','occupied_geometry.npz','free_geometry.npz','occupied.ply','observed_points.npz','observations.npz','mesh.npz']}
        row=dict(scene=scene,methods=detail,map_components=maps['components'],invalid_covariance_components=len(maps['invalid_covariance_component_ids']),map_build_s=maps['build_s'],integration_s=stats(maps['integration_s']),storage_bytes=sizes,source_views=maps['views'])
        results.append(row);details[scene]=data
        if not a.no_figures:figure(a.root,scene,data,a.out)
    if missing and not a.partial:raise ValueError('incomplete matrix: '+str(missing))
    aggregate={}
    for method in METHODS:
        items=[r['methods'][method] for r in results]
        all_rows=[r for scene in scenes for r in details[scene][method].get('rows',[])]
        aggregate[method]=dict(scene_success=bootstrap([r['success_rate'] for r in items]),
           successes=sum(x['success'] for x in items),requested=sum(x['expected'] for x in items),
           solver_successes=sum(x['solver_success'] for x in items),
           returned_paths=sum(x['returned_paths'] for x in items),
           endpoint_pass=sum(x['endpoint_pass'] for x in items),
           surface_clearance_pass=sum(x['surface_clearance_pass'] for x in items),
           overlapping_failures={k:sum(x['overlapping_failures'][k] for x in items) for k in ['start_error','goal_error','surface_margin','workspace']},
           query_s=stats([r['query_s'] for r in all_rows]),
           path_length_valid=stats([r['validation']['path_length'] for r in all_rows if r['success']]),
           latency_scene_mean_s=stats([x['query_s']['mean'] for x in items]),
           preprocessing_scene_s=stats([x['build_s'] for x in items]),
           peak_rss_bytes=stats([x['peak_rss_bytes'] for x in items]))
    paired={}
    for base,aug in [('splat','splat_free'),('foci','foci_free')]:
        per_scene=[]
        for scene in scenes:
            da={(r['seed'],r['task']):r for r in details[scene][base].get('rows',[])}
            db={(r['seed'],r['task']):r for r in details[scene][aug].get('rows',[])}
            both=[key for key in set(da)&set(db) if da[key]['success'] and db[key]['success']]
            per_scene.append(dict(scene=scene,common_success_count=len(both),
               length_delta=stats([db[k]['validation']['path_length']-da[k]['validation']['path_length'] for k in both]),
               query_s_delta_all=stats([db[k]['query_s']-da[k]['query_s'] for k in set(da)&set(db)]),
               success_rate_delta=next(r['methods'][aug]['success_rate']-r['methods'][base]['success_rate'] for r in results if r['scene']==scene)))
        paired[aug]=dict(scene_wise=per_scene,success_delta_ci=bootstrap([r['success_rate_delta'] for r in per_scene]))
    code_root=Path(__file__).resolve().parents[1]
    code_files=['scripts/run-ompl-native-method.py','scripts/prepare-ompl-native-benchmark.py',
                'scripts/run-ompl-native-matrix.py','scripts/navigation_assimp_mesh.cpp',
                'src/gmmapro/navigation/ompl_common.py','src/gmmapro/navigation/native_free_seed.py',
                'src/gmmapro/navigation/free_support_bias.py','src/gmmapro/navigation/foci_solver_adapter.py']
    code_hashes={name:sha(code_root/name) for name in code_files}
    save(a.out/'scene_metrics.json',results);save(a.out/'aggregate.json',dict(methods=aggregate,paired=paired,missing=missing,complete=not missing,protocol=config,unique_tasks=360,repeated_queries_per_method=1080,source_hashes=code_hashes))
    save(a.out/'source_manifest.json',manifest)
    def fmt(v):return 'NA' if v is None else f'{v:.3f}'
    lines=['# OMPL.app 18 场景：原生 GMMap 与五方法受控对照','',
      '**这是 OMPL-derived 固定朝向椭球任务，不是 OMPL 原 SE(3) 机器人、Splat-Nav 或 FOCI 论文原样协议。**',
      '旧 83.3% 来自错误的稀疏适配与复核，已经撤回；本表重新从完整 mesh → 深度 → native GMMap 运行。',
      f'18 场景 × 20 唯一任务 × 3 次重复 × 5 方法；缺失文件数 {len(missing)}。所有失败保留。',
      'CPU 两进程并行；原始轨迹/深度/地图/日志位于 '+str(a.root)+'。未知区采用共同有限工作空间内乐观策略，最终独立 mesh 检验，不将 free 视作安全证书。','',
      '| method | solver success | independently valid | scene mean±std | scene bootstrap 95% CI | query scene mean (s) |',
      '|---|---:|---:|---:|---|---:|']
    for m,l in zip(METHODS,LABELS):
        r=aggregate[m];s=r['scene_success'];lines.append(f"| {l} | {r['solver_successes']}/{r['requested']} | {r['successes']}/{r['requested']} | {s['mean']:.3f} ± {s['std']:.3f} | {s['ci95'][0]:.3f}–{s['ci95'][1]:.3f} | {fmt(r['latency_scene_mean_s']['mean'])} |")
    lines+=['','## 每场景独立有效数（各60次重复查询）','','| scene | voxel A* | Splat | Splat+free | FOCI | FOCI+free | occupied/free | native map bytes |','|---|---:|---:|---:|---:|---:|---|---:|']
    for r in results:lines.append('| '+r['scene']+' | '+' | '.join(str(r['methods'][m]['success']) for m in METHODS)+f" | {r['map_components']['occupied']}/{r['map_components']['free']} | {r['storage_bytes']['map.gmmap']} |")
    lines+=['','## 完整逐场景指标','','| scene | method | length valid | goal error returned | query P50/P95 s | build s | failed/missing |','|---|---|---:|---:|---|---:|---|']
    for r in results:
        for m in METHODS:
            q=r['methods'][m];lines.append(f"| {r['scene']} | {m} | {fmt(q['path_length_valid']['mean'])} | {fmt(q['goal_error_returned']['mean'])} | {fmt(q['query_s']['p50'])}/{fmt(q['query_s']['p95'])} | {fmt(q['build_s'])} | {q['expected']-q['success']} ({q['missing']} missing) |")
    lines+=['','## 解读边界','',
      '- `solver_success` 不等于到达或无碰撞。Splat-Nav 原初始化会投影端点；FOCI 起点平方误差约束 ≤.05（允许约 .224 位移），终点是代价项；统一外部 start/goal=.10 比该默认起点约束严格。不能由此排名原论文。',
      '- FOCI 采用官方核心、显式 MUMPS/CPU Warp/单体固定yaw/工作空间适配，不能标作论文原样或官方速度复现。Splat 使用共同椭球外接球规划。',
      '- 同一 Gaussian planner baseline/+free 共享 occupied、任务和优化器；free 只改 seed，不删除 occupied。观察体素 A* 来自完全相同的深度观测，属于表征/整系统对照，不是纯优化器消融。',
      '- 原生 occupied 2σ 支持实体化可能过保守；地图有限观测会漏表面。mesh 仅做传感器和独立评价，不用来在线帮某一方法选路。',
      '- 净空为固定朝向椭球白化网格距离的折线下界，不宣称 SE(3)、动态可执行或原始样条连续安全。',
      '- 原始 map.gmmap 序列化字节与 NPZ/点云字节分别记录；不能将压缩 NPZ 差异当作覆盖相同的压缩收益。',
      '- 18 个配置含共享几何的任务变体；scene bootstrap 是配置级描述统计，不能冒充18个独立真实环境的泛化结论。',
      '- `overlapping_failures` 分别统计端点、净空和越界，多种失败可同时发生；主失败原因只记录最先触发的检查。free 计数只在返回查询记录，观测最大值可能低估最后失败查询的实际计数。',
      '- 本轮矩阵为上述五方法。HRM/CDC 未计入本轮三维结果，既有二维实验不能冒充本轮三维统一协议对比。',
      '', '## 文件','', '`scene_metrics.json` 完整指标/失败原因；`aggregate.json` 配对统计和 CI；`source_manifest.json` 固定输入/上游/环境；每场景 PNG 含原始场景、occupied/free 椭球及所有方法的 seed-0 返回路径（绿色有效、红色拒绝）。']
    (a.out/'README.md').write_text('\n'.join(lines)+'\n')
    fig,ax=plt.subplots(figsize=(15,6));x=np.arange(len(scenes));width=.16
    for i,m in enumerate(METHODS):ax.bar(x+(i-2)*width,[r['methods'][m]['success_rate'] for r in results],width,label=LABELS[i])
    ax.set_xticks(x);ax.set_xticklabels(scenes,rotation=55,ha='right');ax.set_ylim(0,1);ax.set_ylabel('mesh-validated success rate');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(a.out/'scene_success.png',dpi=150);plt.close(fig)
    print(json.dumps(aggregate,indent=2))


if __name__=='__main__':main()
