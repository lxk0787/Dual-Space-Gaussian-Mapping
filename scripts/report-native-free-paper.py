#!/usr/bin/env python3
"""Report the official planner/native-free paired experiment, including failures."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/stonehenge-native-free-20261015/full'))
    p.add_argument('--out',type=Path,default=Path('reports/latest/official_native_free_20261015'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    packets={};sources={};rows=[];reference=None
    for method in ('baseline','grid','native'):
        for seed in (0,1,2):
            run=a.root/(method+'-seed'+str(seed));path=run/'results.json';d=json.loads(path.read_text())
            clearpath=run/'clearance.json';clear=json.loads(clearpath.read_text())
            assert d['complete'] and len(d['rows'])==100 and len(clear['rows'])==100
            assert clear['source_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
            c=d['config'];contract={k:c[k] for k in ('asset_sha256','robot','bounds','resolution','starts','goals','upstream_commit','device','method')}
            if reference is None:reference=contract
            assert contract==reference,'protocol mismatch'
            for f in (path,clearpath):sources[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
            per=[]
            for r,v in zip(d['rows'],clear['rows']):
                assert r['trial']==v['trial']
                item=dict(**r,**{k:x for k,x in v.items() if k not in r})
                item['seed_segments']=max(0,len(r.get('path',[]))-1)
                item['trajectory_max_z']=float(np.asarray(r['traj'])[:,2].max()) if r['feasible'] else None
                per.append(item)
            packets[(method,seed)]=dict(source=d,rows=per)
            rows.append(dict(method=method,seed=seed,tasks=100,solver_success=sum(r['feasible'] for r in per),
                sampled_clear_success=sum(r['sampled_safe'] for r in per),
                mean_query_s=float(np.mean([r['wall_s'] for r in per])),p50_query_s=float(np.median([r['wall_s'] for r in per])),p95_query_s=float(np.percentile([r['wall_s'] for r in per],95)),
                planner_build_s=d['build_s'],free_graph_build_s=d['free_graph_build_s'],peak_rss_bytes=d['peak_rss_bytes'],
                native_hits=d['free_seed_hits'],native_fallbacks=d['free_seed_fallbacks'],
                optimizer_fallbacks=sum(r.get('optimizer_fallback',False) for r in per),
                all_tasks=[{k:v for k,v in r.items() if k not in ('traj','path','polytopes','safety_margin')} for r in per]))
    geometry=json.loads((a.root.parent/'geometry/manifest.json').read_text());summary={}
    for method in ('baseline','grid','native'):
        rr=[r for r in rows if r['method']==method];allrows=[t for r in rr for t in r['all_tasks']]
        good=[r for r in allrows if r['sampled_safe']]
        raw=[packets[(method,s)]['source'] for s in (0,1,2)]
        summary[method]=dict(tasks=300,unique_task_pairs=100,solver_success=sum(r['feasible'] for r in allrows),
            sampled_clear_success=len(good),query_mean_s=float(np.mean([r['wall_s'] for r in allrows])),
            query_p50_s=float(np.median([r['wall_s'] for r in allrows])),query_p95_s=float(np.percentile([r['wall_s'] for r in allrows],95)),
            repeat_mean_query_std_s=float(np.std([r['mean_query_s'] for r in rr])),
            planner_build_mean_s=float(np.mean([r['build_s'] for r in raw])),free_graph_build_mean_s=float(np.mean([r['free_graph_build_s'] for r in raw])),
            native_geometry_build_s=geometry['build_s'] if method=='native' else 0.,
            mean_path_length=float(np.mean([r['path_length_scene_units'] for r in good])) if good else None,
            mean_goal_error=float(np.mean([r['goal_error_scene_units'] for r in good])) if good else None,
            mean_seed_segments=float(np.mean([r['seed_segments'] for r in good])) if good else None,
            mean_polytopes=float(np.mean([r['num_polytopes'] for r in good])) if good else None,
            mean_trajectory_max_z=float(np.mean([r['trajectory_max_z'] for r in good])) if good else None,
            min_sample_clearance=min((r['minimum_clearance_scene_units'] for r in good),default=None),
            peak_rss_bytes=max(r['peak_rss_bytes'] for r in raw),
            timing_breakdown={key:float(np.mean([r.get(key,0.) for r in allrows])) for key in ('times_astar','times_collision_set','times_polytope','times_opt')})
        v=summary[method];v['amortized_100_query_s']=v['query_mean_s']+(v['planner_build_mean_s']+v['free_graph_build_mean_s']+v['native_geometry_build_s'])/100
    paired=[]
    for seed in (0,1,2):
        for x,y in zip(packets[('baseline',seed)]['rows'],packets[('native',seed)]['rows']):
            paired.append(dict(seed=seed,trial=x['trial'],both_clear=x['sampled_safe'] and y['sampled_safe'],
                query_delta_s=y['wall_s']-x['wall_s'],base_query_s=x['wall_s'],native_query_s=y['wall_s'],
                path_delta=(y['path_length_scene_units']-x['path_length_scene_units']) if x['sampled_safe'] and y['sampled_safe'] else None,
                success_delta=int(y['sampled_safe'])-int(x['sampled_safe'])))
    rng=np.random.RandomState(0);boot={}
    for key in ('query_delta_s','success_delta'):
        # Cluster repeats by task; never pretend 300 independent tasks/scenes.
        values=np.array([np.mean([r[key] for r in paired if r['trial']==i]) for i in range(100)])
        samples=values[rng.randint(0,100,(10000,100))].mean(1)
        boot[key]=dict(mean=float(values.mean()),task_cluster_bootstrap95=np.percentile(samples,[2.5,97.5]).tolist())
    good=[r['path_delta'] for r in paired if r['both_clear']]
    result=dict(summary=summary,paired_task_bootstrap=boot,paired_path_mean_delta=float(np.mean(good)) if good else None,
        protocol=reference,geometry=geometry,scene_count=1,scene_bootstrap95=None,
        limitations=['synthetic depth observations','CPU adapted timing fences','sampled model clearance, not physical GT or continuous proof','100 distinct tasks with three repeats; one scene','shared server timing, not exclusive hardware'],sources=sources)
    for name,value in [('aggregate',result),('scene_wise',rows),('paired',paired)]:
        (a.out/(name+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    names=['Official Splat-Plan','+ derived grid free','+ native GMMap free']
    fig,ax=plt.subplots(1,3,figsize=(13,4))
    ax[0].bar(names,[summary[m]['sampled_clear_success']/300 for m in ('baseline','grid','native')]);ax[0].set_ylabel('Sampled-clear success rate')
    ax[1].bar(names,[summary[m]['query_mean_s'] for m in ('baseline','grid','native')]);ax[1].set_ylabel('Mean full query (s), CPU')
    ax[2].bar(names,[summary[m]['amortized_100_query_s'] for m in ('baseline','grid','native')]);ax[2].set_ylabel('With measured setup / 100 (s/query)')
    for axis in ax:axis.tick_params(axis='x',rotation=15)
    fig.tight_layout();fig.savefig(a.out/'metrics.png',dpi=160);plt.close(fig)
    geometry_file=a.root.parent/'geometry/free_geometry.npz';g=np.load(geometry_file)
    from gmmapro.navigation.native_geometry import load_geometry_map
    native_map=load_geometry_map(a.root.parent/'geometry/map.gmmap')
    occupied=native_map.query_components(np.full(3,-1e5,np.float32),np.full(3,1e5,np.float32),True)
    occupied=[r for r in occupied if r['covariance_factor_valid']]
    occ_means=[np.asarray(r['mean'])/geometry['unit_scale'] for r in occupied]
    occ_covs=[np.asarray(r['covariance_factor'],float)@np.asarray(r['covariance_factor'],float).T/geometry['unit_scale']**2 for r in occupied]
    del native_map
    # Predetermined task IDs, not cherry-picked successful examples.
    for index in (0,25,50,75):
        fig,axes=plt.subplots(2,1,figsize=(10,11))
        for axis in axes:
            for mean,cov in zip(occ_means,occ_covs):
                val,vec=np.linalg.eigh(cov[:2,:2]);angle=np.degrees(np.arctan2(vec[1,-1],vec[0,-1]))
                axis.add_patch(Ellipse(mean[:2],2*np.sqrt(val[-1]),2*np.sqrt(val[0]),angle=angle,fill=False,edgecolor='#d73027',alpha=.4,lw=.7))
            for mean,cov in zip(g['means'],g['covariances']):
                val,vec=np.linalg.eigh(cov[:2,:2]);angle=np.degrees(np.arctan2(vec[1,-1],vec[0,-1]))
                axis.add_patch(Ellipse(mean[:2],2*np.sqrt(val[-1]),2*np.sqrt(val[0]),angle=angle,fill=False,edgecolor='#009e73',alpha=.13,lw=.5))
            axis.set_xlim(-.6,.5);axis.set_ylim(-.55,.5);axis.set_aspect('equal');axis.set_xlabel('x (normalized scene units)');axis.set_ylabel('y')
        for method,color in [('baseline','#0072b2'),('native','#d55e00')]:
            r=packets[(method,0)]['rows'][index]
            if r['feasible']:
                xyz=np.asarray(r['traj']);axes[0].plot(xyz[:,0],xyz[:,1],color=color,label=method)
            seed=np.asarray(r.get('path',[]))
            if len(seed):axes[1].plot(seed[:,0],seed[:,1],color=color,label=method+' seed')
        axes[0].set_title('Fixed task '+str(index)+': official output + native free ellipsoids (XY projection)')
        axes[1].set_title('Initializer comparison; free proposals never replace collision checking')
        for axis in axes:axis.legend()
        fig.tight_layout();fig.savefig(a.out/('task_'+str(index)+'.png'),dpi=150);plt.close(fig)
    fig=plt.figure(figsize=(11,8));axis=fig.add_subplot(111,projection='3d')
    u=np.linspace(0,2*np.pi,16);v=np.linspace(0,np.pi,9)
    unit=np.stack([np.outer(np.cos(u),np.sin(v)),np.outer(np.sin(u),np.sin(v)),np.outer(np.ones_like(u),np.cos(v))],-1)
    for means,covs,color,limit in [(g['means'],g['covariances'],'#009e73',80),(occ_means,occ_covs,'#d73027',120)]:
        for idx in np.linspace(0,len(means)-1,min(limit,len(means)),dtype=int):
            val,vec=np.linalg.eigh(covs[idx]);xyz=unit@(vec*np.sqrt(val)).T+means[idx]
            axis.plot_wireframe(xyz[:,:,0],xyz[:,:,1],xyz[:,:,2],color=color,alpha=.16,linewidth=.4)
    for method,color in [('baseline','#0072b2'),('native','#d55e00')]:
        r=packets[(method,0)]['rows'][0]
        if r['feasible']:
            xyz=np.asarray(r['traj']);axis.plot(xyz[:,0],xyz[:,1],xyz[:,2],color=color,lw=2,label=method)
    axis.set_xlabel('x');axis.set_ylabel('y');axis.set_zlabel('z (all normalized units)');axis.legend()
    axis.set_title('Task 0 + native occupied/free 1-sigma ellipsoids (display subsample)')
    fig.tight_layout();fig.savefig(a.out/'native_geometry_3d.png',dpi=160);plt.close(fig)
    text='# 官方 Splat-Nav + 原生 GMMap 自由椭球：受控对照\n\n'
    text+='同一官方Stonehenge dense、116446障碍Gaussian、100固定任务×3重复；CPU 4线程串行运行。唯一方法变化是原生自由椭球引导初始化，缺覆盖/失败回退官方A*，下游碰撞集合/走廊/QP不变。\n\n'
    text+='grid组是公共官方网格派生free球的额外机制对照，不是原生GMMap；三组必须分清，不能把grid组收益归因于原生椭球。\n\n'
    text+='|方法|求解成功/300|采样净空通过/300|查询均值s|P50/P95 s|含已计时预处理摊销s|共同协议成功路径均长|\n|---|---:|---:|---:|---:|---:|---:|\n'
    for method,v in summary.items():text+=f"|{method}|{v['solver_success']}|{v['sampled_clear_success']}|{v['query_mean_s']:.4f}|{v['query_p50_s']:.4f}/{v['query_p95_s']:.4f}|{v['amortized_100_query_s']:.4f}|{v['mean_path_length']}|\n"
    text+='\n长度与净空均为官方归一化单位，不是米。不同成功集长度不能直接排名；共同成功任务平均长度差为 '+str(result['paired_path_mean_delta'])+'。\n'
    text+='\n## 收益和代价归因\n\n'
    text+='|方法|平均初始化线段数|平均走廊数|A*或free初始化s|碰撞集合s|走廊s|QP s|\n|---|---:|---:|---:|---:|---:|---:|\n'
    for method,r in summary.items():
        t=r['timing_breakdown'];text+=f"|{method}|{r['mean_seed_segments']:.2f}|{r['mean_polytopes']:.2f}|{t['times_astar']:.4f}|{t['times_collision_set']:.4f}|{t['times_polytope']:.4f}|{t['times_opt']:.4f}|\n"
    text+='\n主收益不只来自A*：初始化路径改变了官方后端需要处理的碰撞集合及走廊。路径增长也必须作为代价报告；3D绕行/抬升是原论文球机器人任务允许的自由度，不能迁移声称地面车辆同样可行。\n'
    text+='\n几何来自32个预设合成深度视角，实际GMMap积分生成 '+str(geometry['occupied_components'])+' occupied / '+str(geometry['free_components'])+' free，地图 '+str(geometry['map_bytes'])+' 字节，生成耗时 '+str(geometry['build_s'])+' 秒。该额外成本已计入每100次查询摊销。不是原始实测RGB-D场景，不是把网格包装为原生自由椭球。\n'
    text+='\naggregate.json含分阶段时间、目标误差、最小采样净空、峰值RSS、逐任务配对bootstrap。scene_wise.json包含三重复的逐任务指标、失败与官方距离审计；完整轨迹和走廊保留在sources指向的/runs原文件。这里只有一个场景，scene-bootstrap不适用。没有连续/真实世界安全或室外全面优越结论。\n'
    text+='\n分阶段耗时来自最终返回的求解记录；总wall时间还包含可能失败的初始化/优化重试，不能简单用分阶段之和替代。peak RSS为各规划进程，不含独立合成观测建图进程。本适配仍保留官方占据网格，因此0.53MB是额外原生地图大小，不是整个规划器总内存或对官方内存的节省。\n'
    text+='\n预处理摊销包括已计时的官方网格构建、自由图构建和原生合成观测建图；不含所有组共有的Python启动与官方checkpoint加载，因此不是完整进程启动到退出的端到端时间。\n'
    text+='\n可视化固定task 0/25/50/75，无按效果选图。绿色/红色为原生free/occupied椭球1σ的XY投影，不是安全走廊边界。红色原生occupied仅作观测地图展示，实际碰撞仍使用官方全部116446个Gaussian，未以这330个原生组件替换。\n'
    (a.out/'README.md').write_text(text)
    (a.out/'gallery.html').write_text('<meta charset="utf-8"><h1>Official Splat-Nav + native GMMap free</h1>'+''.join('<img style="max-width:100%" src="'+n+'.png">' for n in ['metrics','native_geometry_3d','task_0','task_25','task_50','task_75']))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
