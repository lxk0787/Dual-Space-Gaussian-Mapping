#!/usr/bin/env python3
"""Regenerate paired, failure-inclusive tables and fixed-task figures."""
import hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

OUT=Path('reports/latest/foci_hrm_cdc_free_20261016')
FOCI=Path('/runs/foci-free-controlled-20261016-v2')
PLANAR=Path('/runs/hrm-cdc-free-controlled-20261016')
HRM=Path('/runs/hrm-cdc-free-controlled-20261016-repaired')


def stats(values):
    a=np.asarray(values,float)
    return dict(n=len(a),mean=float(a.mean()),std=float(a.std(ddof=1)) if len(a)>1 else 0.,p50=float(np.median(a)),p95=float(np.percentile(a,95))) if len(a) else None


def paired(a,b,key):
    by=[]
    for task in range(6):
        diffs=[float(b[(seed,task)][key])-float(a[(seed,task)][key]) for seed in range(3)
               if key in a[(seed,task)] and key in b[(seed,task)]]
        if diffs:by.append(float(np.mean(diffs)))
    if not by:return None
    rng=np.random.default_rng(0);means=np.asarray(by)[rng.integers(0,len(by),(10000,len(by)))].mean(1)
    return dict(mean_delta=float(np.mean(by)),task_bootstrap95=np.percentile(means,[2.5,97.5]).tolist(),paired_tasks=len(by),scope='task clusters, NOT scene bootstrap; incomplete metrics conditional on both outputs')


def main():
    OUT.mkdir(parents=True,exist_ok=True);rows={};raw={};manifest=[]
    def read(path):
        manifest.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        return json.loads(path.read_text())
    for name in ('baseline','native'):
        clearance=read(FOCI/name/'clearance.json')['rows']
        clear={str(Path(x['source'])):x for x in clearance}
        key='foci-'+name;rows[key]={};raw[key]={}
        for seed in range(3):
            for task in range(6):
                path=FOCI/name/f'seed-{seed}'/f'task-{task}.json';d=read(path);c=clear[str(path)]
                raw[key][seed,task]=d
                rows[key][seed,task]=dict(solver_success=d['solver_success'],sampled_clear=c['sampled_clearance_pass'],
                    wall_s=d['elapsed_s'],goal_error=d['goal_position_error'],path_length=d['path_length_sampled'],
                    goal_success=bool(d['solver_success'] and c['sampled_clearance_pass'] and d['goal_position_error']<=.1 and d['start_position_error']<=.1),
                    minimum_clearance=c['minimum_clearance'],start_error=d['start_position_error'],goal_yaw_error=d['goal_yaw_error'])
    for method,root in [('hrm',HRM),('cdc',PLANAR)]:
        for suffix in ('base','free'):
            key=method+'-'+suffix;rows[key]={};raw[key]={}
            for seed in range(3):
                for task in range(6):
                    d=read(root/key/f'seed-{seed}'/f'task-{task}'/'result.json')
                    raw[key][seed,task]=d
                    rows[key][seed,task]={k:v for k,v in d.items() if k not in ('poses','states','controls','reference','statuses','cycle_s')}
    diagnostic=[]
    for path in sorted(PLANAR.glob('hrm-*/seed-*/task-*/result.json')):
        d=read(path)
        diagnostic.append(dict(source=str(path),**{k:v for k,v in d.items() if k!='poses'}))
    (OUT/'pre_repair_hrm_diagnostics.json').write_text(json.dumps(diagnostic,indent=2))
    for seed in range(3):
        for task in range(6):
            a,b=raw['foci-baseline'][seed,task],raw['foci-native'][seed,task]
            np.testing.assert_array_equal(a['nlp_upper_bounds'],b['nlp_upper_bounds'])
            np.testing.assert_array_equal(a['start'],b['start']);np.testing.assert_array_equal(a['goal'],b['goal'])
    sources={}
    for name in ('foci','hrm','ca_motion_planning_optimal_control'):
        root=Path('/data/external/navigation_references')/name
        sources[name]=dict(commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
            code_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for ext in ('*.py','*.cpp','*.h') for p in root.rglob(ext)})
    (OUT/'provenance.json').write_text(json.dumps(dict(upstream=sources,report_python=sys.executable,
        adaptation_commit='9179222',runtime_environment=subprocess.check_output(['/data/external/navigation_benchmarks/foci-env/bin/python','-m','pip','freeze'],text=True).splitlines(),
        geometry={name:json.loads((root/'geometry/manifest.json').read_text()) for name,root in [('foci',Path('/runs/foci-free-controlled-20261016')),('planar',PLANAR)]}),indent=2))
    aggregates={};deltas={}
    for method,data in rows.items():
        ds=list(data.values());agg=dict(n=len(ds),solver_success=sum(bool(d.get('solver_success')) for d in ds),
            sampled_clear=sum(bool(d.get('sampled_clear')) for d in ds),goal_success=sum(bool(d.get('goal_success')) for d in ds),
            errors=[dict(seed=s,task=t,error=d['error']) for (s,t),d in data.items() if 'error'in d])
        for metric in ('wall_s','goal_error','path_length','minimum_clearance','minimum_contact_value','planner_s','build_s','reference_s'):
            agg[metric]=stats([d[metric] for d in ds if metric in d])
        agg['repeat_mean_wall_s']=stats([np.mean([d['wall_s'] for (s,t),d in data.items() if s==seed and 'wall_s'in d]) for seed in range(3)])
        if method.startswith('cdc'):
            agg['cycle_s']=stats([v for d in raw[method].values() for v in d.get('cycle_s',[])])
        if method.startswith('foci'):
            agg['goal_position_only_counts']={str(e):sum(d.get('goal_error',np.inf)<=e for d in ds) for e in (.1,.5,1.)}
        aggregates[method]=agg
    for method,a,b in [('foci','foci-baseline','foci-native'),('hrm','hrm-base','hrm-free'),('cdc','cdc-base','cdc-free')]:
        deltas[method]={key:paired(rows[a],rows[b],key) for key in ('goal_success','wall_s','goal_error','path_length')}
        common=[idx for idx in rows[a] if rows[a][idx].get('goal_success') and rows[b][idx].get('goal_success')]
        deltas[method]['common_success_count']=len(common)
        deltas[method]['common_success_path_delta']=stats([rows[b][idx]['path_length']-rows[a][idx]['path_length'] for idx in common])
    for name,data in [('aggregate',aggregates),('paired',deltas),('manifest',manifest),('scene_wise',{m:[dict(seed=s,task=t,**d) for (s,t),d in ds.items()] for m,ds in rows.items()})]:
        (OUT/(name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    fig,axs=plt.subplots(1,3,figsize=(14,4))
    for ax,(title,keys) in zip(axs,[('FOCI (MUMPS)',['foci-baseline','foci-native']),('HRM2D (repair)',['hrm-base','hrm-free']),('CDC CasADi MPC',['cdc-base','cdc-free'])]):
        x=np.arange(2);ax.bar(x-.2,[aggregates[k]['solver_success']/18 for k in keys],.2,label='Solver')
        ax.bar(x,[aggregates[k]['sampled_clear']/18 for k in keys],.2,label='Sample clear')
        ax.bar(x+.2,[aggregates[k]['goal_success']/18 for k in keys],.2,label='Start+goal+clear')
        ax.set_xticks(x);ax.set_xticklabels(['Base','+ native free']);ax.set_ylim(0,1.1);ax.set_title(title);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(OUT/'success.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(14,4))
    for ax,(title,keys) in zip(axs,[('FOCI query',['foci-baseline','foci-native']),('HRM query incl failures',['hrm-base','hrm-free']),('CDC entire closed loop',['cdc-base','cdc-free'])]):
        for i,key in enumerate(keys):
            vals=[d['wall_s'] for d in rows[key].values() if 'wall_s'in d]
            ax.boxplot(vals,positions=[i]);ax.set_title(title+' (s)')
        ax.set_xticks([0,1]);ax.set_xticklabels(['Base','+ native free'])
    fig.tight_layout();fig.savefig(OUT/'timing.png',dpi=160);plt.close(fig)
    free=np.load(PLANAR/'geometry/free_geometry.npz')
    for method in ('hrm','cdc'):
        fig,axs=plt.subplots(2,6,figsize=(21,8))
        for row,suffix in enumerate(('base','free')):
            for task in range(6):
                ax=axs[row,task]
                for x,y,w,h in [(3,3,1,4),(6.5,6,2,4)]:ax.add_patch(Ellipse((x,y),w,h,color='tomato',alpha=.7))
                if row:
                    # projected ellipsoids for visualization only; planner uses exact slice.
                    for mean,cov in zip(free['means'][::8],free['covariances'][::8]):
                        val,vec=np.linalg.eigh(cov[:2,:2]);angle=np.degrees(np.arctan2(vec[1,1],vec[0,1]))
                        ax.add_patch(Ellipse(mean[:2],2*np.sqrt(val[1]),2*np.sqrt(val[0]),angle=angle,fill=False,edgecolor='green',alpha=.12))
                d=raw[method+'-'+suffix][0,task];p=np.asarray(d.get('poses',[]))
                if len(p):ax.plot(p[:,0],p[:,1],color='blue',lw=1.5)
                ax.set_title(f'{method} {suffix} task {task}\npass={d.get("goal_success",False)}',fontsize=9)
                ax.set_xlim(0,10);ax.set_ylim(-1,11);ax.set_aspect('equal')
        fig.suptitle('All fixed tasks, seed 0. Red: obstacles; green: projected native free ellipsoids (subset)')
        fig.tight_layout();fig.savefig(OUT/(method+'_trajectories.png'),dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,6,figsize=(21,8))
    from plyfile import PlyData
    from scipy.spatial.transform import Rotation
    ply=PlyData.read('/data/external/navigation_benchmarks/stonehenge/foci_official.ply')['vertex']
    occupied_means=20*np.array([ply[k] for k in ('x','y','z')],float).T[::500]
    axes=20*np.exp(np.array([ply['scale_'+str(k)] for k in range(3)],float).T[::500])
    rotation=Rotation.from_quat(np.array([ply['rot_'+str(k)] for k in (1,2,3,0)],float).T[::500]).as_matrix()
    occupied_cov=(rotation*axes[:,None,:]**2)@rotation.swapaxes(1,2)
    for row,name in enumerate(('baseline','native')):
        for task in range(6):
            ax=axs[row,task];d=raw['foci-'+name][0,task];p=np.asarray(d['samples'])
            for mean,cov in zip(occupied_means,occupied_cov):
                val,vec=np.linalg.eigh(cov[:2,:2]);angle=np.degrees(np.arctan2(vec[1,1],vec[0,1]))
                ax.add_patch(Ellipse(mean[:2],2*np.sqrt(max(val[1],0)),2*np.sqrt(max(val[0],0)),angle=angle,fill=False,edgecolor='red',alpha=.25))
            free=np.load('/runs/foci-free-controlled-20261016/geometry/free_geometry.npz')
            for mean,cov in zip(free['means'][::10],free['covariances'][::10]):
                val,vec=np.linalg.eigh(cov[:2,:2]);angle=np.degrees(np.arctan2(vec[1,1],vec[0,1]))
                ax.add_patch(Ellipse(mean[:2],2*np.sqrt(val[1]),2*np.sqrt(val[0]),angle=angle,fill=False,edgecolor='green',alpha=.2))
            ax.plot(p[:,0],p[:,1]);ax.scatter(*d['start'][:2],marker='o');ax.scatter(*d['goal'][:2],marker='*',s=80)
            ax.set_title(f'{name} task {task}\ngoal error={d["goal_position_error"]:.2f}',fontsize=9)
            ax.set_xlim(-9,9);ax.set_ylim(-9,9);ax.set_aspect('equal')
    fig.suptitle('FOCI: XY projection, seed 0; red source occupied splats / green native free (subsets), NOT safety certificates')
    fig.tight_layout();fig.savefig(OUT/'foci_trajectories.png',dpi=160);plt.close(fig)
    table=['|实现|求解成功|采样无碰撞|起终点≤0.1且采样安全|平均耗时(s)|P95(s)|平均终点误差|',
           '|---|---:|---:|---:|---:|---:|---:|']
    for method,d in aggregates.items():
        elapsed=d['wall_s'];err=d['goal_error']
        table.append(f'|{method}|{d["solver_success"]}/18|{d["sampled_clear"]}/18|{d["goal_success"]}/18|{elapsed["mean"]:.3f}|{elapsed["p95"]:.3f}|'+(f'{err["mean"]:.4f}' if err else 'NA')+'|')
    text='''# FOCI / HRM / CDC + 原生 GMMap 自由椭球：完整受控批次

## 结论与适用范围

这轮完成的是两条协议下各自 baseline/+free 的机制对照，**不是三篇论文完整复现，也不是跨方法同任务总排名**。
FOCI使用官方Stonehenge资产和6任务；HRM/CDC使用CDC几何的共同6任务。
每项6个唯一任务×3重复，保留所有失败。只有两个场景/轨道，不能报告多场景泛化或虚构scene bootstrap CI。
任务内配对bootstrap在 paired.json；重复均值标准差、P50/P95在aggregate.json。

本轮不支持“增加free即可普遍提升导航指标”：FOCI变慢，HRM增强未通过验证，CDC也存在安全性退化。
最终推荐仍是保留已验证的Splat-Nav受控结果，不把新扩展纳入优于基线的主结论。

## 完整指标

'''+ '\n'.join(table)+'''

注意：FOCI是一次规划查询；HRM包括失败的30秒预算；CDC是整个闭环MPC的总耗时。
三者时间不能横向排名。CDC每控制周期统计另存aggregate.json的cycle_s。
goal_error对有输出的轨迹统计，HRM未返回路径记失败而非误差0；共同成功任务长度对比见paired.json。
FOCI场景单位未经米制标定；0.1目标门限是本项目诊断，不是论文宣称的阈值。
FOCI目标朝向误差逐任务保留，但主成功门限目前只约束位置，不能称SE(3)姿态任务成功。

## 具体实现与问题

### FOCI

- 官方Warp卷积/轨迹NLP保留；**初始化fit和主NLP两处**MA27换MUMPS，标记求解器适配。
- 历史只替换主NLP的MUMPS结果废止作主对照：初始化可能Invalid_Option却返回数值。
- 自由支撑只降低A*边中点代价，启发式同步缩放；不修改障碍、目标代价或NLP约束。
- 官方把最后一个加速度上界设置为A*长度。本轮两组都保留**baseline**长度，报告脚本逐任务断言上界完全一致。
- 加强版额外做一次初始化，两次成本均计入，因此更慢；路径偏好不等于目标跟踪能力。
- 软目标、软障碍以及有限迭代不保证准确到达；采样无碰撞不能掩盖米级/场景单位级终点偏差。
- 不为了好看修改官方权重或把solver_success当到达成功。

### HRM

- 编译运行官方HRM2D扫线/C-slice/bridge核心，不是用普通PRM替代HRM。
- 上游细化numLineY翻倍后交点数组未resize，原始批次崩溃日志全部保留。
- 表中使用修复构建：两组均在sweep前setup当前数组大小，非静默修改baseline。
- 当前free增强替换区间代表点，可能损坏原有图的连通性，**不具备“只增加信息”的单调性**。
- 此适配的arena是大圆边界，而任务中心工作空间更小；返回工作空间外轨迹被共同验证拒绝。
  因此不能用低成功率评价HRM论文能力：有限空间适配、端点接入和代表点策略仍需修复验证。
- 官方enhanceFreeSegment独立排序xL/xU/xM，不能未经核验认为所有相同索引仍是原始区间配对；
  本轮代表点替换属于待淘汰原型，而非安全保证。下次应保留原节点/边并增加经过相同验证的新候选。

### CDC

- 调用官方CasADi SumEllipsoidSolver，保留差速动力学与alpha外包约束，不是acados实时配置。
- 共同参考轨迹使用项目弧长参数化（0.6单位/s），**不是官方pyvelopt**，不能声称完整闭环原样复现。
- free偏置A*可能增加绕行、尖角及跟踪困难；不保证MPC可执行性提高。
- 小于1的contact值表示当前数值分离检查没有通过；很小的穿入仍记失败，不放宽公差。
- 原约束主要在离散时刻，插值检查可能失败；后续应先区分约束残差/插值碰撞，再加相同安全余量或连续验证。

## 图表

![成功率](success.png)
![时间，三个子图计时范围不同](timing.png)
![FOCI全部任务](foci_trajectories.png)
![HRM全部任务](hrm_trajectories.png)
![CDC全部任务](cdc_trajectories.png)

所有轨迹图固定seed0全部6任务，不挑选好结果。绿椭球为原生free的XY投影，仅作可视化；
HRM实际使用z=0截面。FOCI红椭球是原PLY occupied splats的固定下采样，非GMMap重构；
CDC/HRM红椭圆是共同真值解析障碍。缺失轨迹为空图而非隐藏失败。

## 产物、复现与未完成项

- scene_wise.json：每任务每重复标量；aggregate.json：完整统计；paired.json：任务cluster 95% CI。
- manifest.json：原始产物SHA256；provenance.json：上游commit、源码hash、环境、几何元信息。
- 原始FOCI：`/runs/foci-free-controlled-20261016-v2/`，几何在无v2目录。
- 原始HRM/CDC：`/runs/hrm-cdc-free-controlled-20261016/`；修复HRM：`/runs/hrm-cdc-free-controlled-20261016-repaired/`。
- 早期初始化导入失败保留在`/runs/foci-free-controlled-20261016/native-0.log`，没有覆盖或混入正式数值。
- 复现命令及协议：`docs/82_FOCI_HRM_CDC原生自由椭球受控扩展.md`。
- 本报告命令：`PYTHONPATH=src /data/external/navigation_benchmarks/foci-env/bin/python scripts/report-foci-hrm-cdc-controlled.py`。
- 验证：1531 passed / 2 skipped；GMMap CPU ctest 4/4。跳过项为主环境缺clarabel及显式CUDA投影开关。

尚未完成：官方MA27/官方acados+pyvelopt全配置复现、共同3D机器人任务的HRM3D扩展、
连续全轨迹/真实世界安全证明、所有论文场景、多场景统计、可证明不退化的free增强。
本次完整批处理完成不等于这些研究目标完成；不能把上述表格直接包装为已全面超越原论文。
'''
    (OUT/'README.md').write_text(text)
    images=['success.png','timing.png','foci_trajectories.png','hrm_trajectories.png','cdc_trajectories.png']
    (OUT/'gallery.html').write_text('<meta charset="utf-8"><title>FOCI HRM CDC controlled</title><h1>受控扩展：全部任务与负结果</h1><p>详细协议与限制见 README.md；不是完整论文复现。</p>'+''.join(f'<h2>{name}</h2><img style="max-width:100%" src="{name}">' for name in images))
    print(json.dumps(aggregates,indent=2))


if __name__=='__main__':main()
