#!/usr/bin/env python3
"""Two separate experiment tables: native full-map routes and official Stonehenge."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

ROOT=Path(__file__).resolve().parents[1]
GLOBAL=Path('/runs/global-ellipsoid-navigation-20261013')
PAPER=Path('/runs/stonehenge-official-20261013/full')
OUT=ROOT/'reports/latest/navigation_longrange_paper_20261013'
METHODS=['splatplan','sfc-1','sfc-2','splatplan-free-seed']


def read(p):return json.loads(Path(p).read_text())
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def avg(v):return float(np.mean(v)) if len(v) else None
def fmt(v):return '—' if v is None else '%.3f'%v
def record(p):
    p=Path(p);return dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def report():
    OUT.mkdir(parents=True,exist_ok=True)
    if not (PAPER/'queue_complete.json').exists() or not (PAPER/'clearance_complete.json').exists():raise ValueError('paper jobs/audit incomplete')
    sources=[];global_rows=[];components=[];global_records=[]
    for scene in ['kitti360-0000','semantickitti-0008']:
        p=GLOBAL/scene/'complete.json';d=read(p);assert d['complete'];sources.append(record(p))
        dest=OUT/scene;dest.mkdir(exist_ok=True)
        for name in ['assets.json','resolved_config.json']:shutil.copy2(GLOBAL/scene/name,dest/name)
        save(dest/'raw_artifacts.json',dict(complete=record(p),tasks=record(GLOBAL/scene/'tasks.json'),
            note='Full paths/tasks remain under /runs; report stores scene-wise and per-bin metrics.'))
        global_records += [dict(x,scene=scene) for x in d['rows']]
        signature=None
        for method in d['config']['methods']:
            rr=[r for r in d['rows'] if r['method']==method]
            assert len(rr)==120
            sig=[(r['seed'],r['query'],r['start'],r['goal']) for r in rr]
            if signature is None:signature=sig
            assert signature==sig
            builds=[b for b in d['builds'] if b['method']==method]
            for b in builds:
                other=next(x for x in d['builds'] if x['seed']==b['seed'] and x['method']!=method);assert b['nodes']==other['nodes']
                g=np.load(GLOBAL/scene/('%s-s%d.npz'%(method,b['seed'])));e=g['edges'];n=len(g['nodes'])
                graph=csr_matrix((e[:,2],(e[:,0].astype(int),e[:,1].astype(int))),shape=(n,n))
                k,labels=connected_components(graph);size=np.bincount(labels);largest=np.argmax(size)
                components.append(dict(scene=scene,method=method,seed=b['seed'],nodes=n,connected_components=k,
                    largest_nodes=int(size[largest]),largest_component_aabb_diagonal_m=float(np.linalg.norm(np.ptp(g['nodes'][labels==largest],axis=0)))))
            for group in [None,0,1,2,3]:
                r=rr if group is None else [x for x in rr if x['distance_bin']==group];ok=[x for x in r if x['success']]
                latency=[x['planning_s'] for x in r if x['status']=='ready']
                global_rows.append(dict(scene=scene,method=method,distance_bin=group,requested=len(r),ready=sum(x['status']=='ready' for x in r),
                    successes=len(ok),success_rate=len(ok)/len(r),failure_reasons=dict(Counter(x['reason'] for x in r if not x['success'])),
                    path_length_m=avg([x['path_length_m'] for x in ok]),max_path_length_m=max([x['path_length_m'] for x in ok],default=None),
                    query_mean_s=avg(latency),query_p95_s=float(np.percentile(latency,95)) if latency else None,
                    build_mean_s=avg([x['build_s'] for x in builds]),sampling_mean_s=avg([x['sampling']['seconds'] for x in builds]),
                    graph_bytes_mean=avg([x['graph_bytes'] for x in builds]),
                    seed_success_rates=[avg([int(x['success']) for x in r if x['seed']==s]) for s in (0,1,2)]))
    paper_rows=[];paper_records=[];paper_packets={}
    for method in METHODS:
        for seed in (0,1,2):
            folder=PAPER/('%s-s%d'%(method,seed));d=read(folder/'results.json');audit=read(folder/'clearance.json')
            assert d['complete'] and d['full_official_task_count'] and len(d['rows'])==100
            assert audit['source_sha256']==record(folder/'results.json')['sha256']
            base=read(PAPER/'splatplan-s0/resolved_config.json')
            for key in ['asset_sha256','starts','goals','robot','bounds','resolution','upstream_commit']:assert base[key]==d['config'][key]
            rows=d['rows'];safe=audit['rows'];ok=[x for x in rows if x['feasible']]
            keys=['trial','feasible','failure','wall_s','path_length_scene_units','start_projection_error_scene_units','goal_error_scene_units','times_astar','times_collision_set','times_polytope','times_ellipsoid','times_opt']
            for r,a in zip(rows,safe):
                assert r['trial']==a['trial']
                paper_records.append(dict(method=method,seed=seed,**{k:r[k] for k in keys if k in r},
                    sampled_safe=a['sampled_safe'],minimum_clearance_scene_units=a['minimum_clearance_scene_units']))
            paper_rows.append(dict(method=method,seed=seed,requested=100,feasible=len(ok),sampled_safe=sum(x['sampled_safe'] for x in safe),
                mean_plan_s=avg([r['wall_s'] for r in rows]),p95_plan_s=float(np.percentile([r['wall_s'] for r in rows],95)),
                success_only_mean_plan_s=avg([r['wall_s'] for r in ok]),path_length_scene_units=avg([r['path_length_scene_units'] for r in ok]),
                mean_min_clearance_scene_units=avg([r['minimum_clearance_scene_units'] for r in safe if r['feasible']]),
                worst_min_clearance_scene_units=min([r['minimum_clearance_scene_units'] for r in safe if r['feasible']],default=None),
                mean_goal_error_scene_units=avg([r['goal_error_scene_units'] for r in ok]),
                build_s=d['build_s'],free_graph_build_s=d['free_graph_build_s'],
                amortized_build_and_query_s=(d['build_s']+d['free_graph_build_s']+sum(r['wall_s'] for r in rows))/100,
                free_seed_hits=d['free_seed_hits'],failures=dict(Counter(r.get('failure','unknown') for r in rows if not r['feasible']))))
            sources += [record(folder/'results.json'),record(folder/'clearance.json')]
            paper_packets[method,seed]=d
    aggregate=[]
    for method in METHODS:
        rr=[r for r in paper_rows if r['method']==method]
        fields=['mean_plan_s','path_length_scene_units','mean_min_clearance_scene_units','build_s','free_graph_build_s','amortized_build_and_query_s']
        aggregate.append(dict(method=method,requested=sum(x['requested'] for x in rr),feasible=sum(x['feasible'] for x in rr),
            sampled_safe=sum(x['sampled_safe'] for x in rr),seed_mean={k:avg([x[k] for x in rr if x[k] is not None]) for k in fields},
            seed_std={k:float(np.std([x[k] for x in rr if x[k] is not None],ddof=1)) for k in fields},
            scene_bootstrap_95_ci=None,reason='one scene, repeated fixed 100 tasks; cannot estimate across-scene generalization CI'))
    paired=[]
    for method in METHODS[1:]:
        deltas=[];gained=lost=0
        for seed in (0,1,2):
            a=[r for r in paper_records if r['method']=='splatplan' and r['seed']==seed];b=[r for r in paper_records if r['method']==method and r['seed']==seed]
            for x,y in zip(a,b):
                gained+=int(y['sampled_safe'] and not x['sampled_safe']);lost+=int(x['sampled_safe'] and not y['sampled_safe'])
                if x['sampled_safe'] and y['sampled_safe']:
                    deltas.append((y['wall_s']-x['wall_s'],y['path_length_scene_units']-x['path_length_scene_units']))
        paired.append(dict(reference='splatplan',method=method,common_sampled_safe=len(deltas),gained=gained,lost=lost,
            mean_paired_time_delta_s=avg([x[0] for x in deltas]),mean_paired_length_delta_scene_units=avg([x[1] for x in deltas])))
    rng=np.random.RandomState(20261013);global_aggregate=[]
    for method in ['corridor_uniform_prm','free_interior_prm']:
        v=np.array([r['success_rate'] for r in global_rows if r['method']==method and r['distance_bin'] is None])
        boot=v[rng.randint(0,len(v),(10000,len(v)))].mean(1)
        global_aggregate.append(dict(method=method,scene_macro_mean=float(v.mean()),scene_std=float(v.std(ddof=1)),scene_bootstrap_95_ci=np.percentile(boot,[2.5,97.5]).tolist()))
    for name,data in [('global_scene_wise',global_rows),('global_graph_components',components),('global_aggregate',global_aggregate),('paper_seed_wise',paper_rows),
                      ('paper_trial_metrics',paper_records),('paper_aggregate',aggregate),('paper_paired',paired)]:save(OUT/(name+'.json'),data)
    plot(global_rows,global_records,paper_packets,aggregate)
    diagnosis_lines=connectivity_report()
    lines=['# 百米级完整地图与官方 Stonehenge 规划实验','',
           '这是两张不同协议的表，不把归一化 Stonehenge 坐标当米，也不把其自由球辅助机制当作已经成功的原生 GMMap 导航。',
           '## A. 原生 GMMap：完整地图 30–500 m','',
           '两个完整冻结地图，不再截取局部窗口。每方法每场景 4 距离层 × 10 对 × seeds 0/1/2 = 120 次请求。',
           '共同的 512 个有效端点，不筛选连通性；两组实际节点数均为每次 2048，统一 kNN=20、边长上限30 m、机器人及碰撞检查。',
           '控制变量仅为节点提议：轨迹走廊体积均匀采样 vs 原生自由椭球内部采样。两组均采用同一已知自由域限制。','',
           '| 场景 | 方法 | 成功/请求 | 30–60 / 60–120 / 120–250 / 250–500 m 成功数（每档30） | 最长成功路径 m |',
           '|---|---|---:|---|---:|']
    for r in [r for r in global_rows if r['distance_bin'] is None]:
        bins=[x['successes'] for x in global_rows if x['scene']==r['scene'] and x['method']==r['method'] and x['distance_bin'] is not None]
        lines.append('| %s | %s | %d/120 | %s | %s |'%(r['scene'],r['method'],r['successes'],' / '.join(map(str,bins)),fmt(r['max_path_length_m'])))
    lines+=['','负结果完整保留：起终点合法不代表整体自由域连通。图碎片化统计见 global_graph_components.json；',
            '不能仅根据2048节点图不连通断言真实环境不可达，也不能据此宣称原生自由椭球已带来优势。',
            '原生非 SPD 组件数在 assets.json 中逐场景记录；当前检查只相对于可用 SPD 子集，**不是物理安全保证**。','',
            *diagnosis_lines,
            '## B. 官方 Splat-Nav Stonehenge checkpoint + 官方任务规则','',
            '作者 Google Drive 的 step-000029999.ckpt（116446 Gaussians），不使用 FOCI 处理后的 PLY 替代正式评测。',
            '直接读出原 checkpoint 的 means/quats/exp(scales)/sigmoid(opacity)，与官方加载语义相同，不过滤几何，不重训。',
            '其余规划器代码未修改：官方半径 .01，vmax/amax .1，150³ 网格，6阶 Bezier，圆周+高度起伏100个对跖任务。',
            'seeds 0/1/2 重复固定100任务：300是重复运行次数，不是300个独立场景任务。',
            'SFC-1 / SFC-2 是同仓库实现的论文对照。FOCI 因 MA27 授权依赖没有运行，不伪造其数据。','',
            '| 方法 | 求解可行/300 | 采样净空通过/300 | 完整规划均时 s | 路径长度（scene units） | 平均最小净空（scene units） |',
            '|---|---:|---:|---:|---:|---:|']
    for r in aggregate:
        v=r['seed_mean'];lines.append('| %s | %d | %d | %s | %s | %s |'%(r['method'],r['feasible'],r['sampled_safe'],fmt(v['mean_plan_s']),fmt(v['path_length_scene_units']),fmt(v['mean_min_clearance_scene_units'])))
    lines+=['','增加自由单元的组只替换 seed 初始化，后面的碰撞集合、安全走廊、Bezier求解器完全相同，找不到自由图路径时回退官方 A*。',
            '自由单元是从**双方共有的官方构形空间网格**构造的内接球（椭球特例），不是 GMMap 传感器观测的自由高斯。',
            '因此它检验的是“自由单元初始化/复用”的机制潜力，不是已经证明完整 GMMap 表征优于 Splat-Nav。',
            '预处理、自由图构建与摊销分别在 paper_seed_wise.json；不能把额外构建成本隐藏到规划耗时之外。',
            '共享 GPU 上的完整查询 wall time 不含模型加载/建图/后验审计，也不是机器人端到端实时保证；seed std 不能消除其他任务负载影响。',
            '距离审计调用原 results/splat/distances.py，按论文后处理检查离散轨迹点的 signed distance−robot radius。',
            '包含跨多个随机点的全组件暴力核对；它不是整条连续 Bezier 或真实世界独立 GT 无碰撞证明。',
            '官方 create_path 会将端点吸附网格，必要时投影到可用格；每次实际目标误差在 paper_trial_metrics.json。',
            'Splat-Plan 两组使用相同端点吸附：seed0 平均目标误差约0.002578 scene units；SFC 的实现保持原始端点。官方实现差异未被隐藏或改写。',
            '归一化场景距离不能直接按米比较KITTI；只有一个官方场景，场景 bootstrap CI 留空，seed std另存。','',
            '## 数据与复现','',
            '- 官方代码：https://github.com/chengine/splatnav，原始脚本 run_splatplan.py 与 results/process_data_corridors.py。',
            '- 论文：https://arxiv.org/abs/2403.02751；与 FOCI https://arxiv.org/abs/2505.08510 的表格不混用。',
            '- 原始模型 `/data/external/navigation_benchmarks/stonehenge/`；独立环境 `splatplan-env`。',
            '- 原始全图数组、图结构、任务与路径 `/runs/global-ellipsoid-navigation-20261013/`。',
            '- 官方逐任务完整轨迹、多面体及失败 `/runs/stonehenge-official-20261013/full/`。','',
            '```bash','PYTHONPATH=src OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python scripts/run-global-ellipsoid-navigation.py --scene kitti360-0000',
            'PYTHONPATH=src OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= python scripts/run-global-ellipsoid-navigation.py --scene semantickitti-0008',
            'python scripts/run-navigation-paper-batch.py',
            'PYTHONPATH=src CUDA_VISIBLE_DEVICES=3 OPENBLAS_NUM_THREADS=1 /data/external/navigation_benchmarks/splatplan-env/bin/python scripts/audit-stonehenge-paper-clearance.py',
            'PYTHONPATH=src python scripts/report-longrange-and-paper-navigation.py','```']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    for source,name in [('/runs/navigation-longrange-pytest.log','pytest.log'),('/runs/navigation-longrange-ctest.log','ctest.log'),('/runs/splatplan-paper-environment.txt','paper_environment.txt'),('/runs/navigation-geometry-bridge-equivalence.log','geometry_bridge_equivalence.log')]:shutil.copy2(source,OUT/name)
    save(OUT/'manifest.json',dict(sources=sources,commit_parent=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        scripts=[record(ROOT/p) for p in ['scripts/run-global-ellipsoid-navigation.py','scripts/run-official-stonehenge-planners.py','scripts/run-navigation-paper-batch.py','scripts/audit-stonehenge-paper-clearance.py','scripts/audit-global-navigation-connectivity.py','scripts/report-longrange-and-paper-navigation.py']],
        modules=[record(p) for p in (ROOT/'src/gmmapro/navigation').glob('*.py')],
        tests=record('/runs/navigation-longrange-pytest.log'),cpu_ctest=record('/runs/navigation-longrange-ctest.log'),
        geometry_bridge_equivalence=record('/runs/navigation-geometry-bridge-equivalence.log'),
        source_model=record('/data/external/navigation_benchmarks/stonehenge/splatnav_step-000029999.ckpt'),
        queue=read(PAPER/'queue_complete.json'),
        connectivity_audits=[record(GLOBAL/s/'connectivity_audit.json') for s in ['kitti360-0000','semantickitti-0008']],
        clearance_device_used_this_run='CUDA_VISIBLE_DEVICES=0; main planner queue used 3; see reproduction notes',
        retained_failures=['initial dependency polytope build fixed in isolated environment; logs /runs/splatplan-dependencies-extra*.log',
        'initial runner cwd/hash bug: /runs/stonehenge-official-smoke.log','free seed float64 interface failure: /runs/stonehenge-checkpoint-free-smoke.log',
        'global sampler duplicate logging seed: /runs/global-navigation-kitti.log and global-navigation-sk.log',
        'all planner and unreachable tasks retained in results, no success-based selection']))


def connectivity_report():
    lines=['### 为什么路线图碎片化？','',
        '这里必须纠正措辞：断裂的是**当前有限采样 + 保守几何适配器产生的路线图**，不是已经证明原生 GMMap 或真实场景碎裂。',
        '本轮只读诊断：seed0 每方法固定抽取1024条不超过30 m候选边；每场景均匀抽256个相机轨迹位置。',
        '相机位置不是机器人安全GT；取消约束的图只用于归因，不作为可用路径。','',
        '| 场景 | 提议 | kNN图分量 | 限长后 | 原检查后 | 抽样边 occupied拒绝 | 抽样边 free缺口 |',
        '|---|---|---:|---:|---:|---:|---:|']
    fig,ax=plt.subplots(2,2,figsize=(14,10));summaries=[]
    for col,scene in enumerate(['kitti360-0000','semantickitti-0008']):
        p=GLOBAL/scene/'connectivity_audit.json';d=read(p);summaries.append(d)
        compact=dict(d,trajectory_samples={k:v for k,v in d['trajectory_samples'].items() if k!='raw_values'},
            methods=[{k:v for k,v in row.items() if k!='sampled_edges'} for row in d['methods']],raw_artifact=record(p))
        save(OUT/scene/p.name,compact)
        for method in d['methods']:
            c=method['sampled_edge_checks']['counts']
            lines.append('| %s | %s | %d | %d | %d | %d/1024 | %d/1024 |'%(scene,method['method'],
                method['candidate_graph_ignoring_all_collision']['components'],method['candidate_graph_length_limit_only']['components'],
                method['actual_graph']['components'],c['body_occupied_reject'],1024-c['body_free_covered']))
        for j,m in enumerate(d['methods']):
            counts=m['sampled_edge_checks']['counts'];values=[counts['raw_occupied_hit'],counts['inflation_only_reject'],
                1024-counts['raw_free_covered'],counts['erosion_only_loss']]
            ax[0,col].bar(np.arange(4)+(j-.5)*.34,values,.32,label=m['method'])
        ax[0,col].set_xticks(range(4));ax[0,col].set_xticklabels(['Raw occupied\nhit','Inflation-only\nrejection','Raw free\ncoverage gap','Erosion-only\ncoverage loss'])
        ax[0,col].set_title(scene+' | 1024 sampled edges, categories overlap');ax[0,col].legend(fontsize=7)
        g=np.load(GLOBAL/scene/'geometry.npz');pts=g['trajectory'][d['trajectory_samples']['indices']]
        axes=(0,2) if scene.startswith('semantickitti') else (0,1)
        r=d['trajectory_samples']['raw_values'];hit=np.array([x['raw_occupied_hit'] for x in r])
        a=ax[1,col];a.plot(pts[:,axes[0]],pts[:,axes[1]],c='#aaaaaa',lw=.5)
        dots=a.scatter(pts[:,axes[0]],pts[:,axes[1]],c=[x['occupancy'] for x in r],vmin=0,vmax=1,cmap='viridis',s=14)
        a.scatter(pts[hit,axes[0]],pts[hit,axes[1]],facecolors='none',edgecolors='red',s=40,lw=.7,label='inside raw occupied 2-sigma union')
        a.set_aspect('equal');a.legend(fontsize=7);a.set_title('Native occupancy at camera positions; not safety GT')
        fig.colorbar(dots,ax=a,label='native occupied/free inference')
    fig.tight_layout();fig.savefig(OUT/'connectivity_diagnosis.png',dpi=160);plt.close(fig)
    lines+=['','occupied拒绝与free缺口可以同时发生，计数不可相加。','',
        '| 场景 | 保留/原有效free组件 | 轨迹点落在occupied 2σ内 | 同时原生occupancy<0.5 |',
        '|---|---:|---:|---:|']
    for d in summaries:
        t=d['trajectory_samples'];lines.append('| %s | %d/%d | %d/256 | %d/256 |'%(d['scene'],d['body_free_retained'],d['raw_free'],
            t['checks']['counts']['raw_occupied_hit'],t['native_posterior']['raw_occupied_hit_but_native_below_half']))
    lines+=['','**主要建模问题：把 occupied Gaussian 的2σ支持直接实心化，再以 OR 取并集，不等于 GMMap 原生 occupied/free 联合推断。**',
        '原生 `computeOccupancyAndVariance` 用混合权重同时融合 free/occupied；当前规划适配器丢失这一竞争关系。',
        '另有逐free单元保守腐蚀、2048节点覆盖公里级场景与30m边长限制的影响；图不连通不能直接归咎于语义跟踪。',
        '下一步应先校准几何到规划的占据/自由风险接口，再做body swept-volume验碰；不能简单删除occupied约束、放宽sigma或以0.5点查询代替连续安全证明。','',
        '### 三分支架构中的位置','',
        '```text','深度 + 位姿 → 3D几何分支 → occupied/free地图(revision) → 几何风险/机器人构形空间 → 规划',
        '图像 → 2D掩膜 ──┐','几何投影 ───────┴→ 3D–2D跟踪融合 → 对象语言库 → 文本检索 → 接近目标点 → 规划',
        '```','',
        '纯几何规划不需要等待掩膜、实例ID或语言向量。语义支路只为目标选择与任务约束提供信息。',
        '本轮规划读取冻结几何数组；验证的是离线全图查询，不是已经实现的异步在线规划/控制器。地图revision改变后当前图需重建。','']
    return lines


def plot(rows,records,packets,aggregate):
    spec=importlib.util.spec_from_file_location('vis',ROOT/'scripts/run-ellipsoid-retrieval.py')
    visual=importlib.util.module_from_spec(spec);spec.loader.exec_module(visual)
    fig,ax=plt.subplots(2,2,figsize=(14,11))
    for j,scene in enumerate(['kitti360-0000','semantickitti-0008']):
        for k,method in enumerate(['corridor_uniform_prm','free_interior_prm']):
            rr=[r for r in rows if r['scene']==scene and r['method']==method and r['distance_bin'] is not None]
            ax[0,j].bar(np.arange(4)+(k-.5)*.35,[100*r['success_rate'] for r in rr],.34,label=method)
        ax[0,j].set_xticks(range(4));ax[0,j].set_xticklabels(['30–60','60–120','120–250','250–500']);ax[0,j].set_ylim(0,100);ax[0,j].legend(fontsize=7);ax[0,j].set_title(scene+' | endpoint distance [m]')
        g=np.load(GLOBAL/scene/'geometry.npz');axes=(0,2) if scene.startswith('semantickitti') else (0,1)
        for kind,color in [('occupied','#777777'),('free','#88b8b1')]:
            step=max(1,len(g[kind+'_means'])//2000)
            for c,s in zip(g[kind+'_means'][::step],g[kind+'_covariances'][::step]):visual.ellipse(ax[1,j],c,s,color,axes,alpha=.65)
        paths=[r for r in records if r['scene']==scene and r['success']]
        if paths:
            r=max(paths,key=lambda r:r['path_length_m']);p=np.array(r['path']);ax[1,j].plot(p[:,axes[0]],p[:,axes[1]],c='red',lw=2)
        t=g['trajectory'];lo=t.min(0)-25;hi=t.max(0)+25;ax[1,j].set_xlim(lo[axes[0]],hi[axes[0]]);ax[1,j].set_ylim(lo[axes[1]],hi[axes[1]]);ax[1,j].set_aspect('equal')
        ax[1,j].set_title('Full-map ellipsoids; longest successful path shown' if paths else 'Full-map ellipsoids; no successful requested route')
    fig.tight_layout();fig.savefig(OUT/'global_routes.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(14,10));x=np.arange(4)
    ax[0,0].bar(x,[r['sampled_safe']/3 for r in aggregate]);ax[0,0].set_title('Sampled-clearance passed % (3 repeats of 100 tasks)')
    ax[0,1].bar(x,[r['seed_mean']['mean_plan_s'] for r in aggregate]);ax[0,1].set_title('Full query wall time [s]; preprocessing separately reported')
    for a in ax[0]:a.set_xticks(x);a.set_xticklabels(METHODS,rotation=15,fontsize=7)
    # Actual author checkpoint covariance ellipsoids, not a generated background.
    import torch
    spec=importlib.util.spec_from_file_location('paper_cov',Path('/data/external/navigation_references/splatnav/ellipsoids/covariance_utils.py'))
    covmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(covmod)
    state=torch.load('/data/external/navigation_benchmarks/stonehenge/splatnav_step-000029999.ckpt',map_location='cpu',weights_only=False)['pipeline']
    means=state['_model.gauss_params.means'].numpy()
    cov=covmod.compute_cov(state['_model.gauss_params.quats'],torch.exp(state['_model.gauss_params.scales'])).numpy()
    ids=np.flatnonzero((means[:,2]>.02)&(means[:,2]<.10))[::25]
    for c,q in zip(means[ids],cov[ids]):
        visual.ellipse(ax[1,0],c,q,'#555555',sigma=1,alpha=.55)
    for method,color in [('splatplan','#277da8'),('sfc-2','#e5a900'),('splatplan-free-seed','#d62828')]:
        p=packets[method,0]['rows'][0]
        if p['feasible']:
            xyz=np.array(p['traj'])[:,:3];ax[1,0].plot(xyz[:,0],xyz[:,1],c=color,label=method)
    ax[1,0].legend(fontsize=8);ax[1,0].set_title('Matched task 0 + occupied 1-sigma ellipsoids (height slice)')
    ax[1,0].set_xlim(-.5,.5);ax[1,0].set_ylim(-.5,.5);ax[1,0].set_aspect('equal')
    g=np.load(PAPER/'splatplan-free-seed-s0/derived_free_spheres.npz')
    for c,r in zip(g['centers'][::4],g['radii'][::4]):ax[1,1].add_patch(Circle(c[:2],r,fill=False,ec='#65a998',alpha=.2,lw=.5))
    p=packets['splatplan-free-seed',0]['rows'][0]
    if p['feasible']:
        xyz=np.array(p['traj']);ax[1,1].plot(xyz[:,0],xyz[:,1],c='red')
    ax[1,1].set_xlim(-.5,.5);ax[1,1].set_ylim(-.5,.5);ax[1,1].set_aspect('equal');ax[1,1].set_title('Grid-derived free spheres (not native GMMap evidence)')
    fig.tight_layout();fig.savefig(OUT/'stonehenge_comparison.png',dpi=160);plt.close(fig)
    (OUT/'gallery.html').write_text('<meta charset="utf-8"><style>img{max-width:100%}body{max-width:1300px;margin:auto}</style><h1>Complete-map long range and official Stonehenge: separate protocols</h1><img src="global_routes.png"><img src="connectivity_diagnosis.png"><img src="stonehenge_comparison.png">')


if __name__=='__main__':report()
