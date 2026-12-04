#!/usr/bin/env python3
"""Strict full-matrix report; no missing scene/seed or silent denominator change."""
import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from gmmapro.navigation.ompl_common import save,sha,AXES
from gmmapro.navigation.certified_free import CertifiedFreeAtlas

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('dense_report',ROOT/'scripts/report-navigation-paper-dense.py')
utils=importlib.util.module_from_spec(spec);spec.loader.exec_module(utils)
LABELS={'splat':'Splat-Nav','sfc1':'SFC-1','sfc2':'SFC-2','sfc3':'SFC-3','sfc4':'SFC-4',
    'rrtstar':'RRT* (5 s)','nerfnav_gmm':'NeRF-Nav-on-GMM (diagnostic)',
    'native_free_seed':'Native-free seed ablation','native_free_constraints':'Native-free hard corridors'}


def verified_rows(data,source,cfg,method,seed):
    assert data['complete'] and data['contract']['code']==cfg['code'],'incomplete or mixed source version'
    assert data['contract']['seed']==seed and data['contract']['method']==method
    assert data['contract']['limit']==cfg['limit']
    keys={(r['seed'],r['task']) for r in data['rows']}
    assert len(data['rows'])==cfg['limit'] and keys=={(seed,t) for t in range(cfg['limit'])}
    for name,h in data['contract']['input_hashes'].items():assert sha(source/name)==h
    assert data['manifest']['robot_axes']==AXES.tolist() and data['manifest']['goal_tolerance']==.1
    assert data['manifest']['protocol']=='same_native_gmmap_occupied_2sigma_fixed_yaw_v2'
    return data['rows']


def pairs(groups,left,right):
    a={(r['seed'],r['task']):r for r in groups[left]};b={(r['seed'],r['task']):r for r in groups[right]}
    assert a.keys()==b.keys()
    common=[k for k in a if a[k]['success'] and b[k]['success']]
    return dict(base=left,candidate=right,common_success=len(common),
        recovered=sum(not a[k]['success'] and b[k]['success'] for k in a),
        lost=sum(a[k]['success'] and not b[k]['success'] for k in a),
        success_delta=(sum(v['success'] for v in b.values())-sum(v['success'] for v in a.values()))/len(a),
        common_query_base=utils.stats([a[k]['query_s'] for k in common]),
        common_query_candidate=utils.stats([b[k]['query_s'] for k in common]),
        common_query_delta=utils.stats([b[k]['query_s']-a[k]['query_s'] for k in common]),
        common_length_delta=utils.stats([b[k]['validation']['path_length']-a[k]['validation']['path_length'] for k in common]),
        common_stage_delta={stage:utils.stats([b[k][stage]-a[k][stage] for k in common
            if b[k].get(stage) is not None and a[k].get(stage) is not None])
            for stage in ['times_astar','times_collision_set','times_polytope','times_opt']})


def figure(source,groups,out):
    from scipy.spatial import HalfspaceIntersection,ConvexHull
    mesh=np.load(source/'mesh.npz')['triangles'];p=json.loads((source/'tasks.json').read_text())
    lo=np.array(p['bounds']['lo']);hi=np.array(p['bounds']['hi'])
    occ=np.load(source/'occupied_geometry.npz');free=np.load(source/'free_geometry.npz')
    atlas=CertifiedFreeAtlas(occ['means'],4*occ['covariances'],free['means'],free['covariances'],lo,hi,
        component_ids=free['component_ids'],proposal_sigma=3.)
    fig=plt.figure(figsize=(21,29))
    methods=list(groups)
    titles=['Original full mesh',f"ALL {len(occ['means'])} native occupied (2 sigma)",
        f"ALL {len(free['means'])} native free (1 sigma display)",
        f'Certified clipped cells (display first 80/{len(atlas.cells)})','Observed depth points (display <=20000)','Protocol']+[LABELS[m] for m in methods]
    for i,title in enumerate(titles):
        if i==5:
            ax=fig.add_subplot(5,3,i+1);ax.axis('off')
            ax.text(0,1,'Same native GMMap / tasks / robot\nOccupied 2-sigma solid adaptation\nNative free is NOT automatically safe\n\nGreen: independent full-mesh valid\nRed: rejected returned path\nBlue: robot on fixed task 0\n\nAll failures retained; seed 0 shown\nFree proposals clipped by occupied planes\nAll Bezier controls constrained to cells\n\nCPU query times, NOT original paper FPS\nNeRF-Nav density adapted to GMM\nConstructed scenes are not real outdoors',va='top',fontsize=11);continue
        ax=fig.add_subplot(5,3,i+1,projection='3d')
        ax.add_collection3d(Poly3DCollection(mesh,facecolor='gray',alpha=.3 if i==0 else .06,edgecolor='none',rasterized=True))
        if i==1:utils.ellipsoids(ax,occ['means'],occ['covariances']*4,'crimson')
        if i==2:utils.ellipsoids(ax,free['means'],free['covariances'],'green')
        if i==3:
            for c in atlas.cells[:80]:
                # Center is strictly feasible by construction; no optimization
                # or selection on success is used for the visualization.
                vertices=HalfspaceIntersection(np.c_[c.A,-c.b],c.center).intersections
                faces=ConvexHull(vertices).simplices
                ax.add_collection3d(Poly3DCollection(vertices[faces],facecolor='deepskyblue',alpha=.16,edgecolor='navy',linewidths=.15))
        if i==4:
            x=np.load(source/'observed_points.npz')['points'];x=x[np.linspace(0,len(x)-1,min(20000,len(x)),dtype=int)]
            ax.scatter(*x.T,s=.3,alpha=.4)
        if i>=6:
            m=methods[i-6];rows=[r for r in groups[m] if r['seed']==0]
            for r in rows:
                if r['samples'] is None:continue
                x=np.array(r['samples'])[:,:3]
                ax.plot(*x.T,color='green' if r['success'] else 'red',alpha=.75 if r['success'] else .2,lw=.9)
            r=rows[0]
            if r['samples'] is not None:
                x=np.array(r['samples'])[:,:3];x=x[np.linspace(0,len(x)-1,5,dtype=int)]
                utils.ellipsoids(ax,x,np.tile(np.diag(AXES**2),(5,1,1)),'blue',.9)
            else:
                x=np.array([p['seeds']['0'][0]['start'][:3],p['seeds']['0'][0]['goal'][:3]])
                utils.ellipsoids(ax,x,np.tile(np.diag(AXES**2),(2,1,1)),'blue',.9)
            for name,key,color in [('S0','start','darkorange'),('G0','goal','purple')]:
                xyz=np.array(p['seeds']['0'][0][key])[:3]
                ax.scatter(*xyz,color=color,s=18);ax.text(*xyz,name,color=color,fontsize=7)
            title+=f"\nseed 0: {sum(r['success'] for r in rows)}/{len(rows)} valid"
        ax.set(title=title,xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),zlim=(lo[2],hi[2]),xlabel='x (normalized)',ylabel='y',zlabel='z')
        ax.set_box_aspect(np.maximum(hi-lo,.1))
    fig.suptitle(source.name+' | same GMMap representation, native-free hard constraints',fontsize=16)
    fig.subplots_adjust(left=.025,right=.98,bottom=.025,top=.96,hspace=.30,wspace=.12)
    fig.savefig(out/(source.name+'.png'),dpi=100);plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--baseline-rerun',type=Path,help='Audited point-grid fix; replaces only SFC1/SFC2/NeRF rows, never cherry-picks')
    p.add_argument('--no-figures',action='store_true');a=p.parse_args()
    cfg=json.loads((a.root/'config.resolved.json').read_text());source_root=Path(cfg['input_root']);a.out.mkdir(parents=True,exist_ok=True)
    replacement=None
    if a.baseline_rerun:
        replacement=json.loads((a.baseline_rerun/'config.resolved.json').read_text())
        assert set(replacement['methods'])=={'sfc1','sfc2','nerfnav_gmm'}
        for key in ['input_root','scenes','seeds','limit']:
            assert replacement[key]==cfg[key],('baseline rerun contract mismatch',key)
        assert all(replacement['code'].get(k)==v for k,v in cfg['code'].items()),'baseline rerun changed more than the audited wrapper'
    all_groups={};scene_rows=[];manifests={};source_ids={};missing=[];grid_audit=[]
    for scene in cfg['scenes']:
        source=source_root/scene;geometry=json.loads((source/'manifest.json').read_text());source_ids[scene]=geometry['source_sha256']
        groups={};resources={};proof={}
        for method in cfg['methods']:
            group=[];meta=[];proof[method]=[]
            use_fix=bool(replacement and method in replacement['methods'])
            method_root=a.baseline_rerun if use_fix else a.root
            method_cfg=replacement if use_fix else cfg
            original_rows=[]
            for seed in cfg['seeds']:
                path=method_root/scene/method/('seed-'+str(seed))/'results.json'
                if not path.exists():missing.append(str(path));continue
                d=json.loads(path.read_text());group+=verified_rows(d,source,method_cfg,method,seed)
                if use_fix:
                    assert d['manifest'].get('baseline_grid_fix'), 'wrapper did not apply the recorded grid fix'
                    original=a.root/scene/method/('seed-'+str(seed))/'results.json'
                    if not original.exists():missing.append(str(original));continue
                    original_rows+=verified_rows(json.loads(original.read_text()),source,cfg,method,seed)
                meta.append(dict(d['manifest'],peak_rss_bytes=d['peak_rss_bytes']))
                proof[method].append(dict(path=str(path),sha256=sha(path),manifest=d['manifest']))
            groups[method]=group
            if use_fix and len(original_rows)==cfg['limit']*len(cfg['seeds']) and len(group)==len(original_rows):
                grid_audit.append(dict(scene=scene,method=method,original=utils.summary(original_rows),
                    grid_fix=utils.summary(group),paired=pairs({'original':original_rows,'fixed':group},'original','fixed')))
            resources[method]=dict(build_s=utils.stats([m['build_s'] for m in meta]),
                peak_rss_bytes=max((m['peak_rss_bytes'] for m in meta),default=0),
                free_preprocessing_s=utils.stats([m.get('free_preprocessing_s') for m in meta]),
                free_atlas=[m.get('free_atlas') for m in meta],
                adaptations=meta[0]['adaptations'] if meta else [],
                initialization_errors=[m['initialization_error'] for m in meta if m['initialization_error']])
        if any(len(g)!=cfg['limit']*len(cfg['seeds']) for g in groups.values()):continue
        metrics={m:dict(utils.summary(g),resources=resources[m],
            solver_successes=sum(bool(r.get('solver_success')) for r in g),
            query_success_s=utils.stats([r['query_s'] for r in g if r['success']]),
            corridor_polytopes=utils.stats([r.get('num_polytopes') for r in g]),
            total_query_s=sum(r['query_s'] for r in g),
            free_hits_reported=sum(r.get('free_query_hits',0) for r in g),
            timing_breakdown={k:utils.stats([r.get(k) for r in g]) for k in ['times_astar','times_collision_set','times_polytope','times_opt']}) for m,g in groups.items()}
        for m,d in metrics.items():
            d['amortized_planning_s_per_request']=(d['total_query_s']+resources[m]['build_s']['mean']*len(cfg['seeds']))/len(groups[m])
        comparisons={m:pairs(groups,'splat',m) for m in cfg['methods'] if m!='splat'}
        comparisons['constraint_reuse']=pairs(groups,'native_free_seed','native_free_constraints')
        scene_rows.append(dict(scene=scene,source_sha256=source_ids[scene],constructed=scene.startswith('constructed_'),
            geometry=geometry,methods=metrics,paired=comparisons))
        all_groups[scene]=groups;manifests[scene]=proof
    if missing:
        save(a.out/'incomplete.json',dict(missing=missing,complete_scenes=list(all_groups)))
        raise SystemExit('Incomplete matrix; refusing final aggregate: '+str(len(missing))+' missing outputs')
    assert len(scene_rows)==len(cfg['scenes'])
    aggregate={}
    dev_assets={source_ids[s] for s in cfg['development_scenes'] if s in source_ids}
    for m in cfg['methods']:
        aggregate[m]=dict(pooled=utils.summary([r for g in all_groups.values() for r in g[m]]),
            scene_success=utils.ci([s['methods'][m]['success_rate'] for s in scene_rows]),
            existing_scene_success=utils.ci([s['methods'][m]['success_rate'] for s in scene_rows if not s['constructed']]),
            constructed_scene_success=utils.ci([s['methods'][m]['success_rate'] for s in scene_rows if s['constructed']]),
            current_dev_asset_excluded_success=utils.ci([s['methods'][m]['success_rate'] for s in scene_rows if s['source_sha256'] not in dev_assets]))
    pair_aggregate={}
    for key in scene_rows[0]['paired']:
        rows=[dict(scene=s['scene'],**s['paired'][key]) for s in scene_rows]
        by_asset=defaultdict(list)
        for s,r in zip(scene_rows,rows):by_asset[s['source_sha256']].append(r['success_delta'])
        pair_aggregate[key]=dict(scene_wise=rows,success_delta=utils.ci([r['success_delta'] for r in rows]),
            source_cluster_success_delta=utils.ci([np.mean(v) for v in by_asset.values()],unit='source_asset'),
            common_success_query_delta=utils.ci([r['common_query_delta']['mean'] for r in rows if r['common_query_delta']['n']]),
            common_success_length_delta=utils.ci([r['common_length_delta']['mean'] for r in rows if r['common_length_delta']['n']]),
            common_stage_delta={stage:utils.ci([r['common_stage_delta'][stage]['mean'] for r in rows
                if r['common_stage_delta'][stage]['n']]) for stage in rows[0]['common_stage_delta']})
    save(a.out/'scene_metrics.json',scene_rows);save(a.out/'aggregate.json',dict(methods=aggregate,paired=pair_aggregate,complete=True))
    save(a.out/'manifest.json',manifests);save(a.out/'config.resolved.json',cfg)
    execution={}
    for label,root,config in [('primary',a.root,cfg)]+([('baseline_gridfix',a.baseline_rerun,replacement)] if replacement else []):
        receipt=root/'execution_recovery.json'
        execution[label]=dict(root=str(root),scheduled_workers=config.get('workers'),
            recovery=json.loads(receipt.read_text()) if receipt.exists() else None)
    save(a.out/'execution_manifest.json',execution)
    for envfile in a.root.glob('environment-*.json'):
        save(a.out/envfile.name,json.loads(envfile.read_text()))
    save(a.out/'baseline_parameters.json',dict(
        provenance='Literal parameters audited from frozen splatnav_comparison.py; no runtime change',
        common=dict(internal_robot_sphere_radius=.12,validator_ellipsoid_axes=AXES.tolist(),grid_resolution=64,
            splat_sfc_vmax=1.,splat_sfc_amax=1.,spline_degree=6,outer_query_timeout_s=30),
        rrtstar=dict(solve_budget_s=5.,motion_bisection_steps=10,state_intersection_samples=98),
        nerfnav_gmm=dict(status='exploratory geometry/density adaptation, not a faithful native-NeRF/dynamic benchmark',
            lr=1e-4,epochs_init=100,penalty=100,T_final=10.,steps=100,g=1e-6,
            mass=.28*(.12/.25)**3,radius=.12,density_threshold=.3,body_sampling='sample_sphere(radius,10)',
            density='exp(log(.3) * min_component_mahalanobis_squared)',
            validation='fixed-yaw mesh surface avoidance, NOT dynamic flight feasibility'),
        native_free=dict(proposal_sigma=3.,max_cells=2048,padding=2e-5)))
    if replacement:
        save(a.out/'baseline_gridfix_config.resolved.json',replacement)
        save(a.out/'baseline_gridfix_audit.json',grid_audit)
    lines=['# 同一GMMap上的论文基线与认证自由走廊：完整评测','',
        f"{len(scene_rows)}配置，{len(set(source_ids.values()))}独立源资产，{cfg['limit']}任务×{len(cfg['seeds'])}seed×{len(cfg['methods'])}方法，共{sum(x['pooled']['requests'] for x in aggregate.values())}请求。",
        '18历史OMPL派生配置 + 3预先构建的庭院/仓库/柱林；后者不是实拍室外数据。三重复任务不当成60独立任务。',
        '','## 协议与结论边界','',
        '所有方法使用同一native GMMap occupied 2σ障碍。free仅提出区域，必须经occupied支撑半空间裁剪并计入机器人半径。',
        '统一固定yaw椭球(.12,.08,.08)验收；内部球半径.12。独立完整mesh验证返回折线，另对QP控制点检查走廊残差。',
        '归一化单位不是米。有限观测之外采用共同optimistic策略；不宣称物理安全、动态控制能力或原论文成绩。',
        'CPU 2线程/worker、并发批处理，query不含预处理；不能与论文GPU速度直接排名。RRT*使用论文5秒short-budget。',
        'RRT*时间是固定预算优化的总时间，不是首次可行解时间；不能据此宣称其首次出解需要5秒。',
        'geometry.map_bytes为真实native序列化文件字节；free_atlas.bytes仅为cell数组payload，不包含Python/KD-tree全部开销，不能冒充完整序列化字节。',
        'NeRF-Nav-on-GMM保留官方优化核心，但用共享GMM密度替换训练NeRF，单独标注，不能冒充原版NeRF复现。',
        '该NeRF适配还采用归一化几何任务参数（g=1e-6、T=10、steps=100、缩放mass），并非原论文动力学设置；仅为诊断行，不支持对原版NeRF-Nav的优越性结论。全部数值另存baseline_parameters.json。',
        'SFC按其官方规则从同一GMM读取means或每椭球20个表面采样，没有额外点云/观测；几何细节损失属于该规划器适配的局限。',
        'SFC直接使用官方四模式，披露修复pivot不退出/负sqrt半空间错误；所有QP共同修复单走廊和workspace边界。',
        '另发现官方球体栅格膨胀核不中心对称；本主表保留其共享初始化，中心对齐精确sphere-box核的三组全场景敏感性复核单独发布。不能将初始化修复的收益直接归为表征本身。',
        ('SFC1/SFC2/NeRF另做完整网格修复批次：官方PointCloudVoxel把膨胀写入non_navigable，而A*读取non_navigable_grid。主表统一使用修复值，所有原值和变化保存在baseline_gridfix_audit.json；没有逐场景择优。' if replacement else '本表保留官方PointCloudVoxel膨胀属性错配，SFC1/SFC2/NeRF的初始化存在该已知局限；修复复核表另列，不把此缺陷解释为方法优势。'),
        '','## 主指标','',
        '| 方法 | 有效/请求 | 配置成功率mean±std | 场景bootstrap95%CI | query mean/P50/P95 s |',
        '|---|---:|---|---|---|']
    for m,d in aggregate.items():
        x=d['pooled'];c=d['scene_success'];t=x['query_s']
        lines.append(f"| {LABELS[m]} | {x['successes']}/{x['requests']} | {c['mean']:.4f}±{c['std']:.4f} | {c['ci95']} | {t['mean']:.4f}/{t['p50']:.4f}/{t['p95']:.4f} |")
    lines+=['','## 配对比较（候选−基线；时间/长度只用共同成功任务）','',
        '| 对照 | 成功率差95%CI | 共同成功query差mean/95%CI | 共同成功路径长度差mean/95%CI |','|---|---|---|---|']
    for key in ['native_free_seed','native_free_constraints','constraint_reuse']:
        d=pair_aggregate[key];q=d['common_success_query_delta'];l=d['common_success_length_delta']
        lines.append(f"| {key} | {d['success_delta']['mean']:.4f} / {d['success_delta']['ci95']} | {q['mean']} / {q['ci95']} | {l['mean']} / {l['ci95']} |")
    lines+=['','## 逐场景有效数（每组60请求）','','| 场景 | '+' | '.join(LABELS[m] for m in cfg['methods'])+' |','|---|'+'---:|'*len(cfg['methods'])]
    for s in scene_rows:lines.append('| '+s['scene']+' | '+' | '.join(str(s['methods'][m]['successes']) for m in cfg['methods'])+' |')
    lines+=['','## 完整逐场景指标与成本','',
        '| 场景 | 方法 | 有效路径长度mean | 目标误差mean | query P50/P95 s | build mean s | 摊销build+query s/次 | peakRSS bytes | 失败 |',
        '|---|---|---:|---:|---|---:|---:|---:|---|']
    for s in scene_rows:
        for m,d in s['methods'].items():
            t=d['query_s'];resource=d['resources']
            lines.append(f"| {s['scene']} | {LABELS[m]} | {d['path_length_valid']['mean']} | {d['goal_error_returned']['mean']} | {t['p50']:.4f}/{t['p95']:.4f} | {resource['build_s']['mean']:.4f} | {d['amortized_planning_s_per_request']:.4f} | {resource['peak_rss_bytes']} | {d['failures']} |")
    lines+=['','## 自由约束的含义','',
        'native_free_seed与native_free_constraints采用同一认证网格修正/批量捷径。后者将认证cell复用为Bezier控制点硬约束，',
        '前者仍重新运行官方碰撞集合/走廊构造，因此两者之差隔离约束复用，而不是额外几何输入。',
        'free_hits_reported统计已返回查询中的cell命中增量，不等于复用走廊数、成功路径数或完整失败查询的活动总数。',
        '不存在可用cell时继续基础路径；原free Gaussian不直接授予通行。证书只对冻结地图有效，更新必须失效重建。',
        'aggregate另列排除当前开发源资产Apartment/Easy后的统计；历史场景已有开发分析，不能将其称为从未使用过的独立测试集。',
        '','## 产物与复现','',f'原始路径/逐任务日志：`{a.root}`。输入快照：`{source_root}`。',
        '`scene_metrics.json`包含所有失败、seed、分阶段时间、建图组件/字节、证书开销；`aggregate.json`包含配对及独立源资产CI。',
        '每场景图显示原mesh、全部occupied/free椭球、认证裁剪区域、观测点与九组路径；红色失败路径不删除。',
        '','```bash',f'PYTHONPATH=src python scripts/report-certified-free-comparison.py --root {a.root} --out {a.out}'+(f' --baseline-rerun {a.baseline_rerun}' if replacement else ''),'```','']
    (a.out/'README.md').write_text('\n'.join(lines))
    d=pair_aggregate['native_free_constraints'];reuse=pair_aggregate['constraint_reuse']
    theory=['# 技术路线、可证明部分和本轮实测','',
        '## 技术路线','',
        '原始场景→固定深度观测→native GMMap逐帧积分→冻结occupied/free快照。',
        'Splat-Nav及各基线读取同一occupied 2σ几何；主方案额外利用同图的free形状作为局部提议。',
        'free 3σ定向盒→occupied支撑平面裁剪→认证凸cell。cell服务于完整网格单元核验、局部捷径和Bezier硬约束。',
        '无cell覆盖时仍使用官方碰撞集合/走廊，不要求free子图独自连通。',
        '', '## 约束推导','',
        '对障碍 E_i={μ_i+Q_i^(1/2)u: ||u||≤1}，沿单位法向n的最小支撑为 nᵀμ_i−√(nᵀQ_i n)。',
        '机器人球半径r，所以 nᵀx ≤ nᵀμ_i−√(nᵀQ_i n)−r−ε 保证整个机器人与该障碍分离。',
        '将所有可能接触局部盒的障碍半空间相交得到C_j；其他障碍通过完整AABB分离排除。',
        '若一段Bezier全部控制点位于同一凸C_j，则整条Bezier曲线也位于C_j。不能只检查曲线上的几个点。',
        '若一个网格中心x满足 A x + |A| h ≤ b，整个半宽h的网格单元才可放行。',
        '', '## 实测归因','',
        f"主方案相对Splat成功率差：{d['success_delta']['mean']}，配置bootstrap95%CI {d['success_delta']['ci95']}。",
        f"主方案共同成功query差：{d['common_success_query_delta']['mean']} s，95%CI {d['common_success_query_delta']['ci95']}。",
        f"相对相同认证初始化、但仍重建官方走廊的消融，约束复用成功率差：{reuse['success_delta']['mean']}。",
        f"约束复用共同成功query差：{reuse['common_success_query_delta']['mean']} s，95%CI {reuse['common_success_query_delta']['ci95']}。",
        '时间差为候选−基线，负值才是更快；区间跨0不能称为稳定加速。路径长度只比较共同成功任务。',
        '', '## 限制','',
        '认证针对冻结2σ有界椭球模型，不是原生GMM占据后验概率、未观测区域或真实世界无碰撞保证。',
        '独立mesh验收可能仍失败；不能用solver成功或地图内安全取代真实表面验收。',
        '固定yaw/归一化坐标/CPU/有限观测/合成场景，不等同原论文机器人动力学、GPU实时或实拍室外验证。',
        '证书构建和内存不是零成本；必须同时看build、证书bytes、共同成功耗时，不能只报快速失败的平均值。',
        'NeRF-Nav密度前端已适配为GMM，不是原生NeRF基线。SFC数值修复和RRT接口/候选完整性适配见协议文档。',
        '当前只有冻结地图atlas失效接口，尚未接入在线地图更新线程。','','']
    (a.out/'TECHNICAL_ANALYSIS.md').write_text('\n'.join(theory))
    phase_lines=['# 共同成功任务的分阶段归因','','差值为候选−基线；负值是更快，区间跨零不构成稳定加速证据。',
        '构建开销不在query内，README另列20请求/seed下的构建摊销。并发CPU计时不是独占GPU实时基准。','',
        '| 对照 | 阶段 | 场景均值差 s | 场景bootstrap95%CI |','|---|---|---:|---|']
    for comparison in ['native_free_seed','native_free_constraints','constraint_reuse']:
        for stage,d in pair_aggregate[comparison]['common_stage_delta'].items():
            phase_lines.append(f"| {comparison} | {stage} | {d['mean']} | {d['ci95']} |")
    (a.out/'TIMING_ANALYSIS.md').write_text('\n'.join(phase_lines)+'\n')
    if not a.no_figures:
        for scene,groups in all_groups.items():figure(source_root/scene,groups,a.out)
        fig,axes=plt.subplots(1,3,figsize=(19,6));names=list(aggregate);x=np.arange(len(names))
        axes[0].bar(x,[aggregate[m]['pooled']['success_rate'] for m in names]);axes[0].set(title='Same-map independent mesh-valid rate',ylim=(0,1))
        axes[1].bar(x,[aggregate[m]['pooled']['query_s']['p95'] for m in names]);axes[1].set(title='P95 query time (all attempts)',yscale='log',ylabel='CPU seconds')
        axes[2].bar(np.arange(len(scene_rows)),[s['paired']['native_free_constraints']['success_delta'] for s in scene_rows]);axes[2].set(title='Native-free hard corridors minus Splat-Nav',ylabel='Success-rate difference')
        for ax in axes[:2]:ax.set_xticks(x);ax.set_xticklabels([LABELS[m] for m in names],rotation=65,ha='right')
        axes[2].set_xticks(np.arange(len(scene_rows)));axes[2].set_xticklabels([s['scene'] for s in scene_rows],rotation=80,ha='right');axes[2].axhline(0,color='black',lw=.6)
        fig.tight_layout();fig.savefig(a.out/'overview.png',dpi=150);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(15,6))
        comparisons=['native_free_seed','native_free_constraints','constraint_reuse']
        for i,key in enumerate(comparisons):
            d=pair_aggregate[key]['common_success_query_delta']
            if d['n']:
                axes[0].errorbar(d['mean'],i,xerr=[[d['mean']-d['ci95'][0]],[d['ci95'][1]-d['mean']]],fmt='o',capsize=4)
        axes[0].set_yticks(range(3));axes[0].set_yticklabels(['Seed vs Splat','Hard corridors vs Splat','Hard corridors vs seed'])
        axes[0].axvline(0,color='black',lw=.7);axes[0].set(title='Common-success query delta + scene CI',xlabel='Candidate minus reference (CPU seconds)')
        stages=['times_astar','times_collision_set','times_polytope','times_opt'];x=np.arange(len(stages))
        for i,key in enumerate(comparisons):
            values=[pair_aggregate[key]['common_stage_delta'][s]['mean'] for s in stages]
            axes[1].bar(x+(i-1)*.25,[v if v is not None else np.nan for v in values],width=.25,label=key)
        axes[1].set_xticks(x);axes[1].set_xticklabels(['A*','Collision set','Polytope','QP'])
        axes[1].axhline(0,color='black',lw=.7);axes[1].set(title='Paired phase deltas, not failed-attempt means',ylabel='CPU seconds');axes[1].legend(fontsize=8)
        fig.tight_layout();fig.savefig(a.out/'paired_timing.png',dpi=150);plt.close(fig)
        fig,ax=plt.subplots(figsize=(14,6));ax.set(xlim=(0,14),ylim=(0,6));ax.axis('off')
        boxes=[(1.7,4.6,'Same native GMMap\noccupied + free'),(5.7,5.,'Occupied support planes\ninclude robot radius'),
            (5.7,3.6,'Native-free oriented proposals\nnot safety by themselves'),(9.7,4.3,'Intersect: certified convex cells\nmap-revision dependent'),
            (2.8,1.3,'Reopen only wholly\ncertified grid cells'),(7.,1.3,'Local shortcuts\nsame-cell segment proof'),
            (11.3,1.3,'Cached hard corridors\nBezier control-hull constraints')]
        for x,y,label in boxes:ax.text(x,y,label,ha='center',va='center',fontsize=10,bbox=dict(boxstyle='round,pad=.6',fc='#e9f3f5',ec='#286b7a'))
        for start,end in [((3,4.7),(4,5)),((3,4.4),(4,3.6)),((7.4,5),(8.5,4.5)),((7.4,3.6),(8.5,4.1)),((9.5,3.8),(3,1.9)),((9.7,3.8),(7,1.9)),((10,3.8),(11.2,1.9))]:
            ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='->',color='#286b7a',lw=1.5))
        ax.text(7,.2,'No certificate: unchanged occupied-based fallback. Independent full-mesh validation remains mandatory.',ha='center',fontsize=11)
        fig.tight_layout();fig.savefig(a.out/'technical_route.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
