#!/usr/bin/env python3
"""Two separate axes: representation, then official-core planners on one GMM."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection,Poly3DCollection
import numpy as np
from gmmapro.navigation.ompl_common import save,sha,AXES

METHODS=['splat','splat_free','foci','foci_free']
LABELS=['Splat-Nav task-adapted','Splat-Nav + native free','FOCI task-adapted','FOCI + native free']
REP=['voxel_common','gmmap_common']


def stats(x):
    x=np.asarray([v for v in x if v is not None and np.isfinite(v)],float)
    return dict(n=len(x),mean=float(x.mean()) if len(x) else None,std=float(x.std(ddof=1)) if len(x)>1 else None,
        p50=float(np.percentile(x,50)) if len(x) else None,p95=float(np.percentile(x,95)) if len(x) else None)


def ci(values,unit='scene_config'):
    values=np.array(values,float)
    if not len(values):return dict(mean=None,std=None,ci95=[None,None],n=0,unit=unit)
    b=values[np.random.default_rng(0).integers(0,len(values),(10000,len(values)))].mean(1)
    return dict(mean=float(values.mean()),std=float(values.std(ddof=1)) if len(values)>1 else None,
        ci95=np.percentile(b,[2.5,97.5]).tolist(),n=len(values),unit=unit)


def summary(rows):
    good=[r for r in rows if r['success']]
    def reason(r):
        if r.get('error'):return r['error']
        if r.get('solver_success') is False:return r.get('solver_status','solver_failed')
        if r.get('status') not in (None,'ok'):return r['status']
        return r['validation']['reason']
    return dict(requests=len(rows),successes=len(good),success_rate=len(good)/len(rows),
        returned=sum(r['samples'] is not None for r in rows),failures=dict(Counter(reason(r) for r in rows if not r['success'])),
        query_s=stats([r['query_s'] for r in rows]),validation_s=stats([r['validation_s'] for r in rows]),
        path_length_valid=stats([r['validation']['path_length'] for r in good]),
        goal_error_returned=stats([r['validation'].get('goal_error') for r in rows]),
        start_error_returned=stats([r['validation'].get('start_error') for r in rows]),
        clearance_valid=stats([r['validation']['minimum_clearance_lower_bound'] for r in good]),
        cumulative_free_counters_lower_bound={k:max((r.get(k,0) for r in rows),default=0) for k in ['free_hits','free_fallbacks','free_used']},
        free_counter_caveat='Counters are cumulative per worker and only returned queries record them; not a count of improved paths. Pooled maxima are NOT totals across scenes.',
        seed_success={str(s):sum(r['success'] for r in rows if r['seed']==s)/max(1,sum(r['seed']==s for r in rows)) for s in [0,1,2]})


def verify(data,source):
    assert data['complete']
    rows=data['rows'];keys=[(r['seed'],r['task']) for r in rows]
    assert len(keys)==60 and set(keys)=={(s,t) for s in range(3) for t in range(20)}
    assert data['manifest']['task_contract']
    assert data['manifest']['seeds']==[0,1,2] and data['manifest']['limit']==20
    assert data['manifest']['robot_axes']==AXES.tolist()
    assert data['manifest']['goal_tolerance']==.1 and data['manifest']['collision_tolerance']==1e-6
    for name,h in data['manifest']['input_hashes'].items():assert sha(source/name)==h
    return rows


def ellipsoids(ax,means,covs,color,alpha=.25):
    """Draw EVERY component, three principal great circles; no ID subsampling."""
    t=np.linspace(0,2*np.pi,25)
    circles=[]
    for i,j in [(0,1),(0,2),(1,2)]:
        q=np.zeros((len(t),3));q[:,i]=np.cos(t);q[:,j]=np.sin(t);circles.append(q)
    circles=np.array(circles)
    w,v=np.linalg.eigh(covs)
    transform=v*np.sqrt(np.maximum(w,0))[:,None,:]
    curves=np.einsum('cpj,nij->ncpi',circles,transform)+means[:,None,None,:]
    ax.add_collection3d(Line3DCollection(curves.reshape(-1,len(t),3),colors=color,alpha=alpha,linewidths=.35))


def plot_scene(source,groups,out):
    mesh=np.load(source/'mesh.npz')['triangles'];packet=json.loads((source/'tasks.json').read_text());hi=packet['bounds']['hi']
    occ=np.load(source/'occupied_geometry.npz');free=np.load(source/'free_geometry.npz');points=np.load(source/'observed_points.npz')['points']
    fig=plt.figure(figsize=(21,23))
    titles=['Original full triangle mesh',f"ALL {len(occ['means'])} occupied ellipsoids (2 sigma)",f"ALL {len(free['means'])} free ellipsoids (1 sigma)",
            'Depth observations (display <=20000)']+LABELS+['Voxel + common A*','GMMap + common A*']
    for i,title in enumerate(titles):
        ax=fig.add_subplot(4,3,i+1,projection='3d')
        # Full mesh, no omitted triangles. Transparency only affects display.
        ax.add_collection3d(Poly3DCollection(mesh,facecolor='gray',alpha=.08 if i else .45,edgecolor='none',rasterized=True))
        if i==1:ellipsoids(ax,occ['means'],occ['covariances']*4,'crimson')
        if i==2:ellipsoids(ax,free['means'],free['covariances'],'green')
        if i==3:
            p=points[np.linspace(0,len(points)-1,min(20000,len(points)),dtype=int)]
            ax.scatter(*p.T,s=.4,alpha=.35,color='navy')
        if i>=4:
            method=(METHODS+REP)[i-4];rows=[r for r in groups[method] if r['seed']==0]
            for row in rows:
                if row['samples'] is None:continue
                xyz=np.array(row['samples'])[:,:3]
                ax.plot(*xyz.T,color='green' if row['success'] else 'red',alpha=.75 if row['success'] else .20,lw=1)
            # Fixed task 0, not whichever looks best, including invalid paths.
            row=rows[0]
            if row['samples'] is not None:
                xyz=np.array(row['samples'])[:,:3];ids=np.linspace(0,len(xyz)-1,5,dtype=int)
                ellipsoids(ax,xyz[ids],np.tile(np.diag(AXES**2),(5,1,1)),'blue',.9)
            title+=f"\nseed 0: {sum(r['success'] for r in rows)}/20 valid"
        ax.set(title=title,xlim=(0,hi[0]),ylim=(0,hi[1]),zlim=(0,hi[2]),xlabel='x (normalized)',ylabel='y',zlabel='z')
        ax.set_box_aspect(np.maximum(hi,.1))
    ax=fig.add_subplot(4,3,11);ax.axis('off');ax.text(0,1,'Same source / observations / tasks\nSame native map for four paper-core arms\n\nGreen: independently valid polyline\nRed: rejected returned path\nBlue: robot along fixed task 0\n\nEllipsoid panels draw ALL component IDs.\nCircles show shape, not dense surfaces.\nFree supports are not safety certificates.\n\nThese are task-adapted implementations,\nNOT original-paper success-rate reproduction.',va='top',fontsize=11)
    fig.suptitle(source.name+' | dense observations, complete ellipsoid display, separate comparison axes',fontsize=15)
    fig.subplots_adjust(left=.025,right=.98,bottom=.03,top=.95,hspace=.30,wspace=.12)
    fig.savefig(out/(source.name+'.png'),dpi=110);plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--representation',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--no-figures',action='store_true');a=p.parse_args()
    config=json.loads((a.root/'matrix_config.json').read_text());coverage=json.loads((a.root/'coverage_audit.json').read_text());assert coverage['complete']
    diagnostic=json.loads((a.root/'map_contract_diagnostic.json').read_text());assert diagnostic['complete']
    rows=[];all_data={};provenance={};source_ids={};code_hashes=defaultdict(set)
    for name in config['scenes']:
        source=a.root/'scenes'/name;gm=json.loads((source/'manifest.json').read_text());groups={};meta={};proof={}
        source_ids[name]=gm['source_sha256']
        for m in METHODS:
            path=a.root/'methods'/name/m/'results.json';d=json.loads(path.read_text());groups[m]=verify(d,source)
            assert d['manifest']['method']==m
            code_hashes[m].add(json.dumps([d['manifest']['script_sha256'],d['manifest']['adapter_hashes']],sort_keys=True))
            meta[m]=dict(build_s=d['manifest']['build_s'],peak_rss_bytes=d['peak_rss_bytes'],adaptations=d['manifest']['adaptations'])
            proof[m]=dict(path=str(path),sha256=sha(path),manifest=d['manifest'])
        path=a.representation/name/'results.json';d=json.loads(path.read_text());assert d['complete']
        assert len(d['rows'])==120
        for f,h in d['manifest']['inputs'].items():assert sha(source/f)==h
        for m in REP:
            groups[m]=[r for r in d['rows'] if r['method']==m]
            assert {(r['seed'],r['task']) for r in groups[m]}=={(s,t) for s in range(3) for t in range(20)}
            meta[m]=d['manifest']['methods'][m]
        proof['representation']=dict(path=str(path),sha256=sha(path),manifest=d['manifest'])
        methods={m:dict(summary(groups[m]),resources=meta[m]) for m in METHODS+REP}
        rows.append(dict(scene=name,methods=methods,components=gm['components'],map_bytes=gm['map_bytes'],mapping_s=gm['build_s'],
            voxel_bytes=d['manifest']['voxel_map_bytes'],voxel_compressed_bytes=d['manifest']['voxel_compressed_bytes']))
        all_data[name]=groups;provenance[name]=proof
    assert all(len(v)==1 for v in code_hashes.values()),'mixed implementation versions within a method'
    assert code_hashes['splat']==code_hashes['splat_free'] and code_hashes['foci']==code_hashes['foci_free']
    if code_hashes['splat']!=code_hashes['foci']:
        receipt=json.loads((a.root/'foci_reuse_receipt.json').read_text())
        assert receipt['equivalent'] and receipt['verified_functions']
        provenance['foci_reuse_receipt']=receipt
    aggregate={m:dict(pooled=summary([r for g in all_data.values() for r in g[m]]),
        scene_success=ci([r['methods'][m]['success_rate'] for r in rows])) for m in METHODS+REP}
    paired={}
    for label,left,right in [('representation',*REP),('splat_free','splat','splat_free'),('foci_free','foci','foci_free')]:
        per_scene=[]
        for name,groups in all_data.items():
            l={(r['seed'],r['task']):r for r in groups[left]};r={(r['seed'],r['task']):r for r in groups[right]}
            both=[k for k in l if l[k]['success'] and r[k]['success']]
            returned=[k for k in l if l[k]['samples'] is not None and r[k]['samples'] is not None]
            changed=sum(np.shape(l[k]['samples'])!=np.shape(r[k]['samples']) or not np.allclose(l[k]['samples'],r[k]['samples'],rtol=0,atol=1e-6) for k in returned)
            per_scene.append(dict(scene=name,success_delta=(sum(v['success'] for v in r.values())-sum(v['success'] for v in l.values()))/60,
                common_returned=len(returned),changed_returned_paths_at_1e_6=changed,
                common_successes=len(both),path_length_delta=stats([r[k]['validation']['path_length']-l[k]['validation']['path_length'] for k in both]),
                query_delta=stats([r[k]['query_s']-l[k]['query_s'] for k in l])))
        by_source=defaultdict(list)
        for v in per_scene:by_source[source_ids[v['scene']]].append(v['success_delta'])
        paired[label]=dict(base=left,candidate=right,scene_wise=per_scene,success_delta_ci=ci([v['success_delta'] for v in per_scene]),
            unique_asset_success_delta_ci=ci([np.mean(v) for v in by_source.values()],'unique_source_asset'),
            length_common_success_delta_ci=ci([v['path_length_delta']['mean'] for v in per_scene if v['path_length_delta']['n']]),
            query_delta_ci=ci([v['query_delta']['mean'] for v in per_scene]))
    a.out.mkdir(parents=True,exist_ok=True)
    save(a.out/'scene_metrics.json',rows);save(a.out/'aggregate.json',dict(complete=True,requests=6480,methods=aggregate,paired=paired))
    save(a.out/'manifest.json',provenance);save(a.out/'coverage_audit.json',coverage);save(a.out/'config.resolved.json',config)
    save(a.out/'map_contract_diagnostic.json',diagnostic)
    if not a.no_figures:
        for name,groups in all_data.items():plot_scene(a.root/'scenes'/name,groups,a.out)
        fig,axes=plt.subplots(3,1,figsize=(15,13));x=np.arange(len(rows))
        for ax,methods,title in zip(axes,[REP,METHODS[:2],METHODS[2:]],['Representation ONLY: common A*','Same GMMap: official Splat-Nav core +/- free','Same GMMap: official FOCI core +/- free']):
            for i,m in enumerate(methods):ax.bar(x+(i-.5)*.35,[r['methods'][m]['success_rate'] for r in rows],.35,label=m)
            ax.set_xticks(x);ax.set_xticklabels(config['scenes'],rotation=45,ha='right');ax.set_ylim(0,1);ax.set_ylabel('mesh-validated success');ax.set_title(title);ax.legend()
        fig.tight_layout();fig.savefig(a.out/'comparison_axes.png',dpi=140);plt.close(fig)
    fmt=lambda v:'NA' if v is None else f'{v:.4f}'
    lines=['# 稠密观测下的两类导航对照：完整18配置','','本报告分别回答表征与规划器问题，不把共同A*写成FOCI/Splat-Nav。18配置×20固定任务×3重复×6组＝6480请求。',
        '四个论文核心组读取同一份 native GMMap occupied/free 文件并核验哈希；没有给 +free 组更多观测或更宽松的验收阈值。',
        '## 为什么此前看起来稀疏','',
        '旧导航输入只有48个80×60合成深度视角；旧报告只画32或80个组件。原生几何与实例GMM不是同一层；本轮只用逐帧原生occupied/free几何。',
        '新输入192个160×120视角，调用与主建图后端相同的native_config_from_camera和InstanceMap.integrate_depth；不是重跑完整真实RGB-D/语义系统。',
        '当前图绘制全部高斯的三个主截面圆，不再抽样组件。输入更密仍不代表全表面完整重建，覆盖审计如下。','',
        '| 场景 | occupied/free 旧→新 | 观测覆盖@0.05 旧→新 | 2σ occupied支撑覆盖 旧→新 |','|---|---|---|---|']
    for r in coverage['rows']:
        old,new=r['old'],r['dense'];lines.append(f"| {r['scene']} | {old['components']['occupied']}/{old['components']['free']} → {new['components']['occupied']}/{new['components']['free']} | {old['observed_coverage']['0.05']:.3f} → {new['observed_coverage']['0.05']:.3f} | {old['occupied_support_coverage']['2']:.3f} → {new['occupied_support_coverage']['2']:.3f} |")
    lines+=['','## 椭球到官方网格的保守性诊断','','每配置20任务、40端点，不把三次重复当成120端点。仅事后分析，不回流选择任务或放松障碍。',
        '“可证明分离”使用有效Minkowski外包界；未证实不等于真实碰撞。最后一列连Splat使用的外接球都可证明分离，因而不能仅归因于球/椭球机器人差异。',
        '','| 场景 | mesh净空合格端点 | 合格却被Splat网格拒绝 | 其中椭球本体与全部2σ障碍可证分离 | 其中外接球也可证分离 |','|---|---:|---:|---:|---:|']
    for r in diagnostic['rows']:
        lines.append(f"| {r['scene']} | {r['mesh_clear']} | {r['mesh_clear_grid_blocked']} | {r['mesh_clear_grid_blocked_but_robot_separated_from_all_2sigma']} | {r['mesh_clear_grid_blocked_but_sphere_separated_from_all_2sigma']} |")
    lines+=['','## 完整指标汇总','','| 方法 | 有效/请求 | 配置均值±std | 95% CI | query mean/P50/P95 s |','|---|---:|---|---|---|']
    for m in REP+METHODS:
        v=aggregate[m];s=v['scene_success'];q=v['pooled']['query_s'];lines.append(f"| {m} | {v['pooled']['successes']}/1080 | {s['mean']:.4f}±{s['std']:.4f} | {s['ci95']} | {q['mean']:.4f}/{q['p50']:.4f}/{q['p95']:.4f} |")
    lines+=['','## 建图存储与预处理（不得只报搜索耗时）','','| 场景 | native文件 bytes | voxel原始/压缩 bytes | native建图 s | Splat / +free构图 s | FOCI / +free初始化 s |','|---|---:|---|---:|---|---|']
    for r in rows:
        rs={m:r['methods'][m]['resources'] for m in METHODS}
        lines.append(f"| {r['scene']} | {r['map_bytes']} | {r['voxel_bytes']}/{r['voxel_compressed_bytes']} | {r['mapping_s']:.4f} | {rs['splat']['build_s']:.4f}/{rs['splat_free']['build_s']:.4f} | {rs['foci']['build_s']:.4f}/{rs['foci_free']['build_s']:.4f} |")
    lines+=['','## 配对差值（candidate − base）','','| 比较 | 成功率差 | 95%配置bootstrap CI | 共同成功长度差 | query差s |','|---|---:|---|---:|---:|']
    for k,v in paired.items():lines.append(f"| {k} | {v['success_delta_ci']['mean']:.4f} | {v['success_delta_ci']['ci95']} | {fmt(v['length_common_success_delta_ci']['mean'])} | {fmt(v['query_delta_ci']['mean'])} |")
    lines+=['','## 全部逐场景指标','','| 场景 | 方法 | 有效/60 | 有效长度均值 | 返回路径目标误差 | query P50/P95 s | 净空下界均值 | 失败原因 |','|---|---|---:|---:|---:|---|---:|---|']
    for r in rows:
        for m in REP+METHODS:
            v=r['methods'][m];lines.append(f"| {r['scene']} | {m} | {v['successes']} | {fmt(v['path_length_valid']['mean'])} | {fmt(v['goal_error_returned']['mean'])} | {fmt(v['query_s']['p50'])}/{fmt(v['query_s']['p95'])} | {fmt(v['clearance_valid']['mean'])} | {v['failures']} |")
    lines+=['','## 范围与不能混淆的结论','',
        '- 这是OMPL-derived归一化固定朝向椭球任务，不是原OMPL SE(3)复杂机器人，也不是论文原表复现。18配置包含同源场景变体；aggregate另给unique-source-asset重采样。',
        '- Splat-Nav保留官方GSplatVoxel→碰撞集合→凸走廊→Bezier QP；用共同椭球外接球规划、共同椭球验收。端点连接先验碰再进入走廊，不允许瞬移；两个Splat组均将每个QP走廊裁剪到共同workspace。',
        '- FOCI保留官方A*拟合→Warp卷积→B-spline/IPOPT、原碰撞代价权重。为共同任务加入线性起终点等式和三轴workspace约束，移除用路径长度覆盖最后加速度上界的行为；MA27改MUMPS，CPU运行。不得称完全未改官方配置。',
        '- FOCI仍是soft collision cost，不保证无碰撞；Splat内部球包络比共同椭球保守。差异必须保留，不能凭本表给原论文泛化排名。',
        '- 四个论文核心组以native occupied 2σ支撑作为障碍适配；它不是GMMap occupied/free联合占据后验。表征轴则使用原生后验，所以两个实验轴不能合并排序。',
        '- +free只影响初始化：Splat在原网格路线中提出局部free支撑shortcut，仍由原障碍网格否决，优化失败回原路线；FOCI偏置官方初始A*代价，NLP相同。不是只允许free连通子图通行。',
        '- 所有成功均需通过独立原始全mesh的端点、workspace和白化折线净空验收。它不是闭合实体内部判定，也不是未采样连续样条/动力学安全证书。',
        '- 不删失败、不以solver success代替导航成功，不只比较各自成功集合的长度。路径差值仅在共同成功任务上统计。',
        '- 0.05是最大边归一化为10后的源坐标单位，不是米。覆盖率为工作空间内面积加权表面样本估计；椭球支撑覆盖不等于占据分类正确率。',
        '- 三个seed是确定性任务的性能重复，不是60独立任务；CPU并行时长不与论文GPU运行时比较。所有图与表只描述实测，不预设GMMap或free获胜。','',
        f'原始四组：`{a.root}`；表征轴：`{a.representation}`。完整逐场景资源、失败、配对、来源在JSON中。']
    if 'foci_reuse_receipt' in provenance:
        lines+=['','FOCI两组复用v2完整结果；Splat两组在补齐workspace走廊约束后完整重跑。FOCI相关AST、完整依赖模块及输入哈希均通过等价核验，来源收据见manifest。不能将复用称为重新运行，也不把跨批次耗时当作严格隔离的性能排名。']
    (a.out/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({m:v['pooled']['successes'] for m,v in aggregate.items()}),flush=True)


if __name__=='__main__':main()
