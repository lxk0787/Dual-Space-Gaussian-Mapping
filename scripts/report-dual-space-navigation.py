#!/usr/bin/env python3
"""Compact, auditable report; never merge incompatible map/robot protocols."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse


def ellipsoid(ax,mean,shape,color,alpha=.25):
    values,vectors=np.linalg.eigh(np.asarray(shape)[:2,:2])
    if values.min()<=0:return
    angle=np.degrees(np.arctan2(vectors[1,-1],vectors[0,-1]))
    ax.add_patch(Ellipse(np.asarray(mean)[:2],2*np.sqrt(values[-1]),2*np.sqrt(values[0]),
        angle=angle,facecolor=color,edgecolor=color,alpha=alpha,lw=.4))


def macro(rows,key):
    a=np.array([r[key] for r in rows],float)
    rng=np.random.RandomState(20261014)
    means=a[rng.randint(0,len(a),(10000,len(a)))].mean(1)
    return dict(mean=float(a.mean()),scene_std=float(a.std(ddof=1)) if len(a)>1 else None,
        scene_bootstrap95=np.percentile(means,[2.5,97.5]).tolist() if len(a)>1 else None,
        scenes=len(a))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=Path('reports/latest/navigation_dual_space_20261014'))
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    scenes=['office0','room0','kitti360-0000','semantickitti-0008'];native=[];audit=[]
    for scene in scenes:
        root=Path('/runs/native-field-navigation-20261014-v2')/scene
        marker=root/'complete.json'
        if not marker.exists():raise RuntimeError('unfinished scene '+scene)
        packet=json.loads(marker.read_text());assets=packet['assets'];geo=np.load(assets['geometry']['path'])
        nodes=np.load(root/'nodes.npz')['nodes'];origin=geo['origin']
        fig,axes=plt.subplots(2,2,figsize=(12,9))
        for column,arm in enumerate(packet['arms']):
            tasks=arm['tasks'];stats=arm['stats'];valid=[t for t in tasks if t['success']]
            timing=np.array([t['query_s'] for t in tasks])
            row=dict(scene=scene,method=arm['method'],tasks=len(tasks),success=len(valid),success_rate=len(valid)/len(tasks),
                mean_query_s=float(timing.mean()),p50_query_s=float(np.median(timing)),p95_query_s=float(np.percentile(timing,95)),
                build_s=stats['build_s'],field_build_s=packet['field_build_s'],graph_bytes=stats['graph_bytes'],
                cell_bytes=stats['cell_bytes'],field_calls=stats['field_calls'],cell_hits=stats['cell_hits'],
                valid_nodes=stats['valid_nodes'],total_nodes=stats['total_nodes'],edges=stats['edges'],
                longest_success_m=max([t['path_length'] for t in valid],default=None),
                bins=[dict(range=b,total=sum(t['distance_bin']==b for t in tasks),
                    success=sum(t['distance_bin']==b and t['success'] for t in tasks))
                    for b in sorted({tuple(t['distance_bin']) for t in tasks})],
                source=str(marker),failures={k:sum(t['status']==k for t in tasks) for k in sorted({t['status'] for t in tasks})})
            # tuple/list equality above must be canonicalized.
            for b in row['bins']:
                b['total']=sum(tuple(t['distance_bin'])==tuple(b['range']) for t in tasks)
                b['success']=sum(tuple(t['distance_bin'])==tuple(b['range']) and t['success'] for t in tasks)
            native.append(row)
            selected=max(valid,key=lambda t:t['path_length']) if valid else tasks[0]
            path=np.array(selected['path']) if selected['success'] else nodes[[selected['start'],selected['goal']]]
            for axis in axes[:,column]:
                axis.set_aspect('equal');axis.set_xlabel('original world X (m)');axis.set_ylabel('original world Y (m)')
            ax=axes[0,column];ax.scatter(nodes[:,0],nodes[:,1],s=3,c='#888888',alpha=.4)
            ax.plot(path[:,0],path[:,1],color='#117733' if selected['success'] else '#cc3311',
                    linestyle='-' if selected['success'] else '--',lw=2)
            ax.scatter(path[[0,-1],0],path[[0,-1],1],s=30,c=['#0066cc','#cc3311'])
            ax.set_title(arm['method']+'\n%d/%d model-certified queries'%(len(valid),len(tasks)))
            ax=axes[1,column];lower=path.min(0)-1;upper=path.max(0)+1
            for kind,color,cap in [('occupied','#cc5533',350),('free','#4488bb',80)]:
                means=geo[kind+'_means']+origin;covs=geo[kind+'_covariances']
                mask=np.all((means>=lower)&(means<=upper),axis=1);ids=np.flatnonzero(mask)
                if len(ids)>cap:ids=ids[np.linspace(0,len(ids)-1,cap).astype(int)]
                for i in ids:ellipsoid(ax,means[i],4*covs[i],color,.2)
            ax.plot(path[:,0],path[:,1],color='#117733' if selected['success'] else '#cc3311',
                    linestyle='-' if selected['success'] else '--')
            ax.set_xlim(lower[0],upper[0]);ax.set_ylim(lower[1],upper[1])
            ax.set_title('2-sigma statistical supports: occupied red / free blue\n'+
                ('longest validated example' if selected['success'] else 'first failed query, dashed line NOT a plan'))
        fig.suptitle(scene+' — native field contract, not physical collision validation')
        fig.tight_layout();fig.savefig(out/(scene+'_ellipsoids.png'),dpi=170);plt.close(fig)
        audit.append(json.loads((Path('/runs/native-navigation-evidence-20261014-v2')/(scene+'.json')).read_text()))
    aggregate={method:{key:macro([r for r in native if r['method']==method],key)
        for key in ['success_rate','build_s','mean_query_s']}
        for method in sorted({r['method'] for r in native})}
    (out/'scene_wise.json').write_text(json.dumps(native,indent=2)+'\n')
    (out/'aggregate.json').write_text(json.dumps(aggregate,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(12,4));xs=np.arange(len(scenes))
    for k,method in enumerate(sorted({r['method'] for r in native})):
        rows=[next(r for r in native if r['scene']==s and r['method']==method) for s in scenes]
        axes[0].bar(xs+(k-.5)*.32,[r['success_rate'] for r in rows],.32,label=method)
        axes[1].bar(xs+(k-.5)*.32,[r['build_s'] for r in rows],.32,label=method)
    for ax in axes:ax.set_xticks(xs);ax.set_xticklabels(scenes,rotation=20);ax.legend(fontsize=7)
    axes[0].set_ylabel('model-certified query rate');axes[1].set_ylabel('graph build seconds (excludes field loading)')
    fig.tight_layout();fig.savefig(out/'native_metrics.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for a in audit:ax.plot([0,.05,.1,.2],[a['accepted_ball_counts'][str(r)]/128 for r in [0,.05,.1,.2]],'o-',label=a['scene'])
    ax.set_xlabel('ball radius (m)');ax.set_ylabel('single-region bound acceptance');ax.legend();fig.tight_layout()
    fig.savefig(out/'native_evidence_bounds.png',dpi=170);plt.close(fig)
    compact_audit=[{k:v for k,v in a.items() if k not in ('rows','assets')} for a in audit]
    (out/'native_readout_audit.json').write_text(json.dumps(compact_audit,indent=2)+'\n')
    fixture=json.loads(Path('/runs/dual-space-corridor-20261014-v3/complete.json').read_text());fixture_rows=[]
    fscenes=sorted({r['scene'] for r in fixture['rows']});methods=sorted({r['method'] for r in fixture['rows']})
    fig,axes=plt.subplots(len(fscenes),len(methods),figsize=(15,12),squeeze=False)
    for i,scene in enumerate(fscenes):
        for j,method in enumerate(methods):
            rr=[r for r in fixture['rows'] if r['scene']==scene and r['method']==method]
            elapsed=np.array([r['elapsed_s'] for r in rr])
            fixture_rows.append(dict(scene=scene,method=method,success=sum(r['success'] for r in rr),trials=len(rr),
                mean_s=float(elapsed.mean()),std_s=float(elapsed.std(ddof=1)),p50_s=float(np.median(elapsed)),p95_s=float(np.percentile(elapsed,95))))
            packet=json.loads((Path('/runs/dual-space-corridor-20261014-v3')/(scene+'-'+method+'-s0.json')).read_text())
            geom=packet['geometry'];ax=axes[i,j]
            for c,q in zip(geom['free_means'],geom['free_shapes']):ellipsoid(ax,c,q,'#44aa77',.12)
            for c,q in zip(geom['occupied_means'],geom['occupied_shapes']):ellipsoid(ax,c,q,'#777777',.5)
            for r in rr:
                if 'samples' in r:
                    p=np.array(r['samples']);ax.plot(p[:,0],p[:,1],alpha=.7)
            p=np.array(rr[0]['samples'])
            for pose in p[::20]:
                c,s=np.cos(pose[3]),np.sin(pose[3]);rot=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
                ellipsoid(ax,pose[:3],rot@np.array(geom['robot_shape'])@rot.T,'#2266aa',.22)
            ax.set_aspect('equal');ax.set_xlim(-3,3);ax.set_ylim(-1.8,1.8)
            ax.set_title(scene+'\n'+method+'\n%d/3 continuous certificates'%sum(r['success'] for r in rr),fontsize=9)
    fig.tight_layout();fig.savefig(out/'corridor_ablation.png',dpi=170);plt.close(fig)
    (out/'fixture_scene_wise.json').write_text(json.dumps(fixture_rows,indent=2)+'\n')
    foci_path=Path('/runs/foci-mumps-adapted-20261014-v2/clearance.json')
    foci=json.loads(foci_path.read_text()) if foci_path.exists() else dict(status='clearance pending')
    (out/'foci_adapted.json').write_text(json.dumps(foci,indent=2)+'\n')
    tight_rows=[]
    for scene in scenes:
        root=Path('/runs/native-field-navigation-20261014-v3')/scene
        for method in ('native_field_direct','native_field_free_cache'):
            path=root/(method+'.json')
            if not path.exists():
                tight_rows.append(dict(scene=scene,method=method,status='pending',source=str(path)));continue
            packet=json.loads(path.read_text());stats=packet['stats'];tasks=packet['tasks']
            tight_rows.append(dict(scene=scene,method=method,status='finished',source=str(path),
                success=sum(t['success'] for t in tasks),tasks=len(tasks),build_s=stats['build_s'],
                valid_nodes=stats['valid_nodes'],total_nodes=stats['total_nodes'],edges=stats['edges'],
                largest_component=stats['largest_component'],field_calls=stats['field_calls']))
    (out/'tight_bound_progress.json').write_text(json.dumps(tight_rows,indent=2)+'\n')
    mesh_rows=[]
    for scene in ('office0','room0'):
        path=Path('/runs/native-navigation-replica-mesh-20261014-v2')/(scene+'.json')
        if path.exists():
            packet=json.loads(path.read_text())
            for method in ('native_field_direct','native_field_free_cache'):
                rr=[r for r in packet['rows'] if r['method']==method]
                mesh_rows.append(dict(scene=scene,method=method,source=str(path),tasks=len(rr),
                    native_success=sum(r['success'] for r in rr),mesh_surface_certified=sum(r['mesh_surface_certificate'] for r in rr),
                    triangulation=packet['triangulation'],triangles=packet['triangles']))
    (out/'independent_mesh_audit.json').write_text(json.dumps(mesh_rows,indent=2)+'\n')
    lines=['# 双空间导航：实现与分轨实验','',
        '**本轮完成模块实现和下述离线实验，但没有证明室外长距离优越性或完整实时机器人导航。**','',
        '## 1. 新实现','',
        '- native occupied/free 加权读出与球域/椭球域上界；保留支撑截断、权重、归一化、unknown prior。',
        '- 自由单元整段 Bezier 扫掠体约束；朝向切片初始化；自适应 gamma 硬碰撞约束；独立连续验证。',
        '- xyz/yaw 速度、加速度的连续导数 hull 时间缩放；不等于差速车辆/力矩动力学。',
        '- 更新覆盖区域触发证书失效，包含新插入、融合前后、删除；未知增量清空缓存。缓存接口尚未接在线地图线程。','',
        '## 2. 四个原生地图：同一协议直接查询 vs free-cell 加速','',
        '机器人球半径0.1m；相机位置任务，不是地面车辆。占据均值上界<0.2、已知证据>=1；未使用GT校准，**不是实际碰撞概率**。',
        '完整地图、512轨迹节点上限和256 free-center候选；同一端点/同一风险规则。所有端点失败保留。',
        'free-cache 仅是保守预验证单元加速，不代表原生free椭球已经是安全通道。','',
        '| scene | method | 成功/任务 | 构图秒 | 查询P50/P95毫秒 | 最长成功米 |',
        '|---|---|---:|---:|---:|---:|']
    for r in native:lines.append('|%s|%s|%d/%d|%.3f|%.3f / %.3f|%s|'%(r['scene'],r['method'],r['success'],r['tasks'],r['build_s'],r['p50_query_s']*1000,r['p95_query_s']*1000,str(r['longest_success_m'])))
    lines+=['','### 独立Replica网格核验','',
        '完整读取全部四边形面、明确fan三角化；距离函数1-Lipschitz，沿折线每≤2cm采样，最小距离减半步长再减机器人半径，得到连续表面净空下界。',
        '不推断非闭合网格内外，不称真实物理安全。第一次Open3D直接读四边形中途报错的审计已作废；只使用v2。']
    for r in mesh_rows:lines.append('- %s / %s：native通过%d/%d，完整三角化网格表面净空认证%d/%d。'%(r['scene'],r['method'],r['native_success'],r['tasks'],r['mesh_surface_certified'],r['tasks']))
    lines+=['','构图/字段加载不能从端到端成本中删除。各距离段和失败类型见scene_wise.json；macro/场景bootstrap见aggregate.json。',
        '宏统计只有4个异质开发地图，CI不能证明跨数据集泛化；seed只改变任务选择，不是3张独立地图。','',
        '## 3. 机制实验（不是论文场景）','',
        '| fixture | method | 连续验证 | 平均秒±std |','|---|---|---:|---:|']
    for r in fixture_rows:lines.append('|%s|%s|%d/%d|%.3f ± %.3f|'%(r['scene'],r['method'],r['success'],r['trials'],r['mean_s'],r['std_s']))
    lines+=['','### 同阈值的二次型对偶界补充实验','',
        '以下是区域界算法的更换，不是放宽风险阈值。未完成项明确标为pending；不得只引用已经完成的最好结果。',
        '|scene|method|状态|成功/任务|构图秒|最大连通块|','|---|---|---|---:|---:|---:|']
    for r in tight_rows:
        lines.append('|%s|%s|%s|%s|%s|%s|'%(r['scene'],r['method'],r['status'],
            '%d/%d'%(r['success'],r['tasks']) if r['status']=='finished' else '—',
            '%.3f'%r['build_s'] if r['status']=='finished' else '—',r.get('largest_component','—')))
    if 'rows' in foci:
        fr=foci['rows']
        lines+=['','### FOCI MUMPS适配版实测摘要','',
            '18次运行 = 同6对任务×3seed，不是18个独立场景。',
            '- solver收敛：%d/%d；采样净空通过：%d/%d。'%(sum(r['solver_success'] for r in fr),len(fr),sum(r['sampled_clearance_pass'] for r in fr),len(fr)),
            '- 平均目标位置误差：%.4f（官方demo缩放单位）；平均规划时间：%.4fs。'%(np.mean([r['goal_position_error'] for r in fr]),np.mean([r['elapsed_s'] for r in fr])),
            '- 不能把18次solver收敛写成18次到达目标。保留官方软终点和约束逻辑，未为提高结果而私改。']
    lines+=['','原始v1包含不连通自由通道，失败保留；v2仅点约束仍越界；v3改为整段约束。开放通道中额外约束更慢，不能只报告窄通道收益。','',
        '## 4. 官方/适配基线分开','',
        '- Splat-Nav Stonehenge官方checkpoint与100任务×3seed结果复用 `../navigation_longrange_paper_20261013/`；不可与上述native地图/机器人跨表排名。',
        '- FOCI官方demo PLY×20、6对任务×3seed，**只把MA27改为MUMPS**；其余官方代码包括软终点、start容差及ubg[-1]行为均保留。',
        '- FOCI返回 solver success 不代表到达目标；foci_adapted.json单列终点误差、长度和采样净空。净空仅201时刻×3球、1-sigma统计实体，不是连续/真实世界验碰。',
        '- HRM CMake在OMPL缺失处失败；未编造结果。CDC官方acados及FOCI许可MA27完整复现仍缺。','',
        '## 5. 仍需完成、不能预支的结论','',
        '室外全局连通性、原生风险与独立GT/碰撞传感器的校准、连续场景覆盖、地面非完整动力学；原生free椭球直接构造大尺度朝向通道；官方HRM/CDC及其共同机器人评测。',
        '目前支持模块之间的接口与数学验证，不意味着所有地图已达到规划成功或优于论文。','',
        '## 6. 原始数据和复现','',
        '```bash',
        'CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/audit-native-navigation-evidence.py --runs-root /runs/NEW-native-audit',
        'CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/run-native-field-navigation.py --runs-root /runs/NEW-native-navigation',
        'CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/run-dual-space-corridor-checks.py --runs-root /runs/NEW-corridor',
        'OPENBLAS_NUM_THREADS=1 PYTHONPATH=src pytest -q',
        'ctest --test-dir third_party/GMMap/build-cpu --output-on-failure','```','',
        '原始结果：`/runs/native-navigation-evidence-20261014-v2/`、`/runs/native-field-navigation-20261014-v2/`、`/runs/dual-space-corridor-20261014-v3/`、`/runs/foci-mumps-adapted-20261014-v2/`。',
        '初次native审计v1存在tuple转置/轨迹schema错误，标记无效并保留日志；主结果仅用修正后的v2。',
        '每个实验保存执行时源码hash；后续新增模块使当前目录hash变化，不可把新源码的重跑静默并入旧结果。']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    import html
    pictures=sorted(out.glob('*.png'))
    (out/'gallery.html').write_text('<!doctype html><meta charset="utf-8"><title>Dual-space navigation</title>'
        '<style>body{max-width:1300px;margin:auto;font:16px sans-serif}img{width:100%}</style>'
        '<h1>双空间导航实验</h1><p>参考 README.md；统计模型证书不等于物理安全。失败与待完成项均保留。</p>'
        +''.join('<h2>'+html.escape(p.name)+'</h2><img src="'+html.escape(p.name)+'">' for p in pictures))


if __name__=='__main__':main()
