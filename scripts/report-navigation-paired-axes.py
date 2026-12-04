#!/usr/bin/env python3
"""Report both causal axes separately; retain every failed request."""
import argparse
from collections import Counter
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from gmmapro.navigation.ompl_common import save,sha

METHODS=['voxel_common','gmmap_common','gmmap_free','gmmap_shuffled']
LABELS=['A: voxel + common A*','B: GMMap + common A*','C: GMMap + free proposals','D: GMMap + shuffled proposals']


def stats(values):
    x=np.array([v for v in values if v is not None and np.isfinite(v)],float)
    return dict(n=len(x),mean=float(x.mean()) if len(x) else None,std=float(x.std(ddof=1)) if len(x)>1 else (0. if len(x) else None),
                p50=float(np.percentile(x,50)) if len(x) else None,p95=float(np.percentile(x,95)) if len(x) else None)


def bootstrap(x):
    x=np.asarray(x,float);rng=np.random.default_rng(0)
    if not len(x):return dict(mean=None,std=None,ci95=[None,None],resampling_unit='scene_config')
    boot=x[rng.integers(0,len(x),(10000,len(x)))].mean(1)
    return dict(mean=float(x.mean()),std=float(x.std(ddof=1)),ci95=np.percentile(boot,[2.5,97.5]).tolist(),resampling_unit='scene_config')


def summary(rows):
    successes=[r for r in rows if r['success']]
    return dict(requests=len(rows),returned=sum(r['samples'] is not None for r in rows),successes=len(successes),success_rate=len(successes)/len(rows),
        failures=dict(Counter(r.get('error',r['status'] if r['status']!='ok' else r['validation']['reason']) for r in rows if not r['success'])),
        query_s=stats([r['query_s'] for r in rows]),validation_s=stats([r['validation_s'] for r in rows]),
        expansions=stats([r.get('expansions') for r in rows]),map_point_queries=stats([r.get('point_queries') for r in rows]),
        repairs=stats([r.get('repairs') for r in rows]),path_length_valid=stats([r['validation']['path_length'] for r in successes]),
        stretch_valid=stats([r['stretch'] for r in successes]),goal_error_returned=stats([r['validation'].get('goal_error') for r in rows]),
        clearance_valid=stats([r['validation']['minimum_clearance_lower_bound'] for r in successes]),
        per_seed={str(s):sum(r['success'] for r in rows if r['seed']==s)/max(1,sum(r['seed']==s for r in rows)) for s in [0,1,2]})


def wire(ax,means,covs,color,limit=80):
    u=np.linspace(0,2*np.pi,14);v=np.linspace(0,np.pi,8)
    ball=np.stack([np.outer(np.cos(u),np.sin(v)),np.outer(np.sin(u),np.sin(v)),np.outer(np.ones_like(u),np.cos(v))],-1)
    for i in np.linspace(0,len(means)-1,min(limit,len(means)),dtype=int):
        w,r=np.linalg.eigh(covs[i]);p=ball@np.diag(np.sqrt(w))@r.T+means[i]
        ax.plot_wireframe(p[:,:,0],p[:,:,1],p[:,:,2],color=color,alpha=.22,linewidth=.4)


def scene_plot(source,data,out,voxel_path):
    scene=source.name;mesh=np.load(source/'mesh.npz')['triangles'];view=mesh[np.linspace(0,len(mesh)-1,min(2500,len(mesh)),dtype=int)]
    occ=np.load(source/'occupied_geometry.npz');free=np.load(source/'free_geometry.npz')
    packet=json.loads((source/'tasks.json').read_text());hi=packet['bounds']['hi'];fig=plt.figure(figsize=(18,14))
    titles=['Original mesh (display <=2500 faces)','Native occupied 1 sigma (display <=80)','Native free 1 sigma (display <=80)']+LABELS
    for k,title in enumerate(titles):
        ax=fig.add_subplot(3,3,k+1,projection='3d');ax.add_collection3d(Poly3DCollection(view,facecolor='gray',alpha=.16,edgecolor='none'))
        if k==1:wire(ax,occ['means'],occ['covariances'],'crimson')
        if k==2:wire(ax,free['means'],free['covariances'],'green')
        if k>=3:
            rows=[r for r in data['rows'] if r['method']==METHODS[k-3] and r['seed']==0]
            for r in rows:
                if r['samples'] is None:continue
                xyz=np.array(r['samples']);ax.plot(*xyz.T,color='green' if r['success'] else 'red',alpha=.7 if r['success'] else .18,lw=1)
            title+=f"\n{sum(r['success'] for r in rows)}/20 valid (seed 0)"
            exemplar=next((r for r in rows if r['success']),None)
            if exemplar:
                xyz=np.array(exemplar['samples']);sel=np.linspace(0,len(xyz)-1,min(5,len(xyz)),dtype=int)
                wire(ax,xyz[sel],np.tile(np.diag(np.array(data['manifest']['config']['robot_axes'])**2),(len(sel),1,1)),'blue',limit=5)
        ax.set(title=title,xlim=(0,hi[0]),ylim=(0,hi[1]),zlim=(0,hi[2]),xlabel='x (normalized)',ylabel='y',zlabel='z');ax.set_box_aspect(np.maximum(hi,.1))
    ax=fig.add_subplot(3,3,8);ax.axis('off');ax.text(0,1,'Two separate questions\n\nA vs B: representation\nB vs C: free-guided planning\nD vs C: free direction vs extra edges\n\nSame observations / tasks / robot\nSame A* / collision rules / shortcut\nGreen: independently valid\nRed: rejected returned paths\nBlue ellipsoids: robot samples\n\nWireframes show supports, not solid\nobstacles or certified free volumes.',va='top',fontsize=12)
    field=np.load(voxel_path);ix=np.argwhere(field>0);count=len(ix)
    ix=ix[np.linspace(0,len(ix)-1,min(4000,len(ix)),dtype=int)]
    centers=(ix+.5)*np.array(hi)/np.array(field.shape)
    ax=fig.add_subplot(3,3,9,projection='3d');ax.add_collection3d(Poly3DCollection(view,facecolor='gray',alpha=.10,edgecolor='none'))
    ax.scatter(*centers.T,s=2,alpha=.35,color='purple')
    ax.set(title=f'Voxel occupied centers: {count} (show <=4000)',xlim=(0,hi[0]),ylim=(0,hi[1]),zlim=(0,hi[2]),xlabel='x (normalized)',ylabel='y',zlabel='z');ax.set_box_aspect(np.maximum(hi,.1))
    fig.suptitle(scene+' | controlled representation and free-guidance axes',fontsize=16);fig.tight_layout();fig.savefig(out/(scene+'.png'),dpi=120);plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    config=json.loads((a.root/'config.resolved.json').read_text());data={};rows=[];provenance={}
    for scene in config['scenes']:
        path=a.root/scene/'results.json'
        if not path.exists():raise ValueError('missing scene, refuse complete report: '+scene)
        d=json.loads(path.read_text());assert d['complete'];assert d['manifest']['config']==config
        expected={(m,s,t) for m in METHODS for s in range(3) for t in range(20)}
        keys=[(r['method'],r['seed'],r['task']) for r in d['rows']]
        assert len(keys)==240 and set(keys)==expected,'missing or duplicate requests'
        source=Path(config['input_root'])/scene
        for name,hashval in d['manifest']['inputs'].items():assert sha(source/name)==hashval
        methods=d['manifest']['methods']
        for key in ['collision_mask_sha256','local_graph_sha256']:
            assert len({methods[m][key] for m in METHODS[1:]})==1
        detail={m:summary([r for r in d['rows'] if r['method']==m]) for m in METHODS}
        for m in METHODS:detail[m]['preprocessing']=methods[m]
        rows.append(dict(scene=scene,methods=detail,storage={k:d['manifest'][k] for k in ['native_map_bytes','voxel_map_bytes','voxel_compressed_bytes']},
                         voxel_build_s=d['manifest']['voxel_build_s'],native_build_s=d['manifest']['source_manifest']['build_s'],peak_worker_rss_bytes=d['peak_rss_bytes']))
        data[scene]=d;provenance[scene]=dict(path=str(path),sha256=sha(path),manifest=d['manifest'])
    aggregate={m:dict(pooled=summary([r for d in data.values() for r in d['rows'] if r['method']==m]),
                       scene_success=bootstrap([r['methods'][m]['success_rate'] for r in rows])) for m in METHODS}
    paired={}
    for label,base,candidate in [('representation','voxel_common','gmmap_common'),('free_guidance','gmmap_common','gmmap_free'),('direction_control','gmmap_shuffled','gmmap_free')]:
        per_scene=[]
        for scene,d in data.items():
            left={(r['seed'],r['task']):r for r in d['rows'] if r['method']==base};right={(r['seed'],r['task']):r for r in d['rows'] if r['method']==candidate}
            both=[k for k in sorted(left) if left[k]['success'] and right[k]['success']]
            per_scene.append(dict(scene=scene,common_successes=len(both),success_rate_delta=(sum(r['success'] for r in right.values())-sum(r['success'] for r in left.values()))/60,
                path_length_delta=stats([right[k]['validation']['path_length']-left[k]['validation']['path_length'] for k in both]),
                query_delta_all=stats([right[k]['query_s']-left[k]['query_s'] for k in sorted(left)]),
                expansions_delta_all=stats([right[k]['expansions']-left[k]['expansions'] for k in sorted(left) if 'expansions' in left[k] and 'expansions' in right[k]])))
        paired[label]=dict(base=base,candidate=candidate,scene_wise=per_scene,success_delta_ci=bootstrap([r['success_rate_delta'] for r in per_scene]),
                           query_delta_ci=bootstrap([r['query_delta_all']['mean'] for r in per_scene]),
                           length_delta_common_success_ci=bootstrap([r['path_length_delta']['mean'] for r in per_scene if r['path_length_delta']['n']]),
                           expansions_delta_ci=bootstrap([r['expansions_delta_all']['mean'] for r in per_scene if r['expansions_delta_all']['n']]))
    a.out.mkdir(parents=True,exist_ok=True)
    save(a.out/'scene_metrics.json',rows);save(a.out/'aggregate.json',dict(complete=True,requests=4320,config=config,methods=aggregate,paired=paired))
    save(a.out/'source_manifest.json',provenance)
    for scene,d in data.items():scene_plot(Path(config['input_root'])/scene,d,a.out,a.root/scene/'voxel_logodds.npy')
    fig,axes=plt.subplots(2,1,figsize=(16,10));x=np.arange(len(rows))
    for ax,methods,title in [(axes[0],METHODS[:2],'Axis 1: representation (same planner)'),(axes[1],METHODS[1:],'Axis 2: free guidance (same native occupancy)')]:
        w=.7/len(methods)
        for i,m in enumerate(methods):ax.bar(x+(i-(len(methods)-1)/2)*w,[r['methods'][m]['success_rate'] for r in rows],w,label=LABELS[METHODS.index(m)])
        ax.set_xticks(x);ax.set_xticklabels(config['scenes'],rotation=45,ha='right');ax.set_ylim(0,1);ax.set_title(title);ax.set_ylabel('mesh-validated success');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(a.out/'two_axes_success.png',dpi=150);plt.close(fig)
    fmt=lambda x:'NA' if x is None else f'{x:.3f}'
    lines=['# 两个独立实验轴：OMPL.app 18配置完整重测','',
        '18配置×20任务×3重复×4组＝4320请求，全部记录并核验；不是原OMPL SE(3)或官方Splat/FOCI论文复现。',
        'A/B只改变地图建图读出；B/C只改变free结构指导的宏连接；D控制同源、同长度提议的方向信息。所有组使用同一C++ A*、同一机器人数值采样、端点连接、lazy边验证与shortcut。',
        'B/C/D保留完全相同的原生occupied/free占据后验；“不用free”指不用free形状指导规划，不是删掉free概率证据。', '',
        '| 组 | 成功/请求 | 场景成功率mean±std | 95%配置bootstrap CI | query mean/P95 s |',
        '|---|---:|---:|---|---|']
    for m,label in zip(METHODS,LABELS):
        d=aggregate[m];s=d['scene_success'];q=d['pooled']['query_s']
        lines.append(f"| {label} | {d['pooled']['successes']}/1080 | {s['mean']:.4f}±{s['std']:.4f} | {s['ci95'][0]:.4f}–{s['ci95'][1]:.4f} | {q['mean']:.4f}/{q['p95']:.4f} |")
    lines+=['','## 三个独立配对','','| 轴 | candidate − base | 成功率差95% CI | 全请求耗时差mean s |','|---|---:|---|---:|']
    for label,pair in paired.items():
        v=pair['success_delta_ci'];lines.append(f"| {label} | {v['mean']:.4f} | {v['ci95'][0]:.4f}–{v['ci95'][1]:.4f} | {pair['query_delta_ci']['mean']:.4f} |")
    lines+=['','## 逐场景（每组60次）','','| 场景 | A有效 | B有效 | C有效 | D有效 | native map bytes | voxel raw / compressed bytes |','|---|---:|---:|---:|---:|---:|---|']
    for row in rows:
        s=row['storage'];lines.append('| '+row['scene']+' | '+' | '.join(str(row['methods'][m]['successes']) for m in METHODS)+f" | {s['native_map_bytes']} | {s['voxel_map_bytes']} / {s['voxel_compressed_bytes']} |")
    lines+=['','## 全部路径与资源指标','','| 场景 | 方法 | 有效路径长度/伸长 | 目标误差(返回路径) | query P50/P95 s | 扩展数均值 | 构图总s | graph bytes | 失败原因 |','|---|---|---|---:|---|---:|---:|---:|---|']
    for row in rows:
        for m in METHODS:
            v=row['methods'][m];p=v['preprocessing'];lines.append(f"| {row['scene']} | {m} | {fmt(v['path_length_valid']['mean'])}/{fmt(v['stretch_valid']['mean'])} | {fmt(v['goal_error_returned']['mean'])} | {fmt(v['query_s']['p50'])}/{fmt(v['query_s']['p95'])} | {fmt(v['expansions']['mean'])} | {p['preprocess_s']:.3f} | {p['graph_bytes']} | {v['failures']} |")
    lines+=['','## 限制与复现','',
        '- 数值采样与有限观测不是物理安全保证；所有成功必须另通过完整原始mesh的独立净空、端点及workspace检查。unknown乐观策略对所有组相同。',
        '- 共同64³搜索图不是GMMap地图；直接map查询用于机器人支持、返回边和shortcut。分辨率固定，不声称已获得最优压缩/成功率Pareto。',
        '- 仅成功任务平均长度存在选择偏差，方法间长度比较以aggregate中的共同成功配对为准。',
        '- 18配置包含同几何不同任务变体；seed是重复运行，不能写成1080独立环境。',
        '- native序列化、voxel原始与压缩字节均给出；不能选择不利于baseline的压缩格式宣称优势。RSS是四组共存的worker峰值，不是单方法独立RSS。',
        '- CPU两个场景并行，查询含失败；完整构图成本包括宏连接构建，不以一次搜索耗时冒充端到端成本。',
        '', '原始输出：`'+str(a.root)+'`。协议：`docs/86_导航表征与自由椭球独立消融.md`。', '',
        '```bash','PYTHONPATH=src python scripts/run-navigation-paired-axes.py --root '+str(a.root)+' --workers 2',
        'PYTHONPATH=src python scripts/report-navigation-paired-axes.py --root '+str(a.root)+' --out '+str(a.out),'```']
    (a.out/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({m:a['pooled']['successes'] for m,a in aggregate.items()}),flush=True)


if __name__=='__main__':main()
