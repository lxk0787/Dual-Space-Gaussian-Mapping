#!/usr/bin/env python3
"""Validated report for fixed tasks: historical, capsule, native-free proposals."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

SCENES=['office0','room0','kitti360-0000','semantickitti-0008']


def save(p,value):p.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def stats(packet):
    tasks=packet['tasks'];ok=[r for r in tasks if r['success']]
    smooth=[r for r in ok if r.get('refinement',{}).get('success')]
    latency=np.array([r['query_s']+r.get('refinement',{}).get('seconds',0) for r in tasks])
    setup=sum(packet.get(k,0) for k in ('field_build_s','graph_build_s','free_cells_build_s','proposal_s'))
    return dict(tasks=len(tasks),success=len(ok),success_rate=len(ok)/len(tasks),smooth_success=len(smooth),
        failures=dict(Counter(r['status'] for r in tasks if not r['success'])),
        refinement_failures=dict(Counter(r['refinement']['status'] for r in ok if 'refinement' in r and not r['refinement']['success'])),
        path_mean=float(np.mean([r['path_length'] for r in ok])) if ok else None,
        ratio_median=float(np.median([r['path_length']/r['straight_distance'] for r in ok])) if ok else None,
        longest_path=max([r['path_length'] for r in ok],default=None),
        largest_straight=max([r['straight_distance'] for r in ok],default=None),
        query_mean=float(latency.mean()),query_p50=float(np.median(latency)),query_p95=float(np.percentile(latency,95)),
        setup_s=setup,total_s=setup+float(latency.sum()),nodes=packet.get('nodes'),
        field_calls=packet.get('checks'),rejections=packet.get('rejections'),
        free_cells_accepted=sum(r['accepted'] for r in packet.get('free_cells',[])),free_hits=packet.get('hits'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs-root',type=Path,required=True)
    p.add_argument('--proposal-root',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);rows=[];raw={};sources={}
    for scene in SCENES:
        packets={}
        for arm in ('base','free_hint'):
            f=a.runs_root/scene/(arm+'.json');d=json.loads(f.read_text())
            if not d.get('complete'):raise ValueError('incomplete '+str(f))
            packets[arm]=d;sources[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
        historical=Path('/runs/native-field-navigation-20261014-v3')/scene/'native_field_direct.json'
        d=json.loads(historical.read_text());d['graph_build_s']=d['stats']['build_s'];packets['old_sparse']=d
        if a.proposal_root and (a.proposal_root/scene/'complete.json').exists():
            f=a.proposal_root/scene/'complete.json';d=json.loads(f.read_text())
            if not d.get('complete'):raise ValueError('incomplete proposal')
            packets['native_proposals']=d;sources[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
        keys=lambda packet:[(r['seed'],r['start'],r['goal'],r['distance_bin']) for r in packet['tasks']]
        if any(keys(d)!=keys(packets['base']) for d in packets.values()):raise ValueError('task mismatch')
        for arm,packet in packets.items():
            item=dict(scene=scene,method=arm,**stats(packet))
            item['per_seed']={str(seed):stats(dict(packet,tasks=[r for r in packet['tasks'] if r['seed']==seed])) for seed in (0,1,2)}
            item['distance_bins']={str(b):dict(tasks=sum(r['distance_bin']==b for r in packet['tasks']),
                successes=sum(r['success'] and r['distance_bin']==b for r in packet['tasks']))
                for b in sorted({tuple(r['distance_bin']) for r in packet['tasks']}) for b in [list(b)]}
            rows.append(item)
        raw[scene]=packets
    save(a.out/'scene_wise.json',rows);save(a.out/'source_manifest.json',sources)
    up=Path('/data/external/navigation_references/splatnav')
    save(a.out/'official_source.json',dict(commit=subprocess.check_output(['git','-C',str(up),'rev-parse','HEAD'],text=True).strip(),
        file='splatplan/spline_utils.py',sha256=hashlib.sha256((up/'splatplan/spline_utils.py').read_bytes()).hexdigest(),
        status=subprocess.check_output(['git','-C',str(up),'status','--porcelain'],text=True),
        scope='unchanged official Bezier QP; native field corridor adapter, not full Splat-Nav reproduction'))
    rng=np.random.RandomState(0);aggregate={}
    for arm in ('old_sparse','base','free_hint'):
        subset=[r for r in rows if r['method']==arm];v=np.array([r['success_rate'] for r in subset])
        boot=v[rng.randint(0,len(v),(10000,len(v)))].mean(1)
        aggregate[arm]=dict(scene_macro=float(v.mean()),scene_std=float(v.std()),bootstrap95=np.percentile(boot,[2.5,97.5]).tolist(),
            scope='4 heterogeneous development maps; seeds resample endpoints, not independent map realizations')
    save(a.out/'aggregate.json',aggregate)
    fig,axes=plt.subplots(1,3,figsize=(15,4));colors={'old_sparse':'#999999','base':'#0072b2','free_hint':'#009e73','native_proposals':'#d55e00'}
    for j,arm in enumerate(colors):
        rr=[next((r for r in rows if r['scene']==s and r['method']==arm),None) for s in SCENES]
        for k,key in enumerate(('success_rate','ratio_median','query_mean')):
            axes[k].bar(np.arange(4)+(j-1.5)*.19,[r[key] if r and r[key] is not None else np.nan for r in rr],.19,label=arm,color=colors[arm])
    for ax,title in zip(axes,['Fixed-task success rate','Median path / straight (successful only)','Query + refinement seconds (all tasks)']):
        ax.set_title(title);ax.set_xticks(np.arange(4));ax.set_xticklabels(SCENES,rotation=20,ha='right');ax.grid(axis='y',alpha=.2)
    axes[2].set_yscale('log');axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(a.out/'metrics.png',dpi=160);plt.close(fig)
    paired=[]
    for scene,packets in raw.items():
        old=packets['old_sparse']['tasks'];new=packets.get('native_proposals',packets['base'])['tasks']
        matched=[i for i,(x,y) in enumerate(zip(old,new)) if x['success'] and y['success']]
        for i in matched:paired.append(dict(scene=scene,task=i,old_length=old[i]['path_length'],new_length=new[i]['path_length']))
        candidates=[i for i,r in enumerate(new) if r['success']]
        if not candidates:continue
        # Deterministic display selection: longest successful straight distance.
        index=max(candidates,key=lambda i:new[i]['straight_distance']);task=new[index]
        assetroot=Path('/runs/global-ellipsoid-navigation-20261013' if '-' in scene else '/runs/navigation-v3-20261010')/scene
        geo=np.load(assetroot/'geometry.npz');origin=geo['origin'];dims=[0,2] if scene.startswith('semantic') else [0,1]
        path=np.array(task['path'])-origin;center=(path.min(0)+path.max(0))/2;extent=np.ptp(path,axis=0)+6
        fig,axes=plt.subplots(3,1,figsize=(12,13))
        for ax in axes:
            for name,color in [('occupied','#b76055'),('free','#419a67')]:
                means=geo[name+'_means'];cov=geo[name+'_covariances']
                keep=np.flatnonzero(np.all(np.abs(means[:,dims]-center[dims])<extent[dims]/2+5,axis=1))
                if len(keep)>600:keep=keep[np.linspace(0,len(keep)-1,600).astype(int)]
                if ax==axes[0]:ax.scatter(means[keep,dims[0]],means[keep,dims[1]],s=2,c=color,alpha=.35)
                else:
                    for j in keep:
                        q=cov[j][np.ix_(dims,dims)];eig,v=np.linalg.eigh(q)
                        if eig.min()<=0:continue
                        angle=np.degrees(np.arctan2(v[1,1],v[0,1]))
                        ax.add_patch(Ellipse(means[j,dims],2*np.sqrt(eig[1]),2*np.sqrt(eig[0]),angle=angle,
                            edgecolor=color,facecolor='none',linewidth=.45,alpha=.35))
            ax.plot(path[:,dims[0]],path[:,dims[1]],color='#0072b2',lw=2,label='new certified path')
            ax.scatter(path[[0,-1],dims[0]],path[[0,-1],dims[1]],c=['green','red'],s=60,zorder=5)
            ax.set_aspect('equal');ax.set_xlim(center[dims[0]]-extent[dims[0]]/2,center[dims[0]]+extent[dims[0]]/2)
            ax.set_ylim(center[dims[1]]-extent[dims[1]]/2,center[dims[1]]+extent[dims[1]]/2)
            ax.set_xlabel('world '+['x','y','z'][dims[0]]+' - origin (m)');ax.set_ylabel('world '+['x','y','z'][dims[1]]+' - origin (m)')
            ax.grid(alpha=.15)
        if old[index]['success']:
            xyz=np.array(old[index]['path'])-origin;axes[0].plot(xyz[:,dims[0]],xyz[:,dims[1]],color='#d55e00',ls='--',lw=2,label='old sparse path')
        refine=task.get('refinement',{})
        if refine.get('success'):
            xyz=np.array(refine['path'])-origin;axes[2].plot(xyz[:,dims[0]],xyz[:,dims[1]],color='#cc79a7',lw=2,label='official Bezier')
        axes[0].set_title(scene+' — task '+str(index)+'; longest successful straight-distance task; fixed endpoint list')
        axes[1].set_title('Native occupied (red) / free (green) Gaussian ellipsoids: 1-sigma 2D projections, display subsample')
        axes[2].set_title('Same ellipsoids + '+('certified official Bezier' if refine.get('success') else 'certified polyline fallback (no smooth success claim)'))
        for ax in axes:ax.legend(fontsize=8)
        fig.tight_layout();fig.savefig(a.out/(scene+'.png'),dpi=150);plt.close(fig)
    save(a.out/'paired_lengths.json',paired)
    table=['|场景|方法|通过/任务|平滑通过|最长路径m|查询+平滑P50/P95秒|启动秒|',
           '|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        table.append('|{scene}|{method}|{success}/{tasks}|{smooth_success}|{longest_path}|{query_p50:.3f}/{query_p95:.3f}|{setup_s:.2f}|'.format(**r))
    text='''# 导航修复：固定任务、完整失败记录

这是几何分支上的离线球机器人实验，不是汽车动力学或物理安全证明。
`base` / `free_hint` 共享所有输入、安全阈值及未知拒绝规则；后者只增加预认证自由椭球快速通过。
`native_proposals` 额外使用自由Gaussian中心作为搜索候选，仍由同一检查器验证；节点预算不同，不能当等预算优越性结论。

## 完整结果

'''+ '\n'.join(table)+'''

查询时间包含实际碰撞验证与成功路径的平滑尝试；不能用旧图查询的微秒时间冒充端到端规划。
旧版本启动列只记录已知构图时间，缺少其field加载，不宜与新版本端到端成本直接排名。
同一批任务共享边缓存，时间是冷/热混合；不是在线FPS。
成功路径长度均值可能受成功任务集合变化影响；同任务路径比较另见 paired_lengths.json。

## 实现变化及边界

- 长线段大球改为局部胶囊/有向盒界；未知和无效原生组件仍拒绝。
- 空间尺度采样、方向/距离分层连接、Lazy A*和经同一检查器认证的捷径。
- Splat-Nav真实6阶Bezier QP后端，适配原生场认证的局部走廊；不是完整官方Splat-Nav碰撞前端复现。
- 自由单元未覆盖时回退基础检查；绝不是只能在自由单元并集中规划。
- 自由Gaussian提议可以帮助连接缺少采样的已知空间，但不能把真正未观测空间当作安全。
- 单走廊的上游变量未初始化由重复同一走廊处理；v1运行的失败保存在/runs，不能写成成功。

官方Stonehenge全流程对照已有结果，可复用 ../navigation_longrange_paper_20261013/ ，与这里分表。
官方共同网格导出自由种子不是原生GMMap自由椭球，不能混称。

## 可视化与数据

每张场景图三行：路径、occupied/free椭球、样条或明确标注的折线回退。
2D椭球为协方差投影，不是切片；为可读性最多各600个，原始地图没有删除组件。
逐任务预测、全部参数、失败、计时与中间走廊保存在 source_manifest.json 指向的/runs中。
scene_wise.json包括逐seed/距离分桶；aggregate.json为四个异质开发地图的宏统计、std和场景bootstrap95%CI，不证明泛化。
'''
    for scene in ('office0','room0'):
        f=a.runs_root/scene/'independent_mesh.json';data=json.loads(f.read_text());save(a.out/(scene+'_independent_mesh.json'),data)
        text+='\n'+scene+'：完整Replica网格独立连续净空检查，折线 '+str(sum(r.get('polyline',{}).get('passed',False) for r in data['rows']))+' 条（两臂总计），Bezier '+str(sum(r.get('official_bezier',{}).get('passed',False) for r in data['rows']))+' 条。'
    (a.out/'README.md').write_text(text+'\n')
    images=sorted(a.out.glob('*.png'))
    (a.out/'gallery.html').write_text('<meta charset="utf-8"><title>Native capsule navigation</title><h1>导航修复及完整失败记录</h1><a href="README.md">说明与限制</a>'+''.join('<h2>'+f.stem+'</h2><img style="max-width:100%" src="'+f.name+'">' for f in images))
    print('\n'.join(table))


if __name__=='__main__':main()
