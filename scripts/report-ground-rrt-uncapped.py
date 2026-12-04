#!/usr/bin/env python3
"""Validated no-deadline RRT metrics, reusing all frozen Splat predictions."""
import argparse
import csv
import json
import platform
import sys
import importlib.metadata
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Circle
from matplotlib.backends.backend_pdf import PdfPages
from gmmapro.navigation.ompl_common import save, sha

REPO=Path(__file__).resolve().parents[1]
METHODS=['splat_ground','splat_ground_free','splat_ground_free_corridor','ground_rrt_uncapped']
LABELS=['Official Splat + ground','Splat + full free','Splat + free corridors','RRT-Connect (native contact)']
read=lambda p:json.loads(Path(p).read_text())


def average(x):
    x=[v for v in x if v is not None]
    return float(np.mean(x)) if x else None


def interval(x):
    x=np.array([v for v in x if v is not None],float)
    if not len(x):return dict(n=0,mean=None,std=None,ci95=None)
    rng=np.random.default_rng(0)
    samples=x[rng.integers(len(x),size=(10000,len(x)))].mean(1)
    return dict(n=len(x),mean=float(x.mean()),std=float(x.std(ddof=1)) if len(x)>1 else 0.,
                ci95=np.percentile(samples,[2.5,97.5]).tolist())


def stats(rows):
    good=[r for r in rows if r['success']]
    times=[r['query_s'] for r in rows]
    return dict(requests=len(rows),successes=len(good),success_rate=len(good)/len(rows),
        solver_successes=sum(r['solver_success'] for r in rows),model_successes=sum(r['model_success'] for r in rows),
        model_valid_routes=sum(bool(r.get('model_valid',r.get('model_validation',{}).get('valid',False))) for r in rows),
        query_mean_s=average(times),query_p50_s=float(np.percentile(times,50)),query_p95_s=float(np.percentile(times,95)),query_max_s=max(times),
        length_success_mean_m=average([r['path_length_m'] for r in good]),
        detour_success_mean=average([r['path_length_m']/r['straight_distance_m'] for r in good]),
        first_solution_mean_s=average([r.get('details',{}).get('first_solution_s') for r in rows]),
        first_solution_p95_s=float(np.percentile([r['details']['first_solution_s'] for r in rows if 'first_solution_s' in r.get('details',{})],95)) if any('first_solution_s' in r.get('details',{}) for r in rows) else None,
        shortcut_mean_s=average([r.get('details',{}).get('shortcut_s') for r in rows]),
        raw_length_mean_m=average([r.get('raw_path_length_m') for r in good]),
        iterations_mean=average([r.get('details',{}).get('iterations') for r in rows]),
        edge_checks_mean=average([r.get('details',{}).get('edge_checks') for r in rows]),
        nodes_mean=average([r.get('details',{}).get('nodes') for r in rows]),
        validation_mean_s=average([r.get('validation_s') for r in rows]),
        collision_calls_mean=average([r.get('collision_calls') for r in rows]),
        peak_rss_bytes=max(r.get('peak_rss_bytes',0) for r in rows),
        peak_vram_bytes=max(r.get('peak_vram_bytes',0) for r in rows),
        max_flat_height_error_m=max((r.get('max_height_error_m') or 0 for r in good),default=0.),
        failures=dict(Counter(r.get('failure') or 'unknown' for r in rows if not r['success'])))


def table(rows):
    text=['|场景/分组|方法|成功/请求|成功率|成功路径均长 m|绕行比|查询 mean/P50/P95 s|首次解 mean s|简化 mean s|',
          '|---|---|---:|---:|---:|---:|---|---:|---:|']
    fmt=lambda x:'—' if x is None else f'{x:.3f}'
    for r in rows:
        text.append(f"|{r.get('scene',r.get('group'))}|{r['method']}|{r['successes']}/{r['requests']}|{r['success_rate']:.2%}|{fmt(r['length_success_mean_m'])}|{fmt(r['detour_success_mean'])}|{fmt(r['query_mean_s'])}/{fmt(r['query_p50_s'])}/{fmt(r['query_p95_s'])}|{fmt(r['first_solution_mean_s'])}|{fmt(r['shortcut_mean_s'])}|")
    return '\n'.join(text)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/navigation-ground-rrt-uncapped-v1'))
    p.add_argument('--baseline-root',type=Path,default=Path('/runs/navigation-ground-full-v1'))
    p.add_argument('--inputs',type=Path,default=Path('/runs/navigation-ground-field-v1/inputs'))
    p.add_argument('--out',type=Path,default=REPO/'reports/latest/navigation_rrt_uncapped_20261029');a=p.parse_args()
    manifest=read(a.root/'manifest.json');cfg=manifest['contract'];complete=read(a.root/'complete.json')
    kernel=read(a.root/'native_kernel.json') if (a.root/'native_kernel.json').exists() else None
    audit=read('/runs/navigation-rrt-native-equivalence-v1/audit.json') if kernel is not None else None
    if kernel is not None:
        assert kernel['cpp_sha256']==audit['cpp_sha256'] and kernel['library_sha256']==audit['library_sha256']
        assert audit['contact_decision_mismatches']==0 and all(r['first_path_bitwise_equal'] and not r['swept_decision_mismatches'] for r in audit['scenes'])
    assert complete['completed']==complete['expected'] and not complete['worker_errors'],complete
    assert cfg['timeout_s'] is None and cfg['max_iterations'] is None
    assert cfg['seeds']==[0,1,2] and cfg['tasks']==10 and len(cfg['scenes'])==30
    for name,h in cfg['sources'].items():assert sha(REPO/name)==h,name
    oldcfg=read(a.baseline_root/'manifest.json');rows=[];sources=[];first_sources=[]
    for s in cfg['scenes']:
        for name,h in cfg['inputs'][s].items():assert sha(a.inputs/s/name)==h,(s,name)
        for name in ['tasks.json','occupied_geometry.npz','free_geometry.npz','mesh.npz','manifest.json']:
            assert oldcfg['inputs'][s][name]==cfg['inputs'][s][name],(s,name)
        packet=read(a.inputs/s/'tasks.json')
        for m in METHODS:
            root=a.root if m=='ground_rrt_uncapped' else a.baseline_root
            for seed in cfg['seeds']:
                for t in packet['tasks'][:cfg['tasks']]:
                    path=root/'workers'/s/m/f"query-{seed}-{t['task']:02d}.json"
                    r=read(path);assert (r['scene'],r['method'],r['seed'],r['task'])==(s,m,seed,t['task'])
                    sources.append(dict(path=str(path),sha256=sha(path)))
                    r['straight_distance_m']=float(np.linalg.norm(np.array(t['goal'])[:3]-np.array(t['start'])[:3]))
                    if m=='ground_rrt_uncapped' and r['solver_success']:
                        first=path.with_name(f"first-{seed}-{t['task']:02d}.json");raw=read(first);xyz=np.array(raw['path'])[:,:3]
                        r['raw_path_length_m']=float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum())
                        r['raw_vertices']=len(xyz);first_sources.append(dict(path=str(first),sha256=sha(first)))
                        assert raw['map_sha256']==cfg['inputs'][s]['occupied_geometry.npz']
                        assert not r['details']['shortcut_timed_out']
                    if r['success']:
                        assert r['solver_success'] and r['physical_validation']['valid']
                        assert max(r['physical_validation']['endpoint_errors'])<2e-5 if m=='ground_rrt_uncapped' else max(r['endpoint_errors_m'])<2e-5
                    # Raw predictions remain untouched and hash-addressed. Do
                    # not retain huge official debug matrices in the renderer.
                    r.pop('spans',None)
                    if seed!=0:r.pop('path',None)
                    r['details']={k:v for k,v in r.get('details',{}).items() if k in
                        ['iterations','edge_checks','search_edge_checks','nodes','first_solution_s','shortcut_s','shortcut_timed_out','attempts']}
                    for key in ['physical_validation','model_validation']:
                        if key in r:r[key]={k:v for k,v in r[key].items() if k in ['valid','reason','endpoint_errors','path_length','rotation_length_rad']}
                    rows.append(r)
    assert len(rows)==3600
    scene=[dict(scene=s,method=m,**stats([r for r in rows if r['scene']==s and r['method']==m])) for s in cfg['scenes'] for m in METHODS]
    aggregate=[]
    for group in ['all','easy','medium','hard','flat','stairs']:
        selected=[s for s in cfg['scenes'] if group=='all' or s.startswith(group+'_') or
                  (group=='flat' and 'two_storey' not in s) or (group=='stairs' and 'two_storey' in s)]
        for m in METHODS:
            ss=[r for r in scene if r['scene'] in selected and r['method']==m]
            aggregate.append(dict(group=group,method=m,**stats([r for r in rows if r['scene'] in selected and r['method']==m]),
                scene_statistics={k:interval([r[k] for r in ss]) for k in ['success_rate','length_success_mean_m','query_mean_s','first_solution_mean_s']}))
    seeds=[dict(seed=seed,method=m,**stats([r for r in rows if r['seed']==seed and r['method']==m])) for seed in cfg['seeds'] for m in METHODS]
    paired=[];base={(r['scene'],r['seed'],r['task']):r for r in rows if r['method']=='splat_ground'}
    for m in METHODS[1:]:
        cand={(r['scene'],r['seed'],r['task']):r for r in rows if r['method']==m};joint=[k for k in base if base[k]['success'] and cand[k]['success']]
        paired.append(dict(base='splat_ground',candidate=m,joint_successes=len(joint),
            gains=sum(cand[k]['success'] and not base[k]['success'] for k in base),losses=sum(base[k]['success'] and not cand[k]['success'] for k in base),
            joint_path_delta_m=average([cand[k]['path_length_m']-base[k]['path_length_m'] for k in joint]),
            joint_query_delta_s=average([cand[k]['query_s']-base[k]['query_s'] for k in joint]),
            scene_success_delta=interval([average([int(cand[k]['success'])-int(base[k]['success']) for k in base if k[0]==s]) for s in cfg['scenes']])))
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    save(out/'environment.json',dict(python=sys.version,platform=platform.platform(),
        packages=sorted((d.metadata.get('Name','unknown'),d.version) for d in importlib.metadata.distributions()),
        note='Same-environment release inventory; frozen run configuration, thread environment, compiler and kernel hashes in resolved/native_kernel. CPU shared-server timing, not exclusive hardware.'))
    if kernel is not None:
        save(out/'native_kernel.json',kernel);save(out/'kernel_equivalence.json',audit)
    for name,value in [('scene_wise',scene),('aggregate',aggregate),('seed_wise',seeds),('paired',paired),('resolved',manifest),('sources',sources),('first_sources',first_sources),
        ('failures',[{k:v for k,v in r.items() if k not in ['path','spans','details']} for r in rows if not r['success']])]:save(out/(name+'.json'),value)
    with (out/'scene_wise.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(scene[0]));w.writeheader();w.writerows(scene)
    (out/'SCENE_METRICS.md').write_text('# 30场景完整指标\n\n'+table(scene)+'\n')
    text='# RRT无时间/总迭代上限复核\n\n900/900个RRT请求结束；复用2700条冻结Splat预测，全部输入哈希一致。\n\n'
    text+='本体r=.23m球体；30完整场景、300不同端点对、seeds0/1/2。所有主成功均经过原实体连续碰撞、地面/楼梯域、精确端点验收。\n\n'
    text+='**不限时不等于同预算比较**：RRT无截止时间，原Splat为60s上限。分别列首次解与完整简化时间；不能再用旧4.78%代表RRT。该实现不是OMPL。\n\n'
    if kernel is not None:
        text+='为避免原Python标量接触器拖慢长边简化，本表RRT显式使用Eigen编译接触核；搜索、递归连续碰撞公式、特征值优化区间、1e-8接受margin、步长和随机序列保持原设置。2000组接触、400条真实地图边判定一致，4个预指定开发任务首次路径逐位一致；这是样本验证，不是所有浮点输入等价证明。不能把编译核计时说成旧Python实现原样速度。[核验证](kernel_equivalence.json)。\n\n'
    text+=table([r for r in aggregate if r['group'] in ['all','easy','medium','hard','stairs']])+'\n\n'
    text+='各自成功集合不同，路径长度优劣应看paired.json共同成功配对。楼梯任务两层XY接近，绕行比可能较高，不自动意味着错误绕路。\n\n'
    text+='[逐场景完整表](SCENE_METRICS.md) · [CSV](scene_wise.csv) · [场景mean/std及95%CI](aggregate.json) · [逐seed](seed_wise.json) · [共同成功配对](paired.json) · [图表PDF](rrt_uncapped.pdf)\n\n'
    text+='[新增30场景全方法轨迹图集](visual_gallery/index.html) · [原场景、完整表征与原Splat图集](../navigation_ground_complex_20261028/visual_gallery/index.html)。本目录图表不替代原始资产可视化。\n\n'
    text+=f'首次路径及最终路径均在{a.root}/workers保存；sources/first_sources提供所有哈希；失败全部保留。query不含地图加载/独立验收；worker RSS为进程累计峰值，CPU RRT VRAM为0，不与GPU显存直接相减。\n\n'
    text+='自由椭球进入优化公式的方案见[数学推导](../../../docs/100_RRT无限时复核与自由椭球二次规划.md)：保留occupied硬约束，精确积分各向异性free二次代价；该提案尚未混入本表。\n'
    (out/'README.md').write_text(text)
    gallery=out/'visual_gallery';gallery.mkdir(exist_ok=True)
    gallery_html=['<!doctype html><meta charset="utf-8"><title>Uncapped RRT comparison</title><h1>30 scenes: actual obstacle footprints + all seed0 paths</h1><p>Metric synthetic scenes, not camera RGB. Original asset/native occupied-free images are in the linked prior report. Red dashed = physically rejected. Raw first RRT task0 is grey.</p>']
    with PdfPages(out/'rrt_uncapped.pdf') as pdf:
        fig,axes=plt.subplots(2,2,figsize=(15,10));tot=[next(r for r in aggregate if r['group']=='all' and r['method']==m) for m in METHODS];x=np.arange(4)
        for ax,key,title in [(axes[0,0],'success_rate','Physical success rate'),(axes[0,1],'length_success_mean_m','Path length on each successful subset (m)'),(axes[1,0],'query_mean_s','Full query including simplification (s)')]:
            ax.bar(x,[r[key] or 0 for r in tot]);ax.set_xticks(x);ax.set_xticklabels(LABELS,rotation=15,ha='right',fontsize=8);ax.set_title(title);ax.grid(axis='y',alpha=.2)
        ax=axes[1,1];rrt=[r for r in rows if r['method']=='ground_rrt_uncapped'];a1=np.sort([r['details']['first_solution_s'] for r in rrt if r['solver_success']]);a2=np.sort([r['query_s'] for r in rrt]);ax.plot(a1,np.arange(1,len(a1)+1)/900,label='First feasible');ax.plot(a2,np.arange(1,len(a2)+1)/900,label='After full shortcut');ax.set_xscale('log');ax.set_title('RRT time-to-solution CDF');ax.set_xlabel('Seconds (log)');ax.legend();ax.grid(alpha=.2)
        fig.suptitle('Same native GMMap / ground tasks / sphere r=.23m | RRT uncapped, NOT equal budgets');fig.tight_layout();fig.savefig(out/'overview.png',dpi=150);pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(3,1,figsize=(18,14));names=cfg['scenes'];x=np.arange(30)
        for i,m in enumerate(METHODS):
            ss=[next(r for r in scene if r['scene']==s and r['method']==m) for s in names]
            axes[0].bar(x+(i-1.5)*.2,[r['success_rate'] for r in ss],width=.2,label=LABELS[i]);axes[1].plot(x,[r['query_mean_s'] for r in ss],'.-',label=LABELS[i]);axes[2].plot(x,[r['length_success_mean_m'] if r['length_success_mean_m'] is not None else np.nan for r in ss],'.-',label=LABELS[i])
        for ax,title in zip(axes,['Physical success','Full query mean (s, log)','Successful-path mean length (m)']):ax.set_title(title);ax.set_xticks(x);ax.set_xticklabels(names,rotation=75,ha='right',fontsize=7);ax.legend(fontsize=8);ax.grid(alpha=.2)
        axes[1].set_yscale('log');fig.tight_layout();fig.savefig(out/'scene_metrics.png',dpi=150);pdf.savefig(fig);plt.close(fig)
        for s in cfg['scenes']:
            packet=read(a.inputs/s/'tasks.json');geometry=read(a.inputs/s/'geometry.json');fig,axes=plt.subplots(2,2,figsize=(16,11))
            for j,(m,ax) in enumerate(zip(METHODS,axes.ravel())):
                for part in geometry['parts']:
                    x,y=part['center'][:2];sx,sy=part['size'][:2]
                    alpha=.18 if part['role'] in ['upper_floor','landing','stair_tread'] else .65
                    shape=Circle((x,y),part['radius'],facecolor='#89979f',alpha=alpha) if part.get('shape')=='cylinder' else Rectangle((x-sx/2,y-sy/2),sx,sy,facecolor='#b4bbc0',edgecolor='grey',linewidth=.4,alpha=alpha)
                    ax.add_patch(shape)
                rr=[r for r in rows if r['scene']==s and r['method']==m and r['seed']==0]
                if m=='ground_rrt_uncapped':
                    first=a.root/'workers'/s/m/'first-0-00.json'
                    if first.exists():p0=np.array(read(first)['path']);ax.plot(*p0[:,:2].T,c='grey',lw=.6,alpha=.7)
                for r in rr:
                    task=next(t for t in packet['tasks'] if t['task']==r['task']);ax.scatter(*task['start'][:2],c='green',s=12);ax.scatter(*task['goal'][:2],c='purple',marker='*',s=20)
                    if r.get('path'):
                        path=np.array(r['path']);ax.plot(*path[:,:2].T,c=['#7851a9','#138a5b','#db8a18','#277ab0'][j] if r['success'] else 'red',ls='-' if r['success'] else '--',lw=1.1,alpha=.8)
                lo,hi=packet['bounds']['lo'],packet['bounds']['hi'];ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_aspect('equal');ax.grid(alpha=.15);ax.set_xlabel('x / m');ax.set_ylabel('y / m')
                ax.set_title(LABELS[j]+f" | seed0 physical success {sum(r['success'] for r in rr)}/10",fontsize=10)
            fig.suptitle(s+' | complete original obstacle footprints / sphere r=.23m\nGround constrained; stairs are an XY projection (different floor heights may overlap)',fontsize=13)
            fig.tight_layout(rect=[0,0,1,.94],h_pad=3.,w_pad=2.);fig.savefig(gallery/(s+'.jpg'),dpi=130);pdf.savefig(fig,dpi=100);plt.close(fig)
            gallery_html.append(f'<h2>{s}</h2><a href="../../navigation_ground_complex_20261028/visual_gallery/{s}/assets_and_native_map.jpg">Original asset + native occupied/free</a><br><img loading="lazy" width="1200" src="{s}.jpg">')
    (gallery/'index.html').write_text('\n'.join(gallery_html))
    save(out/'validation.json',dict(expected_rrt=900,rrt_rows=sum(r['method']=='ground_rrt_uncapped' for r in rows),comparison_rows=len(rows),missing=0,
        worker_errors=complete['worker_errors'],manifest_sha256=sha(a.root/'manifest.json'),report_source_sha256=sha(__file__)))
    print(table([r for r in aggregate if r['group']=='all']))


if __name__=='__main__':main()
