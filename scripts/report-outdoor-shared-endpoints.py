#!/usr/bin/env python3
"""Aggregate every preregistered region/task, without dropping empty strata."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]


def read(p):return json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def mean(values):return float(np.mean(values)) if values else None
def fmt(v):return '—' if v is None else '%.3f'%v


def summarize(rows,builds):
    ok=[r for r in rows if r['success']]
    ready=[r for r in rows if r['status']=='ready']
    times=[r['planning_s'] for r in ready]
    return dict(requested=len(rows),ready=len(ready),successes=len(ok),success_rate=len(ok)/len(rows),
        ready_task_success_rate=len(ok)/len(ready) if ready else None,
        reasons=dict(Counter(r['reason'] for r in rows if not r['success'])),
        mean_success_length_m=mean([r['path_length_m'] for r in ok]),
        query_all_mean_s=mean(times),query_p95_s=float(np.percentile(times,95)) if times else None,
        mean_build_s=mean([b['seconds'] for b in builds]),mean_actual_nodes=mean([b['nodes'] for b in builds]),
        mean_graph_bytes=mean([b['graph_bytes'] for b in builds]),
        minimum_physical_clearance_m=None,dynamics_validated=False)


def report(root,out):
    spec=importlib.util.spec_from_file_location('assets',ROOT/'scripts/navigation-assets.py')
    assets=importlib.util.module_from_spec(spec);spec.loader.exec_module(assets)
    config=read(root/'resolved_config.json');out.mkdir(parents=True,exist_ok=True)
    rows=[];builds=[];regions=[];sources=[];gallery=[]
    for scene in config['scenes']:
        for region in range(len(config['region_arc_length_quantiles'])):
            folder=root/scene/('region-%d'%region)
            packet=read(folder/'complete.json')
            assert packet['config']==config
            expected=len(config['planning_seeds'])*len(config['methods'])*len(config['distance_bins_m'])*config['queries_per_distance_bin_seed']
            assert len(packet['records'])==expected
            reference=None
            for method in config['methods']:
                selected=[r for r in packet['records'] if r['method']==method]
                signature=[(r['seed'],r['query'],r['status'],r['start'],r['goal']) for r in selected]
                if reference is None:reference=signature
                assert signature==reference
                assert all(not r['success'] or r['status']=='ready' for r in selected)
            rows+=packet['records']
            builds += [dict(b,scene=scene,region=region) for b in packet['builds']]
            dest=out/scene/('region-%d'%region);dest.mkdir(parents=True,exist_ok=True)
            for name in ('assets.json','endpoints.json','tasks.json','complete.json','paths.png'):
                shutil.copy2(folder/name,dest/name)
            meta=read(folder/'assets.json');pool=read(folder/'endpoints.json')
            regions.append(dict(scene=scene,region=region,frame_id=meta['frame_id'],accepted=pool['accepted'],
                                proposals=pool['attempted'],pool_generation_s=pool['seconds']))
            sources.append(assets.record(folder/'complete.json'))
            gallery.append('<h2>%s region %d</h2><img src="%s/region-%d/paths.png">'%(scene,region,scene,region))
    scene_rows=[];strata=[];paired=[]
    for scene in config['scenes']:
        for method in config['methods']:
            rr=[r for r in rows if r['scene']==scene and r['method']==method]
            bb=[b for b in builds if b['scene']==scene and b['method']==method]
            seeds=[summarize([r for r in rr if r['seed']==s],[b for b in bb if b['seed']==s]) for s in config['planning_seeds']]
            scene_rows.append(dict(scene=scene,method=method,**summarize(rr,bb),seeds=seeds,
                seed_success_std=float(np.std([s['success_rate'] for s in seeds],ddof=1))))
            for distance_bin in range(len(config['distance_bins_m'])):
                strata.append(dict(scene=scene,method=method,distance_bin=distance_bin,
                    **summarize([r for r in rr if r['distance_bin']==distance_bin],[])))
        base={(r['region'],r['seed'],r['query']):r for r in rows if r['scene']==scene and r['method']=='uniform_prm'}
        for method in config['methods'][1:]:
            other={(r['region'],r['seed'],r['query']):r for r in rows if r['scene']==scene and r['method']==method}
            shared=[k for k in base if base[k]['success'] and other[k]['success']]
            paired.append(dict(scene=scene,method=method,reference='uniform_prm',common_successes=len(shared),
                gained=sum(other[k]['success'] and not base[k]['success'] for k in base),
                lost=sum(base[k]['success'] and not other[k]['success'] for k in base),
                paired_length_delta_m=mean([other[k]['path_length_m']-base[k]['path_length_m'] for k in shared])))
    aggregate=[];rng=np.random.RandomState(20261013)
    for method in config['methods']:
        v=np.array([r['success_rate'] for r in scene_rows if r['method']==method]);boot=v[rng.randint(0,len(v),(10000,len(v)))].mean(1)
        aggregate.append(dict(method=method,scene_macro_mean=float(v.mean()),scene_std=float(v.std(ddof=1)),
            scene_bootstrap_95_ci=np.percentile(boot,[2.5,97.5]).tolist(),scenes=len(v),warning='two development scenes; not a generalization claim'))
    for name,data in [('scene_wise',scene_rows),('distance_strata',strata),('aggregate',aggregate),('paired',paired),('regions',regions),('resolved_config',config)]:save(out/(name+'.json'),data)
    fig,ax=plt.subplots(1,2,figsize=(12,5))
    for j,scene in enumerate(config['scenes']):
        for i,method in enumerate(config['methods']):
            rr=[r for r in strata if r['scene']==scene and r['method']==method]
            ax[j].bar(np.arange(3)+(i-1)*.25,[100*r['success_rate'] for r in rr],.24,label=method)
        ax[j].set_xticks(range(3));ax[j].set_xticklabels(['2–8 m','8–16 m','16–32 m']);ax[j].set_ylim(0,100)
        ax[j].set_title(scene);ax[j].set_ylabel('All requested task success %');ax[j].legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'distance_success.png',dpi=160);plt.close(fig)
    (out/'gallery.html').write_text('<meta charset="utf-8"><style>body{max-width:1200px;margin:auto;font-family:sans-serif}img{width:100%}</style><h1>Shared valid endpoints across preregistered outdoor regions</h1><p>Frozen map, holonomic 3D body; not vehicle navigation. Example paths are first successful tasks, not necessarily matched examples.</p><img src="distance_success.png">'+''.join(gallery))
    text=['# 室外重新选点开发实验','',
          '起点不再限制为相机位置。两条完整地图各取轨迹路程 1/3、2/3 的固定区域；区域不是根据规划成功率选择。',
          '每区域从均匀体积提议中通过共同机器人/障碍/free 检查采样端点，不筛选连通性。',
          '每场景 2 区域 × 3 seeds × 3 距离层 × 10 对端点 = 180 请求/方法。缺少端点的层也保留失败槽位。',
          '地图、机器人、2σ、安全检查均未改变；不是整条序列全局规划，亦不是官方 Splat-Nav/FOCI 结果。','',
          '| 场景 | 方法 | 成功/请求 | 成功路径均长 m | query mean s | query P95 s | 构图 mean s | 实际节点 mean |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in scene_rows:
        text.append('| %s | %s | %d/%d | %s | %s | %s | %s | %s |'%(r['scene'],r['method'],r['successes'],r['requested'],fmt(r['mean_success_length_m']),fmt(r['query_all_mean_s']),fmt(r['query_p95_s']),fmt(r['mean_build_s']),fmt(r['mean_actual_nodes'])))
    text+=['','路径长度按各自成功任务统计，不能直接据此判短；严格配对差见 paired.json。',
           '图查询不含动力学优化；构图单列。不同采样策略可能未填满 500 节点，所以还不是单因素 free 优势证明。',
           '自由空间只相对于冻结 GMM，尚无室外独立物理碰撞验证。局部窗口外不允许绕行；相同限制施加给所有方法。',
           '旧原点任务 0/36 没有覆盖或删除，新旧任务分母/区域均不同，不能写成同任务算法提升。','',
           '论文对照依据：[Splat-Nav 官方脚本](https://github.com/chengine/splatnav/blob/main/run_splatplan.py) 使用 100 个圆周起点和对跖目标并加入高度起伏。',
           '这里只借鉴独立定义离线任务的实验方式，没有照搬尺度/机器人，不宣称论文原协议复现。','',
           '## 复现','',
           '```bash','for scene in kitti360-0000 semantickitti-0008; do',
           '  PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= python scripts/run-outdoor-shared-endpoints.py --scene "$scene"',
           'done','PYTHONPATH=src python scripts/report-outdoor-shared-endpoints.py','```','',
           '原始完整图结构及数组：'+str(root)+'；所有任务/路径、场景与距离层结果和失败原因随本报告保存。']
    (out/'README.md').write_text('\n'.join(text)+'\n')
    validation=[]
    for name,source in [('pytest','/runs/outdoor-shared-endpoints-tests.log'),('ctest','/runs/outdoor-shared-endpoints-ctest.log')]:
        log=Path(source)
        if not log.exists():raise FileNotFoundError('validation log required: '+source)
        if name=='pytest' and 'passed' not in log.read_text():raise ValueError('pytest incomplete')
        if name=='ctest' and '100% tests passed' not in log.read_text():raise ValueError('ctest incomplete')
        shutil.copy2(log,out/(name+'.log'));validation.append(assets.record(log))
    with (out/'README.md').open('a') as f:
        f.write('\n## 解释与边界\n\n更换端点后两个场景都出现大量可行路径，说明不能以原相机端点的零成功概括整幅地图。\n'
                '但当前自由图并未胜过均匀 PRM。两者共同成功任务中，Dual 的 KITTI 路径均短约 0.273 m，'
                'SemanticKITTI 均长约 0.955 m，不能只报各自成功集合的均长来声称路径更短。\n'
                '下一步应检查自由中心/按体积选节点的空间覆盖偏差和单椭球收缩导致的连通性损失，'
                '而非继续选择有利起点。该解释是基于当前实现的待检验机制，不是已经完成的因果消融。\n\n'
                '验证日志：pytest.log、ctest.log。未运行 GPU 或下载新数据。\n')
    save(out/'manifest.json',dict(schema='outdoor_shared_endpoint_report_v1',sources=sources,
        code=[assets.record(ROOT/p) for p in ['scripts/run-outdoor-shared-endpoints.py','scripts/report-outdoor-shared-endpoints.py','src/gmmapro/navigation/task_sampling.py','configs/navigation/outdoor_shared_endpoints_v1.json']],
        parent_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        device='CPU',official_planner_reproduction=False,raw_root=str(root),validation=validation,
        reference_upstream=dict(repository='https://github.com/chengine/splatnav',
            commit=subprocess.check_output(['git','-C','/data/external/navigation_references/splatnav','rev-parse','HEAD'],text=True).strip(),
            inspected_file='run_splatplan.py',whole_planner_executed=False),
        failure_notes=['Initial test command named nonexistent test_navigation_certificates.py; corrected to existing test_navigation*.py before execution.']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/outdoor-shared-endpoints-20261013'))
    p.add_argument('--out',type=Path,default=ROOT/'reports/latest/outdoor_shared_endpoints_20261013')
    a=p.parse_args();report(a.root,a.out)
