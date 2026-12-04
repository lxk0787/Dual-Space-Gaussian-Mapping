#!/usr/bin/env python3
"""Validate and publish complete navigation development evidence, including failures."""
import argparse
from collections import Counter
import csv
import hashlib
import html
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT=Path(__file__).resolve().parents[1]
METHODS=['uniform_prm','free_center_prm','certified_free_graph','dual_certificate_graph']
SHORT=['Uniform PRM','Free-center PRM','Cell graph','Dual certificate']
COLORS=['#277da8','#f8961e','#8d5cb0','#d62828']


def load(p):return json.loads(Path(p).read_text())
def save(p,value):Path(p).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return dict(path=str(p),sha256=h.hexdigest(),bytes=Path(p).stat().st_size)
def avg(values):return float(np.mean(values)) if len(values) else None
def percentile(values,q):return float(np.percentile(values,q)) if len(values) else None
def fmt(v,d=3):return '—' if v is None else ('{:.'+str(d)+'f}').format(v)


def summarize(records,builds):
    successes=[r for r in records if r['success']];lat=[r['planning_s']*1000 for r in records]
    passed=[r['planning_s']*1000 for r in successes];gt=[r['gt_vertex_audit_success'] for r in successes if r['gt_vertex_audit_success'] is not None]
    return dict(requests=len(records),successes=len(successes),success_rate=len(successes)/len(records),
        failure_reasons=dict(Counter(r['failure_reason'] for r in records if not r['success'])),
        mean_path_length_m=avg([r['path_length_m'] for r in successes]),mean_path_stretch=avg([r['path_stretch'] for r in successes]),
        mean_terminal_distance_all_requests_m=avg([r['distance_to_goal_m'] for r in records]),
        mean_terminal_distance_success_m=avg([r['distance_to_goal_m'] for r in successes]),
        query_all_mean_ms=avg(lat),query_all_p50_ms=percentile(lat,50),query_all_p95_ms=percentile(lat,95),
        query_success_mean_ms=avg(passed),query_success_p95_ms=percentile(passed,95),
        preprocessing_mean_s=avg([b['build_s'] for b in builds]),
        graph_bytes_mean=avg([b['graph_serialized_bytes'] for b in builds]),
        nodes_mean=avg([b['nodes'] for b in builds]),edges_mean=avg([b['edges'] for b in builds]),
        gt_vertex_audit_passed=int(sum(gt)),gt_vertex_audit_evaluated=len(gt))


def generate(root,out):
    out.mkdir(parents=True,exist_ok=True);config=load(ROOT/'configs/navigation/free_space_v1.json');scenes=config['scenes']
    rows=[];raw=[];retrieval=[];packets={};diagnostics=[]
    for scene in scenes:
        packet=load(root/scene/'navigation.json');packets[scene]=packet
        assert packet['config']==config,scene+' configuration mismatch'
        assert len(packet['records'])==len(METHODS)*len(config['planning_seeds'])*config['queries_per_scene_seed']*len(config['query_families'])
        for family in config['query_families']:
            reference=None
            for method in METHODS:
                rr=[r for r in packet['records'] if r['method']==method and r['query_family']==family]
                signature=[(r['seed'],r['query'],r['start'],r['goal']) for r in rr]
                if reference is None:reference=signature
                assert signature==reference,'unmatched tasks'
                b=[b for b in packet['preprocessing'] if b['method']==method]
                row=dict(scene=scene,method=method,query_family=family,**summarize(rr,b))
                seeds=[summarize([r for r in rr if r['seed']==s],[x for x in b if x['seed']==s]) for s in config['planning_seeds']]
                row['seed_success_rate_std']=float(np.std([x['success_rate'] for x in seeds],ddof=1));row['seeds']=dict(zip(map(str,config['planning_seeds']),seeds));rows.append(row)
        raw.extend(packet['records']);retrieval.append(load(root/scene/'retrieval.json'))
        from gmmapro.navigation.ellipsoid_planner import DualSpace
        g=np.load(root/scene/'geometry.npz')
        space=DualSpace(g['occupied_means'],g['occupied_covariances']*config['occupied_sigma']**2,
            g['free_means'],g['free_covariances']*config['free_sigma']**2,np.diag(np.array(config['robot_semiaxes_m'])**2))
        reasons=Counter()
        for p in g['trajectory'][:,:3,3]:
            ids=space.candidates(p,p)
            if len(ids) and np.any(space.occupied_certificate(p,p,ids)<=1+1e-9):reasons['occupied_conflict']+=1
            elif space.edge_valid(p,p):reasons['supported']+=1
            else:reasons['unknown_or_eroded_free_gap']+=1
        asset=load(root/scene/'assets.json')
        diagnostics.append(dict(scene=scene,occupied_components=len(space.oc),free_components_raw=len(g['free_means']),
            free_components_after_robot_erosion=len(space.fc),camera_pose_classification=dict(reasons),
            native_map_bytes=asset['sources'][0]['bytes'],geometry_packet_bytes=(root/scene/'geometry.npz').stat().st_size,
            original_geometry_sha256=asset['geometry']['sha256']))
        target=out/scene;target.mkdir(exist_ok=True)
        for pattern in ('*.png','assets.json','retrieval.json','navigation.json','tasks_seed*.json'):
            for p in (root/scene).glob(pattern):shutil.copy2(p,target/p.name)
    aggregate={};rng=np.random.RandomState(20261010)
    for family in config['query_families']:
        aggregate[family]={}
        for method in METHODS:
            rr=[r for r in rows if r['query_family']==family and r['method']==method]
            v=np.array([r['success_rate'] for r in rr]);boot=v[rng.randint(0,len(v),(10000,len(v)))].mean(1)
            aggregate[family][method]=dict(scene_macro_success_mean=float(v.mean()),scene_success_std=float(v.std(ddof=1)),
                scene_bootstrap_95_ci=np.percentile(boot,[2.5,97.5]).tolist(),scenes=len(v),
                total_successes=sum(r['successes'] for r in rr),total_requests=sum(r['requests'] for r in rr))
    paired=[]
    for scene in scenes:
        for family in config['query_families']:
            aa={(r['seed'],r['query']):r for r in raw if r['scene']==scene and r['query_family']==family and r['method']=='uniform_prm'}
            for method in METHODS[1:]:
                bb={(r['seed'],r['query']):r for r in raw if r['scene']==scene and r['query_family']==family and r['method']==method}
                shared=[k for k in aa if aa[k]['success'] and bb[k]['success']]
                paired.append(dict(scene=scene,query_family=family,method=method,reference='uniform_prm',common_successes=len(shared),
                    gained=sum(bb[k]['success'] and not aa[k]['success'] for k in aa),lost=sum(aa[k]['success'] and not bb[k]['success'] for k in aa),
                    mean_paired_length_delta_m=avg([bb[k]['path_length_m']-aa[k]['path_length_m'] for k in shared])))
    save(out/'scene_wise.json',rows);save(out/'aggregate.json',aggregate);save(out/'paired_comparisons.json',paired)
    save(out/'endpoint_diagnostics.json',diagnostics)
    with (out/'metrics.csv').open('w') as f:
        flat=[{k:v for k,v in row.items() if k not in ('seeds','failure_reasons')} for row in rows]
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    save(out/'resolved_config.json',config)
    for name in ('official_kernel_audit.json','retrieval_navigation_demo.json','pytest.log','ctest.log'):
        p=root/name
        if not p.exists():raise FileNotFoundError('required validation artifact '+str(p))
        shutil.copy2(p,out/name)
    kernel=load(out/'official_kernel_audit.json');assert kernel['passed']
    assert 'passed' in (out/'pytest.log').read_text() and '100% tests passed' in (out/'ctest.log').read_text()
    refs=Path('/data/external/navigation_references');upstreams={}
    for name in ('splatnav','safer-splat','foci','hrm','ca_motion_planning_optimal_control'):
        repo=refs/name
        upstreams[name]=dict(commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),
            local_path=str(repo),licenses=[sha(p) for p in repo.glob('LICENSE*')],
            whole_official_planner_reproduced=False)
    code=list((ROOT/'src/gmmapro/navigation').glob('*.py'))+list((ROOT/'scripts').glob('*navigation*.py'))+[ROOT/'scripts/run-ellipsoid-retrieval.py',ROOT/'scripts/run-navigation-development.sh']+list((ROOT/'tests').glob('test_navigation*.py'))
    import scipy,torch
    manifest=dict(schema='navigation_retrieval_development_report_v1',raw_root=str(root),integration_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        algorithm_sources=[sha(p) for p in code],upstreams=upstreams,papers=[sha(p) for p in sorted((refs/'papers').glob('*.pdf'))],
        software=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__,platform=platform.platform()),
        device='CPU; CUDA_VISIBLE_DEVICES empty',mapping_modified=False,config=sha(ROOT/'configs/navigation/free_space_v1.json'),
        inputs=[sha(root/s/'geometry.npz') for s in scenes],retrieval_encoder_provenance=[r['provenance'] for r in retrieval],
        outcome='completed offline development experiment; no claim of real-time end-to-end navigation or superiority over official SOTA',
        failures_preserved=['v1 outdoor adapter argument error fixed; original logs /runs/navigation-retrieval-kitti.log and navigation-retrieval-sk.log',
            'SemanticKITTI RGB path API mismatch fixed; original per-scene retrieval.log retained, successful retry retrieval-attempt2.log',
            'object-goal demo initially started before all retrievals succeeded; object_goal.log retained and rerun after dependencies complete',
            'initial trace-only prototype results /runs/navigation-v1-20261010 and /runs/navigation-v2-20261010',
            'all planner task failures remain in per-scene navigation.json'])
    save(out/'manifest.json',manifest)
    fig,ax=plt.subplots(2,2,figsize=(15,10))
    for row_index,family in enumerate(config['query_families']):
        for i,method in enumerate(METHODS):
            rr=[next(r for r in rows if r['scene']==s and r['query_family']==family and r['method']==method) for s in scenes]
            x=np.arange(len(scenes))+(i-1.5)*.19
            ax[row_index,0].bar(x,[r['success_rate']*100 for r in rr],width=.18,color=COLORS[i],label=SHORT[i])
            ax[row_index,1].bar(x,[r['query_all_mean_ms'] for r in rr],width=.18,color=COLORS[i],label=SHORT[i])
        for a in ax[row_index]:a.set_xticks(range(len(scenes)));a.set_xticklabels(scenes,rotation=10);a.legend(fontsize=7)
        ax[row_index,0].set_title(family+' | all requested tasks, success %');ax[row_index,0].set_ylim(0,105)
        ax[row_index,1].set_title(family+' | query mean ms (failures included)')
    fig.suptitle('Matched frozen-map development; failed endpoints are not dropped');fig.tight_layout();fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(14,5))
    for i,method in enumerate(METHODS):
        rr=[next(r for r in rows if r['scene']==s and r['query_family']=='trajectory' and r['method']==method) for s in scenes];x=np.arange(len(scenes))+(i-1.5)*.19
        ax[0].bar(x,[r['preprocessing_mean_s'] for r in rr],.18,color=COLORS[i],label=SHORT[i]);ax[1].bar(x,[r['graph_bytes_mean']/1024 for r in rr],.18,color=COLORS[i],label=SHORT[i])
    for a in ax:a.set_xticks(range(len(scenes)));a.set_xticklabels(scenes,rotation=10);a.legend(fontsize=7)
    ax[0].set_title('Graph preprocessing seconds (not hidden in query FPS)');ax[1].set_title('Serialized graph KiB (excludes source map)')
    fig.tight_layout();fig.savefig(out/'build_storage.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(14,5));ax.set_xlim(0,14);ax.set_ylim(0,5);ax.axis('off')
    boxes=[(.1,1.9,2.1,1.,'Frozen Gaussian map\noccupied + free','#dceefa'),
      (2.8,3.25,2.6,1.,'Object-level features\ntext cosine retrieval','#f9e6c4'),
      (6.,3.25,2.8,1.,'Predicted object support\nstandoff goal candidates','#f9e6c4'),
      (2.8,.6,2.6,1.,'Robot erosion\nknown-free cells','#dcefe6'),
      (6.,.6,2.8,1.,'Occupied exclusion\ncontinuous bridge checks','#dcefe6'),
      (9.4,1.9,2.,1.,'Dual certificate graph\nshortest path','#ecdff6'),
      (11.85,1.9,2.,1.,'Verified geometric path\nNOT a control command','#f9dddd')]
    for x,y,w,h,label,color in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.08',facecolor=color,edgecolor='#666'))
        ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=10)
    for a,b in [((2.2,2.6),(2.8,3.75)),((2.2,2.2),(2.8,1.1)),((5.4,3.75),(6.,3.75)),((5.4,1.1),(6.,1.1)),((8.8,3.75),(9.4,2.7)),((8.8,1.1),(9.4,2.1)),((11.4,2.4),(11.85,2.4))]:
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',lw=1.7,color='#555'))
    ax.text(7,.12,'No language embeddings on free Gaussians | map revision invalidates graph | no GT in retrieval/planning',ha='center',fontsize=10)
    fig.tight_layout();fig.savefig(out/'architecture.png',dpi=170);fig.savefig(out/'architecture.svg');plt.close(fig)
    svg=out/'architecture.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    lines=['# 开放词汇检索与自由椭球规划开发结果','',
      '冻结地图的检索、接近目标点选择与几何路径规划已实现并完成开发评测。浏览 [可视化总览](gallery.html) 查看全部检索和路径图；数学与源码分析见 [技术文档](../../../docs/76_开放词汇检索与自由椭球双证书规划.md)。','',
      '**这是开发实验，不是实机导航或论文官方规划器的完整复现。** 四张地图、规划 seeds 0/1/2；室外是起始区域局部窗口。全部任务和失败保留，未改变地图或语义。','',
      '## 规划定量结果','',
      '轨迹任务保留未知/碰撞端点；supported 任务从同一检查器允许的自由中心采样，二者不能混成一个 headline。每格 36 次任务。延迟含失败快速返回；成功任务延迟另见 JSON。','']
    for family in config['query_families']:
        lines+=['### '+family,'','| 场景 | 方法 | 成功 | 长度 m | 查询均值 ms | P95 ms | 建图 s | 图 KiB |','|---|---|---:|---:|---:|---:|---:|---:|']
        for r in rows:
            if r['query_family']!=family:continue
            lines.append('| {} | {} | {}/{} | {} | {} | {} | {} | {} |'.format(r['scene'],SHORT[METHODS.index(r['method'])],r['successes'],r['requests'],fmt(r['mean_path_length_m']),fmt(r['query_all_mean_ms']),fmt(r['query_all_p95_ms']),fmt(r['preprocessing_mean_s']),fmt(r['graph_bytes_mean']/1024)))
        lines+=['','路径长度仅对成功任务平均，不可单独据此排名；共同成功任务的长度差见 `paired_comparisons.json`。失败时到目标距离按未运动处理。','']
    lines+=['## 结果边界','',
      '- 室外原始轨迹受占据外包和自由空间覆盖约束，出现大量失败；这些结果不能写成已完成室外导航。特别是 KITTI 起始区域存在大 occupied 高斯覆盖相机位置，不能仅靠换搜索器解决。',
      '- 自由椭球图可能优于均匀采样，也可能因自由空间断开、节点预算或保守内缩而失败；本次不宣称全面优于 Splat-Nav、FOCI 或 HRM。',
      '- 机器人固定朝向、半轴 0.12/0.10/0.08 m，不是汽车模型；未施加动力学、曲率、地形或朝向约束。',
      '- 图字节数不含输入地图和对象语言库。查询耗时不含地图载入和图预处理；因此不能作为系统端到端实时 FPS。',
      '- 每个算法最多 500 节点；均匀 PRM 使用固定 5000 次提案预算，实际节点数可能不足 500，详见 JSON。自由中心 PRM 按稳定组件顺序截取，尚不是空间均衡的强化 PRM。此消融不能充当调优后的最强官方规划基线。',
      '- 原生 free GMM 不等于 IRIS 的已证明自由空间。2σ 截断和 GT 顶点审计均不构成实物安全证明。',
      '- 下一步应先区分“Gaussian 的统计支持”和“实物障碍边界”：用实际观测约束及 occupied/free 联合概率构造经过校准的导航层，再研究局部 lineage 证书更新。不能直接删掉与相机冲突的大高斯来提高导航分数。',
      '- 室内 RGB 是预测标签的深度一致投影；室外是预测对象 AABB 投影，不是像素级 mask。全部 16 个查询均保存，未用 GT 筛选好看的结果。','',
      '## 独立核对','',
      '直接运行 Splat-Nav 官方交叠内核，对本次路径和直接起终点线段逐障碍交叉检查。结果见 `official_kernel_audit.json`；完整官方规划器均未复现。','',
      '统计文件包含逐场景、逐 seed、mean/std、场景 bootstrap 95% CI。CI 基于四张开发地图，不能替代独立测试集。','',
      '## 文件与复现','',
      '- `gallery.html`：全部检索、原图、椭球、路径和目标接近可视化。',
      '- `scene_wise.json` / `aggregate.json` / `metrics.csv`：完整定量结果。',
      '- 每场景 `navigation.json`：全部路径、起终点、失败原因、时序。',
      '- `manifest.json` / `resolved_config.json`：代码、模型、地图、PDF、上游提交和软件环境。',
      '- `endpoint_diagnostics.json`：相机位置碰撞/未知/自由覆盖分解、原生组件数、完整 native map 与局部几何 packet 字节；图不是完整地图字节。',
      '- `pytest.log` / `ctest.log`：回归测试；GPU 专用测试在 CPU 环境中明确跳过。',
      '- 原始运行目录：`'+str(root)+'`。此前原型和适配失败日志保留，见 manifest。','',
      '复现命令见技术文档第 76 号；本轮不需要下载新数据集或模型，不占用 GPU。']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    htmlrows=[]
    for r in rows:htmlrows.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['scene'],r['query_family'],SHORT[METHODS.index(r['method'])],str(r['successes'])+'/'+str(r['requests']),fmt(r['mean_path_length_m']),fmt(r['query_all_mean_ms']),fmt(r['preprocessing_mean_s'])])+'</tr>')
    body=['<h1>开放词汇检索与自由椭球规划</h1><p>冻结地图开发实验 · 4 场景 · 3 seeds · CPU · 无实机执行。不是官方论文完整系统复现。图成功不等于实物安全；室外失败全部保留。</p>',
          '<p><a href="README.md">完整说明</a> · <a href="metrics.csv">CSV</a> · <a href="scene_wise.json">逐场景</a> · <a href="aggregate.json">均值与置信区间</a></p>',
          '<img src="architecture.png"><img src="comparison.png"><img src="build_storage.png">',
          '<table><tr><th>Scene</th><th>任务族</th><th>Planner</th><th>成功</th><th>路径 m</th><th>查询 ms</th><th>预处理 s</th></tr>'+''.join(htmlrows)+'</table>']
    for scene in scenes:
        body.append('<h2>'+scene+'</h2><p>检索结果不按 GT 筛选。室外 AABB 不是实例 mask；椭球是 2σ 投影。</p>')
        for p in sorted((out/scene).glob('*.png')):
            body.append('<figure><a href="'+scene+'/'+p.name+'"><img loading="lazy" src="'+scene+'/'+p.name+'"></a><figcaption>'+p.stem+'</figcaption></figure>')
    (out/'gallery.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>检索与自由椭球规划</title><style>body{max-width:1250px;margin:30px auto;font:16px sans-serif;padding:20px;line-height:1.5}img{width:100%;height:auto}td,th{padding:7px;border:1px solid #ddd}table{border-collapse:collapse;font-size:13px}figure{margin:30px 0}</style>'+''.join(body)+'</html>')
    print(json.dumps(dict(report=str(out),rows=len(rows),trials=len(raw),aggregate=aggregate),ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/navigation-v3-20261010'))
    p.add_argument('--out',type=Path,default=ROOT/'reports/latest/navigation_retrieval_v1_20261010')
    a=p.parse_args();generate(a.root,a.out)
