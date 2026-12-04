#!/usr/bin/env python3
"""Regenerate both ground control and rotating-body reports from all raw rows."""
import collections
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from scipy.spatial.transform import Rotation
from gmmapro.navigation.ompl_common import save,sha
from gmmapro.navigation.se3_body import EllipsoidBody,interpolate

ROOT=Path('/root/gmmappro')
OUT=ROOT/'reports/latest/navigation_ground_so3_20261026'
RUN=Path('/runs/ground-se3-20261026')
CONTROL=Path('/runs/ground-semantic-final-20261026')
METHODS=['fixed_shape_control','rotating_body','rotating_body_free','rotating_free_refined']
SCENES=['Replica_office0','Replica_room0','constructed_courtyard']


def read(p):return json.loads(Path(p).read_text())


def collect(root,expected):
    rows=[];sources=[];groups=collections.defaultdict(list)
    for path in sorted(root.glob('*/*/seed-*/results.json')):
        data=read(path);assert data['complete'];scene,method,seed=path.parts[-4:-1]
        assert len(data['rows'])==8
        sources.append(dict(path=str(path),sha256=sha(path),scene=scene,method=method,seed=seed))
        for raw in data['rows']:
            row=dict(raw,scene=scene,method=method,seed=int(seed[5:]),source=str(path),
                build_s=data.get('build_s',data.get('manifest',{}).get('build_s')))
            rows.append(row);groups[(scene,method)].append(row)
    assert len(sources)==expected,(root,len(sources),expected)
    metrics=[]
    for (scene,method),rs in sorted(groups.items()):
        good=[r for r in rs if r['success']];timing=[r['query_s'] for r in rs]
        rates=[np.mean([r['success'] for r in rs if r['seed']==s]) for s in [0,1,2]]
        failures=collections.Counter(r.get('error',r['validation']['reason']) for r in rs if not r['success'])
        length=[r['validation']['path_length'] for r in good]
        metrics.append(dict(scene=scene,method=method,requests=len(rs),unique_tasks=8,successes=len(good),
            success_rate=len(good)/len(rs),seed_success_rates=rates,seed_std=float(np.std(rates,ddof=1)),
            query_mean_s=float(np.mean(timing)),query_p50_s=float(np.median(timing)),query_p95_s=float(np.percentile(timing,95)),
            path_length_success_only_m=float(np.mean(length)) if length else None,
            rotation_length_success_only_rad=float(np.mean([r['validation'].get('rotation_length_rad',0) for r in good])) if good else None,
            rotating_paths=sum((r.get('max_orientation_change_rad') or 0)>.01 for r in rs),
            free_hits=sum(r.get('free_certificate_hits',0) for r in rs),
            refinement_accepted=sum(r.get('refinement',{}).get('accepted',False) for r in rs),failures=dict(failures)))
    return rows,sources,metrics


def ellipse(ax,m,Q,color,alpha=.18,lw=.5):
    w,v=np.linalg.eigh(Q[:2,:2]);angle=np.degrees(np.arctan2(v[1,-1],v[0,-1]))
    ax.add_patch(Ellipse(m[:2],2*np.sqrt(w[-1]),2*np.sqrt(w[0]),angle=angle,facecolor=color,edgecolor=color,alpha=alpha,lw=lw))


def wire(ax,m,Q,color,alpha=.5):
    u=np.linspace(0,2*np.pi,17);v=np.linspace(0,np.pi,9)
    unit=np.stack(np.broadcast_arrays(np.cos(u)[:,None]*np.sin(v),np.sin(u)[:,None]*np.sin(v),np.cos(v)[None,:]),-1)
    pts=unit@np.linalg.cholesky(Q).T+m
    ax.plot_wireframe(pts[:,:,0],pts[:,:,1],pts[:,:,2],color=color,alpha=alpha,linewidth=.4,rstride=2,cstride=2)


def table(metrics):
    lines=['| Scene | Method | Valid / requests | Rate | Seed std | Mean / P95 query s | Successful length m |',
           '|---|---|---:|---:|---:|---:|---:|']
    for m in metrics:
        length='NA' if m['path_length_success_only_m'] is None else f"{m['path_length_success_only_m']:.3f}"
        lines.append(f"| {m['scene']} | {m['method']} | {m['successes']}/{m['requests']} | {m['success_rate']:.1%} | {m['seed_std']:.3f} | {m['query_mean_s']:.3f} / {m['query_p95_s']:.3f} | {length} |")
    return '\n'.join(lines)


def main():
    OUT.mkdir(parents=True,exist_ok=True);gallery=OUT/'visual_gallery';gallery.mkdir(exist_ok=True)
    rows,sources,metrics=collect(RUN,36);control,csources,cm=collect(CONTROL,63)
    save(OUT/'scene_wise.json',metrics);save(OUT/'fixed_yaw_ground_control.json',cm)
    compact=lambda values:[{k:v for k,v in r.items() if k not in ('poses','samples','controls','initial_route')} for r in values]
    save(OUT/'all_tasks.json',compact(rows));save(OUT/'fixed_yaw_all_tasks.json',compact(control))
    save(OUT/'manifest.json',dict(raw_sources=sources,control_sources=csources,
        rotation_config=read(RUN/'config.resolved.json'),fixed_config=read(CONTROL/'config.resolved.json'),
        evaluated_source_commit='27f6887',post_run_guard='Additional atlas/model equality validation; no change for these matching maps',
        report_code_sha256=sha(Path(__file__))))
    rng=np.random.default_rng(0);aggregate=[]
    for method in METHODS:
        vals=np.array([m['success_rate'] for m in metrics if m['method']==method])
        ci=np.quantile(vals[rng.integers(0,len(vals),(10000,len(vals)))].mean(1),[.025,.975])
        aggregate.append(dict(method=method,macro_success=float(vals.mean()),scene_std=float(vals.std(ddof=1)),
            scene_bootstrap95=ci.tolist(),caution='Only 3 heterogeneous development scenes; not a final generalization estimate'))
    save(OUT/'aggregate.json',aggregate)
    paired=[]
    for scene in SCENES:
        base={(r['seed'],r['task']):r for r in rows if r['scene']==scene and r['method']==METHODS[0]}
        for method in METHODS[1:]:
            other=[r for r in rows if r['scene']==scene and r['method']==method]
            common=[(base[(r['seed'],r['task'])],r) for r in other if r['success'] and base[(r['seed'],r['task'])]['success']]
            paired.append(dict(scene=scene,method=method,common_successes=len(common),
                length_delta_m=float(np.mean([b['validation']['path_length']-a['validation']['path_length'] for a,b in common])) if common else None,
                success_delta=float(np.mean([r['success']-base[(r['seed'],r['task'])]['success'] for r in other]))))
    save(OUT/'paired.json',paired)
    figures=[]
    with PdfPages(OUT/'ground_semantic_SO3_results.pdf') as pdf:
        fig,axes=plt.subplots(1,2,figsize=(15,5))
        for k,method in enumerate(METHODS):
            mm=[next(m for m in metrics if m['scene']==s and m['method']==method) for s in SCENES]
            axes[0].bar(np.arange(3)+k*.19,[m['success_rate'] for m in mm],width=.18,label=method)
            axes[1].bar(np.arange(3)+k*.19,[m['query_mean_s'] for m in mm],width=.18,label=method)
        for ax in axes:ax.set_xticks(np.arange(3)+.28,SCENES);ax.tick_params(axis='x',rotation=12);ax.grid(axis='y',alpha=.2)
        axes[0].set_ylabel('Independently validated success');axes[1].set_ylabel('Mean query time [s], all attempts')
        axes[0].legend(fontsize=8);fig.suptitle('SO(3) ground development: SAME .12/.08/.08 body and tasks; three seeds, eight tasks/scene')
        fig.tight_layout();fig.savefig(OUT/'metrics.png',dpi=140);pdf.savefig(fig);plt.close(fig)
        for scene in SCENES:
            packet=read(CONTROL/scene/'tasks.json');targets=read(CONTROL/scene/'targets.json');source=Path(packet['source'])
            meta=read(source/'manifest.json');scale=meta['scale'];origin=np.array(meta['offset'])
            obs=np.load(source/'observed_points.npz')['points'];obs=obs[::max(1,len(obs)//30000)]/scale+origin
            occ=np.load(source/'occupied_geometry.npz');free=np.load(source/'free_geometry.npz')
            om=occ['means']/scale+origin;oq=occ['covariances']/scale**2*4
            fm=free['means']/scale+origin;fq=free['covariances']/scale**2*9
            body=EllipsoidBody((.12,.08,.08));z=packet['support']['body_z']
            oi=np.flatnonzero(abs(om[:,2]-z)<np.sqrt(oq[:,2,2])+.12);oi=oi[::max(1,len(oi)//120)]
            fi=np.flatnonzero(abs(fm[:,2]-z)<np.sqrt(fq[:,2,2]));fi=fi[::max(1,len(fi)//45)]
            selected=[r for r in rows if r['scene']==scene and r['seed']==0]
            for task in packet['tasks']:
                fig,axes=plt.subplots(2,3,figsize=(15,9));top=axes[0]
                isrep=scene.startswith('Replica_');short=scene[len('Replica_'):]
                for ax,frame,title in [(top[0],task['start_camera_frame'],'Actual RGB: source camera near start'),(top[1],task.get('rgb_frame'),'Actual RGB: retrieved-object view')]:
                    if isrep and frame is not None:
                        image=Path('/data/Replica')/short/'results'/f'frame{frame:06d}.jpg'
                        ax.imshow(Image.open(image));ax.set_title(title+f' / frame {frame}')
                    else:
                        ax.scatter(obs[:,0],obs[:,1],c=obs[:,2],s=.15,cmap='viridis');ax.set_aspect('equal');ax.set_title('Synthetic observed geometry (no original RGB)')
                    ax.axis('off')
                top[2].scatter(obs[:,0],obs[:,1],c=obs[:,2],s=.15,cmap='viridis');top[2].set_aspect('equal')
                target=targets[task['target_key']];pts=np.array(target['points'])
                top[2].scatter(pts[::max(1,len(pts)//500),0],pts[::max(1,len(pts)//500),1],c='magenta',s=1)
                top[2].set_title('Observed scene + predicted target support (magenta)')
                for ax,method in zip(axes[1],METHODS[:3]):
                    row=next(r for r in selected if r['task']==task['task'] and r['method']==method)
                    floor=obs[abs(obs[:,2]-packet['support']['floor_z'])<.07]
                    ax.scatter(floor[:,0],floor[:,1],s=.3,c='#bbbbbb')
                    for i in oi:ellipse(ax,om[i],oq[i],'tomato',.13)
                    for i in fi:ellipse(ax,fm[i],fq[i],'deepskyblue',.08)
                    start,goal=np.array(task['start']),np.array(task['goal'])
                    ax.plot(start[0],start[1],'go');ax.plot(goal[0],goal[1],'m*',ms=11)
                    if row['poses']:
                        path=np.array(row['poses']);ax.plot(path[:,0],path[:,1],color='black' if row['success'] else 'red',lw=1.4)
                        samples=[]
                        for a,b in zip(path[:-1],path[1:]):samples.extend(interpolate(a,b,t) for t in np.linspace(0,1,4))
                        for p in samples[::max(1,len(samples)//12)]:
                            ellipse(ax,p[:3],body.shape(p),'gold',.7)
                            direction=Rotation.from_quat(p[3:]).as_matrix()[:,0]*.16
                            ax.arrow(p[0],p[1],direction[0],direction[1],head_width=.035,color='black',length_includes_head=True)
                    ax.set_aspect('equal');ax.set_xlim(packet['bounds']['lo'][0],packet['bounds']['hi'][0]);ax.set_ylim(packet['bounds']['lo'][1],packet['bounds']['hi'][1]);ax.grid(alpha=.15)
                    ax.set_title(method+'\n'+('VALID' if row['success'] else 'FAILED')+f" | {row['query_s']:.2f}s",fontsize=10)
                fig.suptitle(f"{scene} | task {task['task']} | query={task['query']} | predicted object={task['object_id']}\nRed: occupied 2 sigma; blue: native-free proposals 3 sigma (not safety proof); gold: actual rotated body. Display subset only.",fontsize=11)
                fig.tight_layout();name=f"{scene}_task{task['task']:02d}.png";fig.savefig(gallery/name,dpi=115);pdf.savefig(fig);plt.close(fig);figures.append(name)
            # True 3D body attitudes: choose max rotation, not best success.
            candidates=[r for r in selected if r['method']=='rotating_body' and r['poses']]
            if candidates:
                row=max(candidates,key=lambda r:r['max_orientation_change_rad']);path=np.array(row['poses'])
                fig=plt.figure(figsize=(11,8));ax=fig.add_subplot(111,projection='3d')
                ax.scatter(obs[::3,0],obs[::3,1],obs[::3,2],c=obs[::3,2],s=.15,alpha=.12,cmap='gray')
                for i in oi[::4]:wire(ax,om[i],oq[i],'tomato',.2)
                for i in fi[::3]:wire(ax,fm[i],fq[i],'deepskyblue',.12)
                ax.plot(path[:,0],path[:,1],path[:,2],color='black',lw=2)
                samples=[]
                for a,b in zip(path[:-1],path[1:]):samples.extend(interpolate(a,b,t) for t in np.linspace(0,1,3))
                for p in samples[::max(1,len(samples)//15)]:
                    wire(ax,p[:3],body.shape(p),'darkorange',.9)
                    d=Rotation.from_quat(p[3:]).as_matrix()[:,0]*.25
                    ax.quiver(*p[:3],*d,color='red',length=1)
                ax.set_xlabel('world x [m]');ax.set_ylabel('world y [m]');ax.set_zlabel('world z [m]')
                ax.set_box_aspect(np.maximum(np.ptp(obs,axis=0),.2));ax.view_init(35,-65)
                ax.set_title(f"{scene}: actual SO(3) body trajectory, task {row['task']} | valid={row['success']}\nNegative world z is original frame, not an upside-down camera")
                name=scene+'_poses3d.png';fig.savefig(gallery/name,dpi=140);pdf.savefig(fig);plt.close(fig);figures.append(name)
    # Compact presentation copy: do not store tens of MB of repeated vector points.
    intro=plt.figure(figsize=(12,8));intro.text(.04,.93,'Single ellipsoid: translation + SO(3), not a fixed circumsphere',fontsize=16,weight='bold')
    lines=[
        'Geometry: native occupied/free GMMap. Body shape: R diag(a^2) R^T.',
        'Continuous motion: linear xyz + shortest-arc quaternion SLERP.',
        'Free constraint: n.p + sqrt(n.R.B.R^T.n) <= b; full swept-body verification.',
        'Ground runs: unrestricted yaw, <=15 deg tilt; no flight, no articulated leg dynamics.',
        'Independent reference triangles validate the actual rotating body, not a sphere.',
        'New SO(3) RRT/refinement adapter is NOT official full FOCI/Splat-Nav SE(3).',
        'Small body axes: .12/.08/.08 m. Three scenes x eight tasks x three seeds.',
        '288 requests including refinement ablation. Fixed large-body control: 504 requests.',
        'Results do NOT establish universal speed or success improvements.',
        'Room0: native/mesh discrepancy. Courtyard: timeouts, extra orientation/free-query cost.',
        'Raw metrics, configs, failure reasons and hashes: accompanying JSON / README.',
        'Actual Replica RGB shown; semantic correctness of retrieved objects is not scored.',
        'All seed-0 tasks visualized, including failures; no cherry-picking.'
    ]
    for i,line in enumerate(lines):intro.text(.04,.85-i*.055,line,fontsize=11)
    intro.savefig(OUT/'technical_summary.png',dpi=120);plt.close(intro)
    pages=[Image.open(p).convert('RGB') for p in [OUT/'technical_summary.png',OUT/'metrics.png']+[gallery/f for f in figures]]
    pages[0].save(OUT/'ground_semantic_SO3_results.pdf',save_all=True,append_images=pages[1:],resolution=115,quality=82,
        title='Ground semantic targets and single rotating ellipsoid: development results')
    for page in pages:page.close()
    text='''# 地面语义目标与可旋转单椭球：开发验证

本轮将机器人从固定朝向/外接球推进到 **位置 + 四元数 SO(3) 单椭球**。新协议使用半轴 (.12,.08,.08) 米；不是多关节或动力学控制器。
所有 36 个 SO(3) 批次 / 288 次请求，以及此前 63 个固定朝向地面批次 / 504 次请求均已记录，没有删掉失败。

## 新增能力与边界

- 碰撞核支持任意 roll/pitch/yaw；地面评测 yaw 无限制、总倾角 ≤15°，中心高度固定，无空中捷径。
- 障碍检查使用旋转后的真实椭球；外接球仅用于候选剪枝/旋转位移上界，不再作为最终机器人形状。
- 每段为线性平移 + 最短弧 SLERP，连续包络递归认证，不能只检查路径采样点。
- 独立原始三角面验证器也按实际姿态白化三角面；不是规划用椭球、验收仍用球。
- 支持姿态相关的 Gaussian overlap 六维梯度及精确椭球支撑约束。局部优化失败或连续认证失败明确回退初始路径。
- 这里的新 SO(3) RRT/局部优化为独立适配，**不是官方 FOCI/Splat 已完整迁移至 SO(3)**。原版求解器的地面对照保持固定朝向，单列下表。

## 指标：相同小椭球、相同任务与地图

每场景 8 个唯一任务 × seeds 0/1/2。重复种子不是 24 个独立场景。路径均值只统计成功，另见 paired.json 的共同成功配对差值。

'''+table(metrics)+'''

## 结果不能被美化

office0 以直接路径为主，不构成旋转优势证据。room0 多条路径在 native 模型上安全却未通过原参考表面验收，说明仍有建图支撑/有限观测误差；不能通过降低 2σ 或忽略参考表面来“修好”成功率。
constructed_courtyard 的主要失败为 8 秒规划预算；自由证书查询和 SO(3) 状态空间扩大可能增加成本。当前结果**不证明自由椭球或可旋转机器人全面胜过固定朝向**。
任务继承大机器人可用节点，存在有利于固定朝向的任务选择偏置；本表用于接口/实现回归，不是最终旋转能力论文主表。

## 独立协议：较大机器狗本体，固定朝向地面控制

下表半轴 (.35,.18,.22) 米，与上表机器人尺寸不同，不能跨表宣称成功率提升。固定朝向仿射白化是精确椭球转换，不是外接球近似。

'''+table(cm)+'''

Splat 使用固定上游走廊/QP，加地面初始化与高度约束；free_corridor 复用认证凸域，free_metric 增加 PSD 切平面度量。FOCI 使用固定上游求解器，加地面初始化/高度和共同弧长时间规则；free_hull 对可认证区间约束所有 MINVO 位置凸包顶点，未覆盖区间不能声称硬安全。严格结果以额外参考表面验收为准。
2σ→1.5σ 的对照没有解决 room0，且有场景独立验收变差；所以不能把所有失败归结为 2σ 过保守。

## 语义任务与图像

Replica 起点来自真实相机轨迹的房间内地面投影，位移不超过 .75m；目标来自冻结 SigLIP top-1 实例 GMM 的 .5–1.2m 接近点，未按可达性挑选。图中展示真实 RGB，而非生成场景图。
**语义检索正确率尚未标注验收**；room0 的 television 与 lamp 检索到同一个对象，已原样保留，不能称全部语义目标正确。起点 RGB 是相机原采集视角，不是机器狗规划后仿真的视角。
constructed_courtyard 无真实 RGB/语义，明确显示合成观测几何。

## 文件与复现

- [全部场景指标](scene_wise.json)、[逐任务指标](all_tasks.json)、[固定朝向对照](fixed_yaw_ground_control.json)、[来源与配置](manifest.json)。完整轨迹保留于逐任务 source 指向的 /runs 文件，不将整套原始轨迹重复提交到 Git。
- [3 场景宏平均与 scene bootstrap CI](aggregate.json)：样本很少，CI 不能用于强泛化结论。
- [可视化目录](visual_gallery/README.md)、[PDF 图集](ground_semantic_SO3_results.pdf)、[详细技术路线](TECHNICAL_ROUTE.md)

```bash
PYTHONPATH=src python scripts/run-ground-semantic-batch.py --gpu 7
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python scripts/run-ground-se3-navigation.py --batch
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python scripts/refine-ground-se3-results.py
PYTHONPATH=src MPLBACKEND=Agg python scripts/report-ground-se3-navigation.py
PYTHONPATH=src pytest -q
ctest --test-dir third_party/GMMap/build-cpu --output-on-failure
```

原始大文件在 /runs/ground-semantic-final-20261026 与 /runs/ground-se3-20261026。历史复现源码为 27f6887；后来仅加入 atlas/occupied 一致性保护，当前代码不能覆盖/冒充历史源码 hash。重新运行请使用新的 --root，严格源 hash 不符时应停止而不是覆盖。
'''
    (OUT/'README.md').write_text(text)
    (gallery/'README.md').write_text('# 原始 RGB、地图、路径与旋转本体\n\n所有任务 seed 0，包括失败；不是仅显示成功样例。\n\n'+'\n'.join(f'![{f}]({f})\n' for f in figures))
    (OUT/'index.html').write_text('<meta charset="utf-8"><h1>Ground / SO(3) gallery</h1><p>All seed-0 tasks including failures. Red occupied, blue free, gold rotating robot.</p>'+''.join(f'<h2>{f}</h2><img width="1200" src="visual_gallery/{f}">' for f in figures))
    print('VALIDATED',len(rows),'+',len(control),'rows;',len(figures),'gallery figures',flush=True)


if __name__=='__main__':main()
