#!/usr/bin/env python3
"""Validated upstream SO(3) report: all requests, actual spline plots, paired stats."""
import argparse
import collections
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.ticker import MaxNLocator
from PIL import Image
from scipy.spatial.transform import Rotation
from gmmapro.navigation.ompl_common import save,sha
from gmmapro.navigation.pose_spline_contract import evaluate_spans,evaluate_pose_spline
from gmmapro.navigation.se3_body import EllipsoidBody

ROOT=Path(__file__).resolve().parents[1]
METHODS=['splat_so3','splat_so3_free','foci_so3','foci_so3_free']
COLORS=['#4c72b0','#55a868','#c44e52','#8172b3']


def read(path):return json.loads(Path(path).read_text())


def mean(values):return float(np.mean(values)) if len(values) else None


def reason(r):
    if r['success']:return 'success'
    if r.get('error'):return r['error']
    if not r.get('solver_success'):return 'solver:'+str(r.get('solver_status'))
    if not r['native_validation']['valid']:return r['native_validation']['reason']
    if not r['reference_validation']['valid']:return r['reference_validation']['reason']
    if r.get('constraint_violation',0)>1e-5:return 'constraint_residual_gt_1e-5'
    return 'endpoint_or_residual'


def ellipse(ax,m,Q,color,alpha=.18):
    w,v=np.linalg.eigh(Q[:2,:2]);angle=np.degrees(np.arctan2(v[1,-1],v[0,-1]))
    ax.add_patch(Ellipse(m[:2],2*np.sqrt(w[-1]),2*np.sqrt(w[0]),angle=angle,facecolor=color,edgecolor=color,alpha=alpha,lw=.4))


def wire(ax,m,Q,color,alpha=.5):
    u=np.linspace(0,2*np.pi,13);v=np.linspace(0,np.pi,7)
    pts=np.stack(np.broadcast_arrays(np.cos(u)[:,None]*np.sin(v),np.sin(u)[:,None]*np.sin(v),np.cos(v)[None,:]),-1)@np.linalg.cholesky(Q).T+m
    ax.plot_wireframe(pts[:,:,0],pts[:,:,1],pts[:,:,2],color=color,alpha=alpha,linewidth=.35,rstride=2,cstride=2)


def table(metrics):
    lines=['| 场景 | 方法（官方代码 SO(3) 扩展） | 成功/总数 | 成功率 | 种子 std | 查询均值/P95 s | 成功路径长 m |',
           '|---|---|---:|---:|---:|---:|---:|']
    for m in metrics:
        length='—' if m['length_success_m'] is None else f"{m['length_success_m']:.3f}"
        lines.append(f"| {m['scene']} | {m['method']} | {m['successes']}/{m['requests']} | {m['success_rate']:.1%} | {m['seed_std']:.3f} | {m['query_mean_s']:.3f}/{m['query_p95_s']:.3f} | {length} |")
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs-root',type=Path,default=Path('/runs/official-so3-full-v1'))
    p.add_argument('--out',type=Path,default=ROOT/'reports/latest/navigation_official_so3_20261026');args=p.parse_args()
    cfg=read(args.runs_root/'resolved.json');config=cfg['config'];out=args.out;out.mkdir(parents=True,exist_ok=True)
    gallery=out/'visual_gallery';gallery.mkdir(exist_ok=True);rows=[];sources=[];metrics=[];input_audit={}
    for scene in config['scenes']:
        packet=read(Path(config['tasks_source'])/scene/'tasks.json')
        source=Path(packet['source']);expected=packet['contract']['source']
        actual={name:sha(source/name) for name in expected}
        assert actual==expected,(scene,'map inputs changed since task freeze')
        input_audit[scene]=dict(map_hashes=actual,reference_mesh_sha256=sha(source/'mesh.npz'),
            tasks_sha256=sha(Path(config['tasks_source'])/scene/'tasks.json'))
        for method in METHODS:
            group=[]
            for seed in config['seeds']:
                path=args.runs_root/scene/method/f'seed-{seed}'/'results.json';data=read(path)
                assert data['complete'] and len(data['rows'])==8,(path,len(data['rows']))
                assert data['manifest']['contract']==cfg['contract'],path
                assert data['manifest']['config']==config,path
                assert data['manifest']['scene']==scene and data['manifest']['method']==method and data['manifest']['seed']==seed,path
                assert data['manifest']['tasks_sha256']==input_audit[scene]['tasks_sha256'] and data['manifest']['source']==expected,path
                sources.append(dict(path=str(path),sha256=sha(path),scene=scene,method=method,seed=seed))
                for raw in data['rows']:
                    r=dict(raw,scene=scene,method=method,seed=seed,peak_rss_bytes=data['peak_rss_bytes'],build_s=data['manifest']['build_s'],
                        atlas_cells=(data.get('atlas') or {}).get('cells',0),atlas_bytes=(data.get('atlas') or {}).get('bytes',0))
                    if r.get('spans'):
                        twists=np.array([evaluate_pose_spline(r['spans'],r['duration_s'],t)[1] for t in np.linspace(0,r['duration_s'],201)])
                        r['sampled_max_speed_m_s']=float(np.linalg.norm(twists[:,:3],axis=1).max())
                        r['sampled_max_world_angular_speed_rad_s']=float(np.linalg.norm(twists[:,3:],axis=1).max())
                    r['failure_class']=reason(r);group.append(r);rows.append(r)
            good=[r for r in group if r['success']];times=[r['query_s'] for r in group]
            rates=[mean([r['success'] for r in group if r['seed']==s]) for s in config['seeds']]
            metric=dict(scene=scene,method=method,requests=len(group),successes=len(good),success_rate=len(good)/len(group),
                seed_rates=rates,seed_std=float(np.std(rates,ddof=1)),query_mean_s=mean(times),query_p50_s=float(np.median(times)),
                query_p95_s=float(np.percentile(times,95)),length_success_m=mean([r['path_length_m'] for r in good]),
                rotation_success_rad=mean([r['angular_length_rad'] for r in good]),
                endpoint_error_success_m=mean([r['goal_error'] for r in good]),
                endpoint_rotation_error_success_rad=mean([r['endpoint_rotation_error_rad'] for r in good]),
                max_sampled_speed_success_m_s=max([r['sampled_max_speed_m_s'] for r in good],default=None),
                max_sampled_angular_speed_success_rad_s=max([r['sampled_max_world_angular_speed_rad_s'] for r in good],default=None),
                validation_mean_s=mean([r['validation_s'] for r in group]),build_mean_s=mean([r['build_s'] for r in group]),
                peak_rss_bytes=max(r['peak_rss_bytes'] for r in group),solver_converged=sum(bool(r.get('solver_success')) for r in group),
                native_valid=sum(r['native_validation']['valid'] for r in group),reference_valid=sum(r['reference_validation']['valid'] for r in group),
                free_hulls_or_corridors=sum(r.get('free_hulls',r.get('free_corridors',0)) for r in group),
                native_spline_free_certificate_hits=sum(r.get('native_spline_certificate',{}).get('free_hits',0) for r in group),
                atlas_cells=max(r['atlas_cells'] for r in group),atlas_bytes=max(r['atlas_bytes'] for r in group),
                failures=dict(collections.Counter(reason(r) for r in group if not r['success'])))
            for key in ['times_astar','times_opt','times_polytope','solver_compile_s','iterations']:
                metric[key+'_available_mean']=mean([r[key] for r in group if r.get(key) is not None])
            metrics.append(metric)
    assert len(rows)==288
    paired=[]
    for scene in config['scenes']:
        for base,ours in [('splat_so3','splat_so3_free'),('foci_so3','foci_so3_free')]:
            a={(r['task'],r['seed']):r for r in rows if r['scene']==scene and r['method']==base}
            b={(r['task'],r['seed']):r for r in rows if r['scene']==scene and r['method']==ours}
            assert set(a)==set(b)
            common=[k for k in a if a[k]['success'] and b[k]['success']]
            paired.append(dict(scene=scene,base=base,ours=ours,common_successes=len(common),
                gained=sum(not a[k]['success'] and b[k]['success'] for k in a),lost=sum(a[k]['success'] and not b[k]['success'] for k in a),
                success_delta=mean([int(b[k]['success'])-int(a[k]['success']) for k in a]),
                length_delta_common_m=mean([b[k]['path_length_m']-a[k]['path_length_m'] for k in common]),
                query_delta_all_s=mean([b[k]['query_s']-a[k]['query_s'] for k in a]),
                query_delta_common_s=mean([b[k]['query_s']-a[k]['query_s'] for k in common])))
    rng=np.random.default_rng(0);aggregate=[]
    for method in METHODS:
        group=[m for m in metrics if m['method']==method];values=np.array([m['success_rate'] for m in group])
        ci=np.quantile(values[rng.integers(0,len(values),(10000,len(values)))].mean(1),[.025,.975])
        aggregate.append(dict(method=method,successes=sum(m['successes'] for m in group),requests=sum(m['requests'] for m in group),
            macro_success=float(values.mean()),scene_std=float(values.std(ddof=1)),scene_bootstrap95=ci.tolist(),
            macro_query_s=mean([m['query_mean_s'] for m in group]),warning='3 development scenes, not final generalization evidence'))
    save(out/'scene_wise.json',metrics);save(out/'aggregate.json',aggregate);save(out/'paired.json',paired)
    bulky={'poses','spans','controls','polytopes','initial_route'}
    save(out/'all_tasks.json',[{k:v for k,v in r.items() if k not in bulky} for r in rows])
    save(out/'manifest.json',dict(sources=sources,resolved=cfg,input_audit=input_audit,report_sha256=sha(Path(__file__))))
    pages=[]
    fig=plt.figure(figsize=(14,9));fig.text(.05,.93,'Official-code SO(3) planner migration: FOCI / Splat + native free space',fontsize=16,weight='bold')
    text=[
        'Same native GMMap occupied/free geometry. Body: R diag(.12^2,.08^2,.08^2) R^T.',
        'FOCI: pose A* -> cubic B-spline / MINVO -> rotating Warp overlap -> IPOPT/MUMPS.',
        'Splat: pose A* -> official collision set + decomposition -> Bezier C3 + Clarabel SCP.',
        'Free extension: occupied-certified native-free cells + convex rotating-body support majorants.',
        'Actual polynomial trajectory is checked continuously; not sampled straight chords.',
        'Independent original triangles reject map misses. Unresolved safety is a failure.',
        'General core: xyz + SO(3), in-place rotation, world twist, exact endpoint attitudes.',
        'This ground regression: free yaw / tilt <=15 deg, height .48 m; not a leg controller.',
        'Three development scenes x 8 frozen semantic tasks x 3 seeds x 4 methods = 288 requests.',
        'Official-code extensions, NOT unmodified paper timing/results. No RRT fallback.',
        'Warp runs on an explicitly selected GPU; CasADi, A* and Clarabel remain CPU work.',
        'Build and final validation times are separate. Query time includes internal validation.',
        'All seed-0 tasks visualized, including failures. Ellipsoids displayed as a subset only.',
        'Raw trajectories, manifests, all failure reasons and package versions remain under /runs.'
    ]
    for i,line in enumerate(text):fig.text(.05,.86-i*.052,line,fontsize=11)
    fig.savefig(out/'technical_route.png',dpi=125);plt.close(fig);pages.append(out/'technical_route.png')
    fig,axes=plt.subplots(1,3,figsize=(17,5))
    for k,method in enumerate(METHODS):
        mm=[next(m for m in metrics if m['method']==method and m['scene']==s) for s in config['scenes']]
        for ax,key in zip(axes,['success_rate','query_mean_s','length_success_m']):
            ax.bar(np.arange(3)+.19*k,[m[key] or 0 for m in mm],width=.18,color=COLORS[k],label=method)
    for ax,title in zip(axes,['Independently valid success rate','Mean query time: all attempts [s]','Path length: successful attempts only [m]']):
        ax.set_title(title,fontsize=10);ax.set_xticks(np.arange(3)+.285,config['scenes']);ax.tick_params(axis='x',rotation=15);ax.grid(axis='y',alpha=.2)
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'metrics.png',dpi=130);plt.close(fig);pages.append(out/'metrics.png')
    fig,axes=plt.subplots(1,2,figsize=(15,5))
    for k,method in enumerate(METHODS):
        rs=[r for r in rows if r['method']==method];tt=np.sort([r['query_s'] for r in rs])
        axes[0].plot(tt,np.arange(1,len(tt)+1)/len(tt),label=method,color=COLORS[k])
        stages=[sum(r.get('solver_success',False) for r in rs),sum(r['native_validation']['valid'] for r in rs),sum(r['reference_validation']['valid'] for r in rs),sum(r['success'] for r in rs)]
        axes[1].bar(np.arange(4)+k*.19,stages,width=.18,color=COLORS[k],label=method)
    axes[0].set(xlabel='Query wall time [s]',ylabel='Empirical CDF');axes[0].legend(fontsize=8)
    axes[1].set_xticks(np.arange(4)+.285,['Converged','Native valid','Mesh valid','Final success']);axes[1].set_ylabel('Count / 72 requests per method')
    fig.tight_layout();fig.savefig(out/'timing_and_validation.png',dpi=130);plt.close(fig);pages.append(out/'timing_and_validation.png')
    fig,ax=plt.subplots(figsize=(17,9));ax.axis('off')
    cells=[]
    for m in metrics:
        cells.append([m['scene'],m['method'],f"{m['successes']}/{m['requests']}",f"{m['success_rate']:.3f}",f"{m['seed_std']:.3f}",
            f"{m['query_mean_s']:.3f} / {m['query_p95_s']:.3f}", 'NA' if m['length_success_m'] is None else f"{m['length_success_m']:.3f}",
            f"{m['validation_mean_s']:.3f}",f"{m['peak_rss_bytes']/2**20:.1f}"])
    tab=ax.table(cellText=cells,colLabels=['Scene','SO(3) extension','Valid','Rate','Seed std','Query mean / P95 s','Length m*','Validation s','RSS MiB'],loc='upper center',cellLoc='center')
    tab.auto_set_font_size(False);tab.set_fontsize(8);tab.scale(1,2)
    fig.suptitle('Complete scene-wise metrics (all 288 requests)',fontsize=16)
    for i,a in enumerate(aggregate):
        fig.text(.06,.25-i*.04,f"{a['method']}: macro success {a['macro_success']:.3f}; scene std {a['scene_std']:.3f}; scene-bootstrap 95% CI [{a['scene_bootstrap95'][0]:.3f}, {a['scene_bootstrap95'][1]:.3f}]",fontsize=11)
    fig.text(.06,.04,'* Length uses successful attempts only; paired common-success deltas in paired.json. Three development scenes are not a final test set.',fontsize=10)
    fig.savefig(out/'complete_metrics.png',dpi=130);plt.close(fig);pages.append(out/'complete_metrics.png')
    files=[]
    for scene in config['scenes']:
        packet=read(Path(config['tasks_source'])/scene/'tasks.json');source=Path(packet['source']);meta=read(source/'manifest.json')
        scale=meta['scale'];origin=np.array(meta['offset']);obs=np.load(source/'observed_points.npz')['points']
        obs=obs[::max(1,len(obs)//20000)]/scale+origin
        occ=np.load(source/'occupied_geometry.npz');free=np.load(source/'free_geometry.npz')
        om=occ['means']/scale+origin;oq=occ['covariances']/scale**2*config['occupied_sigma']**2
        fm=free['means']/scale+origin;fq=free['covariances']/scale**2*config['free_proposal_sigma']**2
        body=EllipsoidBody(config['body_axes_m']);z=packet['support']['body_z']
        oi=np.flatnonzero(abs(om[:,2]-z)<np.sqrt(oq[:,2,2])+.12);oi=oi[::max(1,len(oi)//110)]
        fi=np.flatnonzero(abs(fm[:,2]-z)<np.sqrt(fq[:,2,2]));fi=fi[::max(1,len(fi)//35)]
        for task in packet['tasks']:
            fig=plt.figure(figsize=(18,12));grid=fig.add_gridspec(3,4)
            for j,(frame,title) in enumerate([(task.get('start_camera_frame'),'Original RGB near start'),(task.get('rgb_frame'),'Original RGB: retrieval view')]):
                ax=fig.add_subplot(grid[0,j]);image=Path('/data/Replica')/scene.replace('Replica_','')/'results'/f'frame{int(frame or 0):06d}.jpg'
                if scene.startswith('Replica_') and frame is not None and image.exists():ax.imshow(Image.open(image));ax.set_title(title+f' ({frame})')
                else:ax.scatter(obs[:,0],obs[:,1],c=obs[:,2],s=.2,cmap='viridis');ax.set_title('Constructed geometry; no source RGB')
                ax.axis('off')
            ax=fig.add_subplot(grid[0,2:]);ax.scatter(obs[:,0],obs[:,1],c=obs[:,2],s=.25,cmap='viridis')
            for i in oi:ellipse(ax,om[i],oq[i],'tomato',.2)
            for i in fi:ellipse(ax,fm[i],fq[i],'deepskyblue',.1)
            ax.set_aspect('equal');ax.set_title(f'Native GMMap: {len(om)} occupied / {len(fm)} free (display subset)')
            for j,method in enumerate(METHODS):
                r=next(r for r in rows if r['scene']==scene and r['method']==method and r['seed']==0 and r['task']==task['task'])
                path=evaluate_spans(np.array(r['spans']),61) if r.get('spans') else None
                ax=fig.add_subplot(grid[1,j]);ax.scatter(obs[:,0],obs[:,1],s=.1,c='gray',alpha=.15)
                for i in oi:ellipse(ax,om[i],oq[i],'tomato',.13)
                for i in fi:ellipse(ax,fm[i],fq[i],'deepskyblue',.06)
                ax.plot(task['start'][0],task['start'][1],'go');ax.plot(task['goal'][0],task['goal'][1],'m*',ms=10)
                if path is not None:
                    ax.plot(path[:,0],path[:,1],color=COLORS[j] if r['success'] else 'red',lw=1.5)
                    for q in path[::max(1,len(path)//12)]:
                        ellipse(ax,q[:3],body.shape(q),'gold',.7)
                        v=Rotation.from_quat(q[3:]).as_matrix()[:,0]*.15
                        ax.arrow(q[0],q[1],v[0],v[1],head_width=.035,color='black',length_includes_head=True)
                ax.set_aspect('equal');ax.set_xlim(packet['bounds']['lo'][0],packet['bounds']['hi'][0]);ax.set_ylim(packet['bounds']['lo'][1],packet['bounds']['hi'][1])
                ax.set_title(f"{method}: {'VALID' if r['success'] else 'FAILED'}\n{r['query_s']:.2f}s | {reason(r)[:48]}",fontsize=9)
                ax=fig.add_subplot(grid[2,j],projection='3d')
                lower=path[:,:3].min(0)-.5 if path is not None else obs.min(0)
                upper=path[:,:3].max(0)+.5 if path is not None else obs.max(0)
                local=obs[np.all((obs>=lower)&(obs<=upper),axis=1)][::3]
                ax.scatter(local[:,0],local[:,1],local[:,2],s=.4,c='gray',alpha=.2)
                for i in oi[::5]:
                    e=np.sqrt(np.diag(oq[i]))
                    if np.all(om[i]-e>=lower) and np.all(om[i]+e<=upper):wire(ax,om[i],oq[i],'tomato',.16)
                for i in fi[::4]:
                    e=np.sqrt(np.diag(fq[i]))
                    if np.all(fm[i]-e>=lower) and np.all(fm[i]+e<=upper):wire(ax,fm[i],fq[i],'deepskyblue',.1)
                if path is not None:
                    ax.plot(path[:,0],path[:,1],path[:,2],color=COLORS[j],lw=1.4)
                    for q in path[::max(1,len(path)//9)]:
                        wire(ax,q[:3],body.shape(q),'darkorange',.95)
                        d=Rotation.from_quat(q[3:]).as_matrix()[:,0]*.16;ax.quiver(*q[:3],*d,color='black',length=1)
                    ax.set_xlim(lower[0],upper[0]);ax.set_ylim(lower[1],upper[1]);ax.set_zlim(lower[2],upper[2]);ax.set_box_aspect(upper-lower)
                else:ax.set_box_aspect(np.maximum(np.ptp(obs,axis=0),.3))
                ax.view_init(35,-65);ax.set_title('Actual pose trajectory (local 3D zoom)',fontsize=9)
                for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:axis.set_major_locator(MaxNLocator(3))
                ax.set_xlabel('x [m]');ax.set_ylabel('y [m]');ax.set_zlabel('z [m]')
            fig.suptitle(f"{scene} | task {task['task']} | '{task['query']}' | seed 0 (all tasks, no cherry-picking)\nRed occupied / blue free proposals / gold rotating body. Map free proposals alone are NOT collision certificates.",fontsize=12)
            fig.tight_layout(rect=[0,0,1,.95]);name=f'{scene}_task{task["task"]:02d}.jpg';fig.savefig(gallery/name,dpi=105);plt.close(fig)
            files.append(name);pages.append(gallery/name)
    workspace=Path('/runs/official-so3-workspace-v1');diagnostics=[]
    for path in sorted(workspace.glob('*/*/seed-*/results.json')):
        data=read(path);assert data['complete'] and data['manifest']['motion_domain']=='workspace'
        assert data['manifest']['contract']==cfg['contract']
        for r in data['rows']:diagnostics.append(dict(r,method=data['manifest']['method'],source=str(path)))
    if diagnostics:
        save(out/'unrestricted_SO3_diagnostics.json',[{k:v for k,v in r.items() if k not in bulky} for r in diagnostics])
        fig=plt.figure(figsize=(17,9))
        for j,method in enumerate(METHODS):
            row=next(r for r in diagnostics if r['method']==method and r['task']==0)
            if not row.get('spans'):continue
            path=evaluate_spans(row['spans'],61);ax=fig.add_subplot(2,4,j+1,projection='3d')
            ax.plot(path[:,0],path[:,1],path[:,2],c=COLORS[j])
            for q in path[::max(1,len(path)//14)]:wire(ax,q[:3],body.shape(q),'darkorange',.9)
            ax.set_box_aspect(np.maximum(np.ptp(path[:,:3],axis=0),.2));ax.set_title(f'{method}\nvalid={row["success"]}',fontsize=10)
            for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:axis.set_major_locator(MaxNLocator(3))
            ax=fig.add_subplot(2,4,j+5);rpy=np.rad2deg(Rotation.from_quat(path[:,3:]).as_euler('xyz'))
            for k,name in enumerate(['roll','pitch','yaw']):ax.plot(np.linspace(0,1,len(path)),rpy[:,k],label=name)
            ax.set(xlabel='Normalized physical time',ylabel='Euler angles (display only), deg');ax.legend(fontsize=8)
        fig.suptitle('Additional unrestricted SO(3) execution: real office0 map, nonzero three-axis endpoint attitudes\nSeparate diagnostic, NOT mixed into ground regression. Optimizer uses Exp(rotvec), not Euler angles.')
        fig.tight_layout(rect=[0,0,1,.93]);fig.savefig(out/'unrestricted_SO3.png',dpi=130);plt.close(fig);pages.append(out/'unrestricted_SO3.png')
    images=[Image.open(p).convert('RGB') for p in pages]
    images[0].save(out/'official_SO3_full_pipeline.pdf',save_all=True,append_images=images[1:],resolution=105,quality=82)
    body='''# 官方 FOCI / Splat 完整 SO(3) 迁移：已完成回归

输入、初始化、碰撞/走廊、样条优化、连续验收、时间化姿态与角速度输出均已迁移；不是独立 RRT 后处理包装。

**这是官方开源代码的 SO(3) 扩展，不是原论文未经修改的基线，也不是原论文数据集成绩。** 原 main/master 与旧报告保留。地面主回归允许 yaw 和至多 15° 的倾斜；核心及测试支持无倾斜上限的三轴姿态和原地旋转。单椭球不等于全关节机器狗。

## 全部结果

3 开发场景 × 8 固定任务 × 3 seeds × 4 方法 = 288 请求，全部纳入，包括失败。路径长度只对成功任务统计，比较收益优先使用 paired.json 的共同成功子集。三场景 bootstrap CI 不代表充分泛化验证。

'''+table(metrics)+'''

## 文件

- [完整 PDF：技术路线、指标、逐任务 RGB 与 3D 椭球轨迹](official_SO3_full_pipeline.pdf)
- [逐场景完整指标](scene_wise.json)、[宏平均/std/scene bootstrap CI](aggregate.json)、[同任务自由域增益](paired.json)
- [全部请求与失败状态](all_tasks.json)、[源文件/输入/软件环境追溯](manifest.json)
- [无倾斜上限的额外三轴姿态诊断](unrestricted_SO3_diagnostics.json)、[姿态曲线图](unrestricted_SO3.png)；与地面主回归分列。
- [全部 seed-0 任务图集](visual_gallery/README.md)：原始 RGB、原始场景、occupied/free 椭球、四方法路径、实际姿态椭球；不隐藏失败。
- 数学与源码入口：`docs/94_官方FOCI与Splat完整SO3迁移.md`；补丁 `patches/FOCI` 与 `patches/Splat-Nav`。

## 边界与计时

FOCI 仍使用官方软卷积目标；没有达到独立碰撞验收的轨迹不能执行。自由椭球仅在经过 occupied 裁剪认证后产生硬约束/走廊；没有覆盖时保留原优化核心。

FOCI 的 Warp 核使用显式 GPU UUID，其余计算主要在 CPU。查询时间包含初始化、构造、优化及内部连续验收；地图构建和独立最终验收时间另外报告。未采集本次 peak VRAM，不能用分配的模型字节替代。RSS 是进程高水位。并发基准是开发回归，不是隔离实时性能测试。

GPU 使用前检查负载。所有配置冻结，不根据本表改阈值。`manifest.json` 可追溯到每次请求所在 `/runs` 原文件，原始控制点与全轨迹不进 Git。

## 复现

```bash
PYTHONPATH=src python scripts/run-official-so3-navigation.py --batch --gpu 0 --root /runs/official-so3-full-v1
PYTHONPATH=src python scripts/report-official-so3-navigation.py
```

无地面倾斜限制的接口：在对应 planner 环境运行 worker，传 `--motion-domain workspace --start-rotvec 0.1 0.2 0.3 --goal-rotvec 0.5 -0.3 0.7`。该改变是另一任务条件，不能混入本表。
'''
    (out/'README.md').write_text(body)
    conclusions=['# 结论：迁移完成不等于普遍性能提升','',
        '本次完成的是官方规划核心的 SO(3) 工程迁移与完整开发回归。未修改 occupied/free 建图或语义检索；未通过放松 2σ 占据支撑、机器人尺寸、任务端点或验收阈值来提升成绩。','',
        '## 自由域的实际作用','']
    for pair in paired:
        conclusions.append(f"- {pair['scene']} / {pair['ours']} 相对 {pair['base']}：新增成功 {pair['gained']}，丢失成功 {pair['lost']}，共同成功 {pair['common_successes']}；全部任务查询时间差 {pair['query_delta_all_s']:+.3f} s。")
    conclusions+=['','Splat 在本批真实地图中若 free_corridors=0，表示整段旋转包络未被单个认证自由域覆盖，并非没有读取 free Gaussian。此时 free 查询仍可能影响 A* 的耗时与预算退出，不能当成已验证的走廊收益。其自由走廊约束分支有独立端到端单元测试（明确断言激活），但不能用单元测试替代真实场景增益。',
        '', 'FOCI 的 free_hulls 统计的是真正加入 IPOPT 的连续支撑约束段；在其余段仍为官方软卷积目标，不保证一定不穿过占据支撑，必须经过连续验收。',
        '', '## 失败分析','']
    for m in metrics:
        if m['failures']:conclusions.append(f"- {m['scene']} / {m['method']}: `{json.dumps(m['failures'],ensure_ascii=False)}`")
    conclusions+=['',
        'A* 超时是共同姿态初始化器的预算失败，不能归因于后端 IPOPT/Clarabel；free 认证查询有开销，有限墙钟预算下可能使同一搜索更早超时。',
        'reference_surface_intersection 表示实际身体与原始网格相交：地图与真实表面差异，不能放宽验收冒充安全。native_midpoint_overlap 表示实际样条与地图支撑碰撞或数值接触未获安全证明。',
        'domain_midpoint_invalid 在地面任务中包括观测支撑、倾斜、身高、工作空间；本版优化器约束身高、姿态和工作空间，复杂非凸观测足迹支撑由初始化和连续验收把关，因此优化偏离可支撑区域仍可能被拒绝。不能把它称为足端动力学保证。',
        'constraint_residual_gt_1e-5 即使安全也不计成功；IPOPT acceptable 状态不一定满足本实验更严格的残差验收。保留原始残差供复核，没有放松阈值。',
        '', '## 仍不能宣称的内容','',
        '- 不能宣称在原论文评测协议或全部官方场景上全面超越原论文；这是三个开发场景、共同单椭球与地图条件下的扩展测试。',
        '- 不能宣称所有方法已实时；查询、构造、优化、最终验收分别计时，且开发回归有并发负载。',
        '- 没有实现多关节机器狗、步态控制或倾斜复杂地形接触动力学。',
        '- 自由域覆盖不足和 FOCI 局部优化失败仍是性能改进方向，不是可以隐去的失败。',
        '', '复现、完整指标和可视化见 README；所有请求留在 all_tasks.json，没有只保留成功案例。']
    (out/'CONCLUSIONS.md').write_text('\n'.join(conclusions)+'\n')
    (gallery/'README.md').write_text('# 原始场景与实际 SO(3) 样条\n\n每张图含原 RGB（有数据时）、地图表征、四方案俯视路径与三维姿态。失败也展示；红色路径不能用于执行。椭球只在显示上抽样，规划使用完整地图。\n\n'+'\n'.join(f'![{f}]({f})\n' for f in files))
    print(table(metrics));print(json.dumps(aggregate,indent=2));print('PDF',out/'official_SO3_full_pipeline.pdf')


if __name__=='__main__':main()
