#!/usr/bin/env python3
"""Fail-closed 30-scene graded report, old narrow results, all six methods."""
import argparse,csv,html,importlib.util,json,platform,subprocess,sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from gmmapro.navigation.ompl_common import save,sha

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('narrowreport',ROOT/'scripts/report-narrow-navigation.py')
report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)
METHODS=['rrt_connect','splat_so3','slice_rrt','free_slice_rrt','free_witness_splat','witness_splat_no_free']
LABELS=report.LABELS;COLORS=report.COLORS
read=lambda p:json.loads(Path(p).read_text())
mean=report.mean


def grouping(scene):
    if scene.startswith('easy_'):return 'easy'
    if scene.startswith('medium_'):return 'medium'
    return 'hard'


def metrics(rows):
    result=report.stats(rows)
    result['query_success_mean_s']=mean([r['query_s'] for r in rows if r['success']])
    result['success_within_s']={str(t):sum(r['success'] and r['query_s']<=t for r in rows)/len(rows) for t in [.1,.5,1,2,5,10,15,30,60]}
    return result


def paired(rows,base,candidate):
    b={(r['scene'],r['seed'],r['task']):r for r in rows if r['method']==base}
    c={(r['scene'],r['seed'],r['task']):r for r in rows if r['method']==candidate};assert b.keys()==c.keys()
    items=[]
    for key,x in b.items():
        y=c[key];both=x['success'] and y['success']
        items.append(dict(scene=key[0],seed=key[1],task=key[2],success_delta=int(y['success'])-int(x['success']),both_success=both,
                          length_delta_m=y['length']-x['length'] if both else None,time_delta_s=y['query_s']-x['query_s']))
    return dict(baseline=base,candidate=candidate,requests=len(items),gains=sum(x['success_delta']>0 for x in items),losses=sum(x['success_delta']<0 for x in items),
        joint_success=sum(x['both_success'] for x in items),joint_length_delta_m=mean([x['length_delta_m'] for x in items]),
        joint_time_delta_s=mean([x['time_delta_s'] for x in items if x['both_success']]),
        scene_success_delta=report.interval([mean([x['success_delta'] for x in items if x['scene']==s]) for s in sorted({x['scene'] for x in items})]),rows=items)


def gallery_job(job):
    class NullPDF:
        def savefig(self,*a,**k):pass
    report.gallery(*job,NullPDF())
    return job[0]


def bottleneck_picture(source,diagnostic,out,pdf):
    """Original geometry vs actual overlapping map support, no score selection."""
    from gmmapro.navigation.se3_body import EllipsoidBody
    tri=np.load(source/'mesh.npz')['triangles'];packet=read(source/'tasks.json');body=EllipsoidBody(packet['body_axes'])
    witness=np.array(read(source/'reference_audit.json')['rows'][0]['reference_witness']);failure=diagnostic['first_task_rejections'][0]
    mid=np.array(failure['midpoint']);occ=np.load(source/'occupied_geometry.npz');lookup={int(v):i for i,v in enumerate(occ['component_ids'])}
    fig,axes=plt.subplots(1,3,figsize=(19,6),subplot_kw={'projection':'3d'})
    for ax in axes:
        report.original(ax,tri,alpha=.15);ax.plot(*witness[:,:3].T,'g--',lw=1.3);ax.scatter(*witness[0,:3],c='green');ax.scatter(*witness[-1,:3],c='purple',marker='*')
    axes[0].set_title('Original metric geometry + reference witness\nDiagnostic ONLY; never supplied to planner',fontsize=10)
    low=np.array(packet['bounds']['lo']);high=np.array(packet['bounds']['hi'])
    axes[0].set_xlim(low[0],high[0]);axes[0].set_ylim(low[1],high[1]);axes[0].set_zlim(low[2],high[2]);axes[0].set_box_aspect(high-low)
    for ax in axes[1:]:
        for overlap in failure['midpoint_actual_overlap']:
            i=lookup[overlap['component_id']];report.draw.wire(ax,occ['means'][i],diagnostic.get('occupied_sigma',2.)**2*occ['covariances'][i],'red',.65)
        report.draw.wire(ax,mid[:3],body.shape(mid),'darkorange',1.)
        for k,setter in enumerate([ax.set_xlim,ax.set_ylim,ax.set_zlim]):setter(mid[k]-1.1,mid[k]+1.1)
        ax.set_box_aspect([1,1,1])
    axes[1].set_title(f'Occupied {diagnostic.get("occupied_sigma",2.):g}-sigma support overlapping body\nRed = map obstacle; orange = rotating body',fontsize=10)
    axes[2].view_init(8,5);axes[2].set_title('Same bottleneck from second viewpoint\nA rejected witness does not prove no map path',fontsize=10)
    fig.suptitle(source.name+' | first pre-registered task, first rejected segment | not a planner trajectory')
    fig.tight_layout();target=out/'visual_gallery'/f'{source.name}_map_diagnostic.jpg';fig.savefig(target,dpi=120);pdf.savefig(fig,dpi=85);plt.close(fig)
    return target.name


def design_gallery(root,out):
    """Input-only catalog: no planner results are required or invented."""
    catalog=read(root/'scene_catalog.json');fig=plt.figure(figsize=(24,17))
    for i,spec in enumerate(catalog):
        source=root/'inputs'/spec['scene'];packet=read(source/'tasks.json');tri=np.load(source/'mesh.npz')['triangles']
        hi=np.array(packet['bounds']['hi']);tri=tri[~np.all(np.isclose(tri[:,:,2],hi[2]),axis=1)]
        ax=fig.add_subplot(5,6,i+1,projection='3d');report.original(ax,tri,alpha=.28)
        ax.set_xlim(0,hi[0]);ax.set_ylim(0,hi[1]);ax.set_zlim(0,hi[2]);ax.set_box_aspect(hi.copy())
        a,b=packet['tasks'][0]['start'],packet['tasks'][0]['goal'];ax.scatter(*a[:3],c='green',s=16);ax.scatter(*b[:3],c='purple',marker='*',s=22)
        ax.set_title(spec['scene'].replace('_',' '),fontsize=8);ax.tick_params(labelsize=5)
    fig.suptitle('30 pre-registered metric layouts | 10 easy / 10 medium / 10 hard\nOriginal geometry, not Gaussian map or planner trajectories. Green start / purple goal: task 0.',fontsize=15)
    fig.tight_layout(rect=[0,0,1,.96]);fig.savefig(out/'scenario_catalog.jpg',dpi=140);plt.close(fig)
    fig=plt.figure(figsize=(20,13))
    for i,spec in enumerate(catalog[-3:]):
        source=root/'inputs'/spec['scene'];packet=read(source/'tasks.json');meta=read(source/'geometry.json');tri=np.load(source/'mesh.npz')['triangles']
        hi=np.array(packet['bounds']['hi']);tri=tri[~np.all(np.isclose(tri[:,:,2],hi[2]),axis=1)]
        for j,view in enumerate([(30,-65),(5,-90)]):
            ax=fig.add_subplot(2,3,j*3+i+1,projection='3d');report.original(ax,tri,alpha=.18)
            # Highlight physical treads, NOT a hand-placed free ellipsoid.
            from gmmapro.navigation.narrow_benchmark import box_triangles
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
            for p in meta['parts']:
                if p['role'] in ['stair_tread','landing']:ax.add_collection3d(Poly3DCollection(box_triangles(p['center'],p['size']),facecolors='#b28558',edgecolors='#664422',alpha=.6,linewidths=.2))
            witness=np.array(read(source/'reference_audit.json')['rows'][0]['reference_witness']);ax.plot(*witness[:,:3].T,'g--',lw=1.7)
            ax.set_xlim(0,hi[0]);ax.set_ylim(0,hi[1]);ax.set_zlim(0,hi[2]);ax.set_box_aspect(hi.copy());ax.view_init(*view)
            ax.set_title(spec['scene']+'\nPhysical feasible witness, never planner input',fontsize=10)
    fig.suptitle('Two storeys | 2.56 m rise | 0.16 m riser / 0.40 m tread | shared nominal support constraint\nGreen dashed line is a construction audit, NOT a planner result or validated quadruped gait.',fontsize=14)
    fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(out/'two_storey_catalog.jpg',dpi=140);plt.close(fig)


def summary_table(rows):
    out=['|场景/难度|方法|成功/请求|成功率|长度 m†|绕行比†|耗时均值/P50/P95 s|成功耗时 s†|',
         '|---|---|---:|---:|---:|---:|---|---:|']
    for r in rows:
        out.append(f'|{r.get("scene",r.get("group"))}|{r["method"]}|{r["successes"]}/{r["requests"]}|{r["success_rate"]:.1%}|{report.fmt(r["length_success_mean"])}|{report.fmt(r["detour_success_mean"])}|{r["query_mean_s"]:.3f}/{r["query_p50_s"]:.3f}/{r["query_p95_s"]:.3f}|{report.fmt(r["query_success_mean_s"])}|')
    return '\n'.join(out)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/navigation-graded-v1'));p.add_argument('--out',type=Path,default=ROOT/'reports/latest/navigation_graded_20261028');p.add_argument('--metrics-only',action='store_true');a=p.parse_args()
    root=a.root;out=a.out;out.mkdir(parents=True,exist_ok=True);(out/'visual_gallery').mkdir(exist_ok=True)
    resolved=read(root/'full/resolved.json');control=read(root/'control/resolved.json');report.verify_control_contract(resolved,control)
    assert read(root/'prepare_complete.json')['failed']==[] and read(root/'full/complete.json')['failed']==[] and read(root/'control/complete.json')['failed']==[]
    cfg=resolved['config'];sigma=cfg.get('occupied_sigma',2.);sigma_audit={}
    if sigma!=2.:
        sa=read(root/'sigma_feasibility.json');assert sa['occupied_sigma']==sigma
        sigma_audit={r['scene']:r for r in sa['rows']};assert len(sigma_audit)==30
    assert len(cfg['scenes'])==30 and cfg['seeds']==[0,1,2]
    assert cfg['seed_seconds']==15 and cfg['wall_seconds']==60
    assert cfg['methods']==METHODS[:5]
    rows=[];sources=[];packets={};maps=[];scene_stats=[]
    for scene in cfg['scenes']:
        source=root/'inputs'/scene;packet=read(source/'tasks.json');meta=read(source/'manifest.json');audit=read(source/'reference_audit.json');packet['occupied_sigma']=sigma;packets[scene]=packet
        if sigma_audit:
            entry=sigma_audit[scene];assert entry['map_sha256']==sha(source/'occupied_geometry.npz')
            meta['native_valid_endpoint_tasks']=entry['native_endpoint_count'];meta['native_valid_witness_tasks']=entry['native_witness_count']
        assert packet['expected']==10 and len(packet['tasks'])==10 and meta['units']=='metres'
        assert all(r['reference_feasible'] for r in audit['rows'])
        maps.append(dict(scene=scene,difficulty=grouping(scene),stair_kind=meta['spec'].get('stair_kind'),components=meta['components'],
            map_bytes=(source/'map.gmmap').stat().st_size,planner_npz_bytes=sum((source/f'{k}_geometry.npz').stat().st_size for k in ['occupied','free']),
            build_s=meta['build_s'],native_valid_endpoint_tasks=meta['native_valid_endpoint_tasks'],native_valid_witness_tasks=meta['native_valid_witness_tasks'],
            physical_feasible_tasks=10,reference_straight_tasks=sum(t['reference_straight'] for t in packet['tasks']),
            mean_endpoint_distance_m=mean([np.linalg.norm(np.array(t['goal'])[:3]-t['start'][:3]) for t in packet['tasks']]),
            source=str(source),manifest_sha256=sha(source/'manifest.json'),reference_audit_sha256=sha(source/'reference_audit.json')))
        for method in METHODS:
            group=[];is_control=method=='witness_splat_no_free';logical=control if is_control else resolved
            for seed in cfg['seeds']:
                path=root/('control' if is_control else 'full')/scene/('free_witness_splat' if is_control else method)/f'seed-{seed}'/'results.json';d=read(path);mf=d['manifest']
                assert d['complete'] and mf['contract']==logical['contract'] and mf['config']==logical['config']
                assert len(d['rows'])==10 and mf['GPU_visible']==''
                for f,h in mf['input_hashes'].items():assert sha(source/f)==h
                sources.append(dict(path=str(path),sha256=sha(path)))
                previous=0
                for r,t in zip(d['rows'],packet['tasks']):
                    assert r['task']==t['task'] and r['start']==t['start'] and r['goal']==t['goal']
                    r.update(scene=scene,method=method,seed=seed,cohort=grouping(scene),build_s=mf['build_s'],worker_requests=10,
                        peak_rss_bytes=d['peak_rss_bytes'],atlas_bytes=(d.get('atlas') or {}).get('bytes',0),atlas_cells=(d.get('atlas') or {}).get('cells',0),reused=False)
                    if method=='free_slice_rrt':
                        cumulative=r.get('free_hits',0);r['free_hits']=cumulative-previous;assert r['free_hits']>=0;previous=cumulative
                    elif method=='free_witness_splat':r['free_hits']=None
                    if method.startswith('free_'):r['collision_calls']=None
                    if is_control:assert d['atlas'] is None and r.get('free_corridors',0)==0 and r.get('free_hits',0)==0
                    r.setdefault('angle_error',None);r['failure_stage']=report.reason(r);group.append(r)
            scene_stats.append(dict(scene=scene,method=method,cohort=grouping(scene),**metrics(group)));rows+=group
    assert len(rows)==5400 and len(sources)==540 and len({(r['scene'],r['method'],r['seed'],r['task']) for r in rows})==5400
    groups={k:[r for r in rows if grouping(r['scene'])==k] for k in ['easy','medium','hard']}
    groups.update(hard_narrow=[r for r in rows if r['scene'].startswith('hard') and 'two_storey' not in r['scene']],hard_stairs=[r for r in rows if 'two_storey' in r['scene']])
    aggregate=[];pairs=[]
    for k,group in groups.items():
        for m in METHODS:
            subset=[r for r in group if r['method']==m];names={r['scene'] for r in subset};scene_rows=[s for s in scene_stats if s['method']==m and s['scene'] in names]
            aggregate.append(dict(group=k,method=m,**metrics(subset),scene_macro={field:report.interval([s[field] for s in scene_rows]) for field in ['success_rate','query_mean_s','length_success_mean','detour_success_mean']}))
        for b,c in [('splat_so3','witness_splat_no_free'),('witness_splat_no_free','free_witness_splat'),('slice_rrt','free_slice_rrt'),('rrt_connect','free_slice_rrt')]:
            pairs.append(dict(group=k,**paired(group,b,c)))
    slim=[{k:v for k,v in r.items() if k not in ['poses','spans','polytopes','initial_route']} for r in rows]
    for name,value in [('scene_wise',scene_stats),('aggregate',aggregate),('paired',pairs),('maps',maps),('per_query',slim),('failures',[r for r in slim if not r['success']]),('input_audit',read(root/'input_audit.json'))]:save(out/f'{name}.json',value)
    if (root/'map_support_diagnostics.json').exists():save(out/'map_support_diagnostics.json',read(root/'map_support_diagnostics.json'))
    save(out/'manifest.json',dict(resolved=resolved,control_resolved=control,sources=sources,report_hashes={str(f):sha(f) for f in [Path(__file__),ROOT/'scripts/report-narrow-navigation.py']},scene_catalog=read(root/'scene_catalog.json'),expected_workers=540,expected_queries=5400))
    with (out/'scene_wise.csv').open('w') as f:
        fields=[k for k,v in scene_stats[0].items() if not isinstance(v,(dict,list))];writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows({k:s[k] for k in fields} for s in scene_stats)
    (out/'scene_metrics.md').write_text('# 30场景完整逐方法指标\n\n'+summary_table(scene_stats)+'\n\n† 各自成功集统计，存在幸存者偏差；配对比较见 paired.json。\n')
    old=root.parent/'navigation-narrow-v1'
    old_report=ROOT/'reports/latest/navigation_narrow_complete_20261027';old_rows=read(old_report/'scene_wise.json');old_queries=read(old_report/'per_query.json')
    old_narrow=[r for r in old_rows if r['cohort'] in ['development','new_narrow_holdout']]
    save(out/'previous_narrow_scene_wise.json',old_narrow)
    (out/'previous_narrow_metrics.md').write_text('# 上一轮新增窄通道；独立历史协议，不混入新30场景\n\n'+report.markdown(old_narrow)+'\n')
    old_counts=[]
    for m in METHODS:
        q=[r for r in old_queries if r['method']==m and r['cohort']=='new_narrow_holdout']
        old_counts.append(dict(method=m,requests=len(q),failures=dict(Counter(r['failure_stage'] for r in q if not r['success']))))
    save(out/'previous_failure_stages.json',old_counts)
    links=['# 三档场景可视化','', '原几何是合成渲染，不是照片；固定task0详情不按成功挑选。红色路径未通过验收，不能执行。','']
    for s in cfg['scenes']:links += [f'## {s}','',f'![{s}]({s}.jpg)','']
    (out/'visual_gallery/README.md').write_text('\n'.join(links))
    (out/'visual_gallery/index.html').write_text('<meta charset="utf-8"><title>Graded native GMMap navigation</title>'+''.join(f'<h2>{html.escape(s)}</h2><img loading="lazy" style="width:100%" src="{s}.jpg">' for s in cfg['scenes']))
    note='''# 三档窄通道与双层楼：统一 GMMap / SO(3) 评测

30 个米制自建场景，简单/中等/困难各10；每场景10对物理可行起终点，seeds 0/1/2，6种方法，共5400请求。困难档含3个双层楼（单楼梯/折返楼梯/双楼梯），另列子组。不冒称官方30场景，也不根据跑分重新定义难度。

支撑约束在三个楼梯场景对全部方法相同：禁止悬空直达二楼；这是名义几何支撑，不是机器狗足端接触和步态。其余27场景为自由SO(3)几何规划。

- [完整 PDF](navigation_graded_report.pdf)、[逐场景表](scene_metrics.md)、[CSV](scene_wise.csv)
- [可视化图集](visual_gallery/README.md)、[浏览器图集](visual_gallery/index.html)
- [配对结果与置信区间](paired.json)、[全部失败](failures.json)、[地图和输入质量](maps.json)
- [参考可行路径被native支撑拒绝的组件诊断](map_support_diagnostics.json)
- [上一轮13个新增窄通道详细表](previous_narrow_metrics.md)、[上一轮失败阶段](previous_failure_stages.json)
- [冻结技术协议](../../../docs/97_三档窄通道三十场景冻结评测.md)

## 指标口径

成功=求解成功+真实样条/路径通过native连续验收+独立原网格连续验收+端点/姿态与约束误差合格。全部尝试均计入分母。
query时间含失败，不含地图/atlas/求解器加载及独立验收；这些分别在JSON中报告。长度为米；†各自成功集统计有选择偏差，不能仅凭更短就说更好。paired.json提供共同成功任务的长度/时间差。scene_macro提供场景std与10000次bootstrap 95% CI；3次seed不是独立新场景。
初始化预算15s，总查询60s；所有方法CPU单线程，共享服务器并发24 workers，非独占硬件微基准。时间曲线统计“该时限内通过全部验收的比例”。
RRT为折线+SLERP，Splat为C3曲线并含导数约束，二者控制品质不等价。本表Splat为项目SO(3)迁移，不是原论文未经修改的球体+Dijkstra+QP。

## 三档结果与困难子组

'''
    note+=f'所有方法统一 occupied {sigma:g}σ；仅改变碰撞支撑轮廓，native 地图和任务不变。独立原网格验收仍启用。2σ与1σ是分列的协议敏感性实验，不合并成功率。\n\n'
    note+=summary_table(aggregate)+'\n\n## 输入审计与解释\n\n'
    for k,group in groups.items():
        names={r['scene'] for r in group};mm=[m for m in maps if m['scene'] in names]
        note+=f'- {k}：物理可行端点对 {sum(m["physical_feasible_tasks"] for m in mm)}；native有效端点对 {sum(m["native_valid_endpoint_tasks"] for m in mm)}；构造参考路径同时通过native {sum(m["native_valid_witness_tasks"] for m in mm)}。\n'
    note+='\n参考路径在native中不通过不等于证明地图无解，但说明几何表示/支持保守性参与了难度。禁止删除此类任务或拿GT参考路径给规划器。自由原子只是提案，安全证书仍须经过occupied裁剪。\n\n'
    note+='场景来自已知合成网格；160个深度视角为离线生成的传感器观测，按帧调用native在线积分，不代表实际机器人连续探索轨迹。规划器不接收这些GT参考路径。\n\n'
    note+='|组|原几何中直达可行/任务数|解释|\n|---|---:|---|\n'
    for k,group in groups.items():
        names={r['scene'] for r in group};mm=[m for m in maps if m['scene'] in names]
        note+=f'|{k}|{sum(m["reference_straight_tasks"] for m in mm)}/{10*len(mm)}|直达比例高时主要测试直接连接检查，不能证明复杂搜索更强|\n'
    note+='## 本轮逐方法失败阶段\n\n|组|方法|失败原因及次数|\n|---|---|---|\n'
    for r in aggregate:
        note+=f'|{r["group"]}|{r["method"]}|'+html.escape(str(r['failures']))+'|\n'
    note+='## 为什么旧 Splat 较差、区间初始化更好\n\n旧12窄通道中 Splat 139次失败有138次为pose A*预算耗尽，首先是项目姿态格搜索瓶颈。换成区间引导RRT后，更多任务找到可行种子，但仍有46次曲线优化不可行；因此初始化与平滑可行性必须分开。不是证明官方Splat论文失败。原论文球体/三维Dijkstra/位置QP与本次任意姿态椭球/姿态格A*/旋转SCP不同；论文主要按GSplat几何验收，本次另验原始mesh。见[原论文VI-A3](https://arxiv.org/html/2403.02751v3#S6.SS1.SSS3)和[官方代码](https://github.com/chengine/splatnav)。\n\n'
    note+='本轮只改输入构建和三楼梯的共享支撑任务约束，没有按测试结果调规划器。完整失败类型、配对效果与CI见JSON；不保证新难度标签对应所有算法单调下降。\n'
    (out/'README.md').write_text(note)
    if a.metrics_only:return
    design_gallery(root,out)
    jobs=[(s,packets[s],[r for r in rows if r['scene']==s],METHODS,root/'inputs'/s,out) for s in cfg['scenes']]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for f in as_completed([pool.submit(gallery_job,j) for j in jobs]):print('rendered',f.result(),flush=True)
    diagnostics=[]
    with PdfPages(out/'navigation_graded_report.pdf') as pdf:
        fig=plt.figure(figsize=(17,11));ax=fig.add_axes([.06,.07,.88,.84]);ax.axis('off')
        ax.text(0,1,'Native GMMap: 30 graded scenes / 6 methods / 3 seeds',fontsize=20,va='top')
        ax.text(0,.89,f'10 easy + 10 medium + 10 hard | 10 endpoint pairs per scene | 5400 requests\n\nThree hard cases: two-storey single / switchback / dual stairs.\nNominal center support above treads/floors is enforced for ALL methods.\nNot articulated quadruped gait, foot placement or contact-dynamics validation.\n\nAll 300 pairs have a constructive ORIGINAL-GEOMETRY feasible path.\nThat witness is NEVER given to planners; native-map rejection is retained.\nSame native depth integration, occupied {sigma:g}-sigma and free 3-sigma proposals.\n\n15 s initialization; 60 s query wall cap; CPU 1 thread; 24 shared-host workers.\nRRT: piecewise SLERP. Splat: project SO(3) migration and C3 curves.\nNot the unmodified Splat-Nav paper reproduction. No new planner tuning.\n\nLength: metres, success-only means are selection-biased.\nPaired common-success differences / scene bootstrap CI accompany tables.\nAll failures, raw solver output hashes and environment records are retained.',fontsize=13,va='top',linespacing=1.7);pdf.savefig(fig);plt.close(fig)
        for name in ['scenario_catalog.jpg','two_storey_catalog.jpg']:
            fig=plt.figure(figsize=(24,17));ax=fig.add_axes([0,0,1,1]);ax.imshow(Image.open(out/name));ax.axis('off');pdf.savefig(fig,dpi=95);plt.close(fig)
        for k,group in groups.items():
            fig,axes=plt.subplots(1,3,figsize=(19,6));rr=[r for r in aggregate if r['group']==k]
            for ax,field,title in zip(axes,['success_rate','query_mean_s','length_success_mean'],['Success (all requests)','Query mean, incl failures (s)','Length: own success set (m)']):
                values=[r[field] for r in rr];ax.barh(LABELS,[v or 0 for v in values],color=COLORS)
                for i,v in enumerate(values):ax.text((v or 0),i,' NA' if v is None else f' {v:.3f}',va='center',fontsize=9)
                ax.set_title(title);ax.tick_params(labelsize=8)
            fig.suptitle(k);fig.tight_layout();fig.savefig(out/f'{k}_summary.png',dpi=130);pdf.savefig(fig);plt.close(fig)
            fig,ax=plt.subplots(figsize=(12,6))
            for i,r in enumerate(rr):
                curve=r['success_within_s'];ax.step([float(t) for t in curve],list(curve.values()),where='post',label=LABELS[i],c=COLORS[i])
            ax.set_xscale('log');ax.set_ylim(0,1.02);ax.set_xlabel('Query budget (s)');ax.set_ylabel('Accepted requests / all requests');ax.set_title(k+' | time-to-valid-solution');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/f'{k}_speed_success.png',dpi=130);pdf.savefig(fig);plt.close(fig)
        for start in range(0,len(scene_stats),20):
            part=scene_stats[start:start+20];fig=plt.figure(figsize=(21,11));ax=fig.add_axes([.02,.06,.96,.87]);ax.axis('off')
            cells=[[r['scene'],r['method'],f'{r["successes"]}/{r["requests"]}',f'{r["success_rate"]:.1%}',report.fmt(r['length_success_mean']),f'{r["query_mean_s"]:.2f}/{r["query_p50_s"]:.2f}/{r["query_p95_s"]:.2f}',report.fmt(r['query_success_mean_s']),report.fmt(r['detour_success_mean'])] for r in part]
            table=ax.table(cellText=cells,colLabels=['Scene','Method','Success','Rate','Length* m','Query mean/P50/P95 s','Success time* s','Detour*'],loc='center',cellLoc='center',colWidths=[.22,.22,.07,.07,.08,.15,.11,.08]);table.auto_set_font_size(False);table.set_fontsize(8);table.scale(1,1.7)
            fig.suptitle('Complete scene-wise results | * own successful subset, see paired JSON');pdf.savefig(fig);plt.close(fig)
        for start in range(0,len(aggregate),15):
            fig=plt.figure(figsize=(19,10));ax=fig.add_axes([.03,.08,.94,.84]);ax.axis('off');cells=[]
            for r in aggregate[start:start+15]:
                uncertainty=r['scene_macro']['success_rate'];ci=uncertainty['scene_bootstrap95']
                cells.append([r['group'],r['method'],report.fmt(uncertainty['mean']),report.fmt(uncertainty['std']),str([round(x,4) for x in ci]),uncertainty['n']])
            t=ax.table(cellText=cells,colLabels=['Group','Method','Macro success','Scene std','Scene bootstrap 95% CI','Scenes'],loc='center',cellLoc='center');t.auto_set_font_size(False);t.set_fontsize(10);t.scale(1,2)
            fig.suptitle('Uncertainty: resample scenes, not repeated requests');pdf.savefig(fig);plt.close(fig)
        for s in cfg['scenes']:
            fig=plt.figure(figsize=(27,14));ax=fig.add_axes([0,0,1,1]);ax.imshow(Image.open(out/'visual_gallery'/f'{s}.jpg'));ax.axis('off');pdf.savefig(fig,dpi=75);plt.close(fig)
        if (root/'map_support_diagnostics.json').exists():
            for d in read(root/'map_support_diagnostics.json')['rows']:
                if d['first_task_rejections']:diagnostics.append(bottleneck_picture(root/'inputs'/d['scene'],d,out,pdf))
    if diagnostics:
        with (out/'visual_gallery/README.md').open('a') as f:
            f.write('\n\n## 地图瓶颈诊断（参考路径不传给规划器）\n\n'+'\n\n'.join(f'![{s}]({s})' for s in diagnostics)+'\n')
        with (out/'visual_gallery/index.html').open('a') as f:
            f.write('<h1>Map-support diagnostics, not planner trajectories</h1>'+''.join(f'<h2>{html.escape(s)}</h2><img loading="lazy" style="width:100%" src="{s}">' for s in diagnostics))
    save(out/'complete.json',dict(workers=540,queries=5400,scenes=30,methods=6,seeds=[0,1,2],pictures=30+len(diagnostics),
        failures=sum(not r['success'] for r in rows),pdf_sha256=sha(out/'navigation_graded_report.pdf'),raw_root=str(root)))
    print('VALIDATED: 30 scenes, 6 methods, 3 seeds, 540 workers, 5400 requests; no omitted failures',flush=True)


if __name__=='__main__':main()
