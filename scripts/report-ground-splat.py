#!/usr/bin/env python3
"""Ground scene/method comparisons with native geometry and original assets."""
import argparse,csv,json,runpy,sys,html,subprocess,importlib.metadata,platform
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Circle,Ellipse
from gmmapro.navigation.ompl_common import save,sha

REPO=Path(__file__).resolve().parents[1]
prior=runpy.run_path(str(REPO/'scripts/report-sphere023-navigation.py'))
PdfPages=prior['PdfPages'];interval=prior['interval'];mean=prior['mean'];fmt=prior['fmt'];asset=prior['asset'];view=prior['view'];draw=prior['draw']
LABELS={'splat_ground':'Official Splat + ground','splat_ground_free':'Official Splat + native free',
        'splat_ground_free_corridor':'Splat + free corridors only','ground_rrt':'Python ground RRT-Connect'}
COLORS=['#7851a9','#138a5b','#db8a18','#277ab0']
read=lambda p:json.loads(Path(p).read_text())

def stats(rows):
    good=[r for r in rows if r['success']];times=[r['query_s'] for r in rows if r.get('query_s') is not None]
    return dict(requests=len(rows),successes=len(good),success_rate=len(good)/len(rows),model_successes=sum(r['model_success'] for r in rows),
        length_success_mean_m=mean([r['path_length_m'] for r in good]),detour_success_mean=mean([r['path_length_m']/r['straight_distance_m'] for r in good]),
        query_mean_s=mean(times),query_p50_s=float(np.percentile(times,50)) if times else None,query_p95_s=float(np.percentile(times,95)) if times else None,
        success_query_mean_s=mean([r['query_s'] for r in good]),validation_mean_s=mean([r.get('validation_s') for r in rows]),
        max_ground_height_error_m=max([r.get('max_height_error_m') or 0. for r in rows]),
        max_accepted_ground_height_error_m=max([r.get('max_height_error_m') or 0. for r in good],default=0.),
        corridor_hits=sum(r.get('free_query',{}).get('corridor_hits',0) for r in rows),
        collision_set_calls=sum(r.get('free_query',{}).get('collision_set_calls',0) for r in rows),
        shortcut_removed=sum(r.get('free_atlas_delta',{}).get('shortcut_removed',0) for r in rows),
        fallback_queries=sum(len(r.get('details',{}).get('attempts',[]))>1 for r in rows),
        peak_rss_bytes=max(r.get('peak_rss_bytes',0) for r in rows),peak_vram_bytes=max(r.get('peak_vram_bytes',0) for r in rows),
        failures=dict(Counter(r.get('failure') or 'missing' for r in rows if not r['success'])))

def paired(rows,base,candidate):
    b={(r['scene'],r['seed'],r['task']):r for r in rows if r['method']==base};c={(r['scene'],r['seed'],r['task']):r for r in rows if r['method']==candidate}
    assert b.keys()==c.keys();keys=[k for k in b if b[k]['success'] and c[k]['success']]
    return dict(base=base,candidate=candidate,gains=sum(c[k]['success'] and not b[k]['success'] for k in b),losses=sum(b[k]['success'] and not c[k]['success'] for k in b),
        jointly_successful=len(keys),joint_length_delta_m=mean([c[k]['path_length_m']-b[k]['path_length_m'] for k in keys]),joint_query_delta_s=mean([c[k]['query_s']-b[k]['query_s'] for k in keys]),
        scene_success_delta=interval([mean([int(c[k]['success'])-int(b[k]['success']) for k in b if k[0]==s]) for s in sorted({k[0] for k in b})]))

def table(rows):
    text=['|场景/组|方法|成功/请求|成功率|长度 m†|绕行比†|query mean/P50/P95 s|free走廊命中|',
          '|---|---|---:|---:|---:|---:|---|---:|']
    for r in rows:text.append(f"|{r.get('scene',r.get('group'))}|{r['method']}|{r['successes']}/{r['requests']}|{r['success_rate']:.1%}|{fmt(r['length_success_mean_m'])}|{fmt(r['detour_success_mean'])}|{fmt(r['query_mean_s'])}/{fmt(r['query_p50_s'])}/{fmt(r['query_p95_s'])}|{r['corridor_hits']}|")
    return '\n'.join(text)

def floorplan(ax,meta,packet):
    for p in meta['parts']:
        x,y=p['center'][:2];sx,sy=p['size'][:2];role=p['role'];color='#b7c1c8';alpha=.75
        if role in ['upper_floor','landing','stair_tread']:color='#be9d76';alpha=.25
        if p.get('shape')=='cylinder':shape=Circle((x,y),p['radius'],facecolor='#879eac',edgecolor='#536878',alpha=alpha)
        else:shape=Rectangle((x-sx/2,y-sy/2),sx,sy,facecolor=color,edgecolor='#6e7b85',alpha=alpha,linewidth=.6)
        ax.add_patch(shape)
    lo,hi=packet['bounds']['lo'],packet['bounds']['hi'];ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_aspect('equal');ax.set_xlabel('x / m');ax.set_ylabel('y / m');ax.grid(alpha=.15)

def gallery(scene,inp,root,rows,methods,out,pdf):
    packet=read(inp/'tasks.json');meta=read(inp/'geometry.json');tri=draw.clip_triangles(np.load(inp/'mesh.npz')['triangles'],packet['bounds']['lo'],packet['bounds']['hi'])
    points=np.load(inp/'observed_points.npz')['points'];occ=np.load(inp/'occupied_geometry.npz');free=np.load(inp/'free_geometry.npz');folder=out/'visual_gallery'/scene;folder.mkdir(parents=True,exist_ok=True)
    fig=plt.figure(figsize=(21,12))
    ax=fig.add_subplot(2,3,1,projection='3d');asset(ax,tri,packet,alpha=.85);ax.set_title('Complete original solid asset (cutaway)\nMetric synthetic rendering, not RGB photograph')
    ax=fig.add_subplot(2,3,2);floorplan(ax,meta,packet)
    for task in packet['tasks']:ax.scatter(*task['start'][:2],c='green',s=15);ax.scatter(*task['goal'][:2],c='purple',marker='*',s=20)
    ax.set_title('Actual obstacle footprints + all endpoint pairs\nAll direct lines blocked; ground-only motion')
    ax=fig.add_subplot(2,3,3,projection='3d');p=points[::max(1,len(points)//40000)];ax.scatter(*p.T,c=p[:,2],s=.15,cmap='terrain');view(ax,packet);ax.set_title(f'Native mapping observations\n{len(points):,} retained surface points')
    for j,data,name,color,scale in [(4,occ,'Occupied','tomato',2.),(5,free,'Native free proposals','deepskyblue',3.)]:
        ax=fig.add_subplot(2,3,j,projection='3d');ax.scatter(*data['means'].T,c=color,s=.15,alpha=.2)
        for i in np.linspace(0,len(data['means'])-1,min(160,len(data['means'])),dtype=int):draw.draw.wire(ax,data['means'][i],data['covariances'][i]*scale**2,color,.3)
        view(ax,packet);ax.set_title(f'{name}: {len(data["means"]):,}\nAll centers, 160 display ellipsoids; calculation uses all components')
    ax=fig.add_subplot(2,3,6);ss=[stats([r for r in rows if r['method']==m]) for m in methods];x=np.arange(len(methods));ax.barh(x,[r['success_rate'] for r in ss],color=COLORS)
    ax.set_yticks(x,[LABELS[m] for m in methods],fontsize=9);ax.set_xlim(0,1);ax.set_title('Independent continuous physical acceptance')
    for i,r in enumerate(ss):ax.text(.02,i,f"{r['successes']}/{r['requests']}  |  mean {r['query_mean_s']:.3f}s",va='center')
    fig.suptitle(scene+' | sphere r=.23 m | ground constraints in search AND spline optimization',fontsize=16);fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(folder/'assets_and_native_map.jpg',dpi=140);pdf.savefig(fig,dpi=100);plt.close(fig)
    fig=plt.figure(figsize=(24,12))
    for j,m in enumerate(methods):
        group=[r for r in rows if r['method']==m and r['seed']==0]
        ax=fig.add_subplot(2,len(methods),j+1);floorplan(ax,meta,packet)
        ax3=fig.add_subplot(2,len(methods),len(methods)+j+1,projection='3d');asset(ax3,tri,packet,alpha=.22)
        for r in group:
            task=packet['tasks'][r['task']];ax.scatter(*task['start'][:2],c='green',s=10);ax.scatter(*task['goal'][:2],c='purple',s=15,marker='*')
            if r.get('path'):
                p=np.array(r['path']);color=COLORS[j] if r['success'] else 'crimson';style='-' if r['success'] else '--';ax.plot(*p[:,:2].T,c=color,ls=style,lw=1.6,alpha=.8);ax3.plot(*p[:,:3].T,c=color,ls=style,lw=1.5)
        ax.set_title(LABELS[m]+f'\nseed0: {sum(r["success"] for r in group)}/{len(group)} accepted',fontsize=10);view(ax3,packet)
    fig.suptitle(scene+' | all seed0 tasks | top-down ground paths + original 3D asset\nRed dashed curves are rejected; no curve means no solution',fontsize=16);fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(folder/'all_methods_ground_paths.jpg',dpi=150);pdf.savefig(fig,dpi=100);plt.close(fig)
    fig=plt.figure(figsize=(24,12))
    for j,m in enumerate(methods):
        r=next(r for r in rows if r['method']==m and r['seed']==0 and r['task']==0);ax=fig.add_subplot(2,len(methods),j+1,projection='3d');asset(ax,tri,packet,alpha=.18)
        ids=np.flatnonzero(abs(occ['means'][:,2]-.55)<.45) if not packet.get('support_regions') else np.arange(len(occ['means']))
        for i in ids[np.linspace(0,len(ids)-1,min(100,len(ids)),dtype=int)] if len(ids) else []:draw.draw.wire(ax,occ['means'][i],4*occ['covariances'][i],'gray',.25)
        for i in np.linspace(0,len(free['means'])-1,min(45,len(free['means'])),dtype=int):draw.draw.wire(ax,free['means'][i],9*free['covariances'][i],'skyblue',.2)
        ax2=fig.add_subplot(2,len(methods),len(methods)+j+1)
        if r.get('path'):
            p=np.array(r['path']);color=COLORS[j] if r['success'] else 'crimson';ax.plot(*p[:,:3].T,c=color,lw=2)
            for i in np.linspace(0,len(p)-1,min(8,len(p)),dtype=int):draw.draw.wire(ax,p[i,:3],np.eye(3)*.23**2,COLORS[j],.8)
            distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p[:,:3],axis=0),axis=1))];ax2.plot(distance,p[:,2],c=color);ax2.set_xlabel('Distance along candidate path / m');ax2.set_ylabel('Body center height / m')
        if not packet.get('support_regions'):ax2.axhline(.55,c='black',ls='--',label='ground body height');ax2.set_ylim(.45,.65);ax2.legend(fontsize=8)
        ax2.grid(alpha=.2);view(ax,packet);ax.set_title(LABELS[m]+'\n'+('ACCEPTED' if r['success'] else (r.get('failure') or 'failed')[:65]),fontsize=9)
    fig.suptitle(scene+' | fixed task0/seed0 | native occupied/free + body spheres + height profile\nNo best-task selection; flat-world curves must stay at z=.55 m',fontsize=16);fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(folder/'ellipsoids_robot_and_height.jpg',dpi=150);pdf.savefig(fig,dpi=100);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/navigation-ground-full-v1'));p.add_argument('--inputs',type=Path,default=Path('/runs/navigation-ground-field-v1/inputs'));p.add_argument('--out',type=Path,default=REPO/'reports/latest/navigation_ground_complex_20261028');p.add_argument('--metrics-only',action='store_true');a=p.parse_args()
    cfg=read(a.root/'manifest.json');completion=read(a.root/'complete.json');assert completion['finished_workers']==completion['expected_workers']
    for name,h in cfg['source']['sources'].items():assert sha(REPO/name)==h,name
    rows=[];sources=[];missing=[];builds=[];maps=[];design=[]
    for s in cfg['scenes']:
        inp=a.inputs/s
        for name,h in cfg['inputs'][s].items():assert sha(inp/name)==h,(s,name)
        packet=read(inp/'tasks.json');mapping=read(inp/'manifest.json');assert packet['radius_m']==.23
        assert len({tuple(t['start']+t['goal']) for t in packet['tasks']})==10 and all(not t['reference_straight'] for t in packet['tasks'])
        am=a.root/'atlas'/s/'manifest.json';atlas_meta=read(am) if am.exists() else None
        maps.append(dict(scene=s,components=mapping['components'],map_bytes=mapping['map_bytes'],build_s=mapping['build_s'],coverage=read(inp/'coverage.json'),atlas=atlas_meta,task_kind=packet['task_kind'],bounds=packet['bounds']))
        geometry=read(inp/'geometry.json')
        design.append(dict(scene=s,bounds=packet['bounds'],task_kind=packet['task_kind'],registered_tasks=10,distinct_endpoint_pairs=10,direct_unobstructed_tasks=0,
            obstacle_parts=len(geometry['parts']),shapes=dict(Counter(p.get('shape','box') for p in geometry['parts'])),roles=dict(Counter(p['role'] for p in geometry['parts'])),
            source_mesh_sha256=sha(inp/'mesh.npz'),source_description=geometry['source']))
        for m in cfg['methods']:
            folder=a.root/'workers'/s/m;setup=read(folder/'setup.json') if (folder/'setup.json').exists() else None
            if setup:
                for name,h in setup['input_hashes'].items():assert sha(inp/name)==h
                builds.append(dict(scene=s,method=m,**setup))
            for seed in cfg['seeds']:
                for task in packet['tasks'][:cfg['tasks']]:
                    path=folder/f"query-{seed}-{task['task']:02d}.json"
                    if path.exists():
                        r=read(path);assert (r['scene'],r['method'],r['seed'],r['task'])==(s,m,seed,task['task']);sources.append(dict(path=str(path),sha256=sha(path)))
                        if r['success']:
                            assert r['solver_success'] and r['physical_validation']['valid'] and max(r['endpoint_errors_m'])<2e-5
                            if packet['task_kind']=='flat_ground':assert r['max_height_error_m']<=2e-6
                    else:
                        missing.append(str(path));r=dict(scene=s,method=m,seed=seed,task=task['task'],success=False,model_success=False,query_s=None,failure='missing worker query')
                    r['straight_distance_m']=float(np.linalg.norm(np.array(task['start'])[:3]-np.array(task['goal'])[:3]));rows.append(r)
    scene_stats=[dict(scene=s,method=m,**stats([r for r in rows if r['scene']==s and r['method']==m])) for s in cfg['scenes'] for m in cfg['methods']]
    aggregate=[]
    for group in ['all','easy','medium','hard','flat_ground','stairs']:
        select=[s for s in cfg['scenes'] if group=='all' or s.startswith(group+'_') or (group=='flat_ground' and 'two_storey' not in s) or (group=='stairs' and 'two_storey' in s)]
        if not select:continue
        for m in cfg['methods']:
            ss=[r for r in scene_stats if r['scene'] in select and r['method']==m]
            aggregate.append(dict(group=group,method=m,**stats([r for r in rows if r['scene'] in select and r['method']==m]),
                scene_statistics={k:interval([r[k] for r in ss]) for k in ['success_rate','length_success_mean_m','query_mean_s']}))
    pairs=[paired(rows,'splat_ground',m) for m in cfg['methods'] if m!='splat_ground'];out=a.out;out.mkdir(parents=True,exist_ok=True);(out/'visual_gallery').mkdir(exist_ok=True)
    save(out/'environment.json',dict(python=sys.version,platform=platform.platform(),packages=sorted((d.metadata.get('Name','unknown'),d.version) for d in importlib.metadata.distributions()),
        note='release software inventory; per-worker GPU and hashes recorded in builds.json; shared server timings'))
    for name,data in [('aggregate',aggregate),('scene_wise',scene_stats),('paired',pairs),('maps',maps),('scene_design',design),('builds',builds),('sources',sources),('resolved',cfg),('failures',[{k:v for k,v in r.items() if k not in ['path','spans','details']} for r in rows if not r['success']])]:save(out/(name+'.json'),data)
    with (out/'scene_wise.csv').open('w',newline='') as f:
        columns=['scene','method','requests','successes','success_rate','length_success_mean_m','detour_success_mean','query_mean_s','query_p50_s','query_p95_s','corridor_hits','shortcut_removed','fallback_queries','max_ground_height_error_m','peak_rss_bytes','peak_vram_bytes'];writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore',lineterminator='\n');writer.writeheader();writer.writerows(scene_stats)
    (out/'SCENE_METRICS.md').write_text('# 每场景完整指标\n\n'+table(scene_stats)+'\n\n† 不同方法成功集合不同；共同成功配对见paired.json。\n')
    text='# 地面复杂场景：官方Splat-Plan + 原生GMMap自由椭球\n\n'
    text+=f"完成{len(cfg['scenes'])}场景、{len(rows)}请求；缺失{len(missing)}。机器人半径.23 m，平地机身中心z=.55 m；楼梯有连续名义支撑域。\n\n"
    text+='完整实体资产，27个平面复杂场景＋3个双层楼。每景10个不同端点对，直线均被实体阻挡；16×10 / 24×14 / 32×18 m，楼梯24×16 m。参考路线只用于输入审计。\n\n'
    text+='[全部场景布局总览](scenario_catalog.jpg) · [逐场景障碍类型、数量与尺寸](scene_design.json)\n\n'
    text+='## 主指标\n\n成功要求求解器、精确端点、连续原实体碰撞验收和连续地面/楼梯支撑域。共同2σ高斯模型验收另列；不额外加入native后验阈值改变官方任务成功率。\n\n'+table([r for r in aggregate if r['group'] in ['all','easy','medium','hard','stairs']])+'\n\n'
    text+='## 官方链路和自由椭球的具体接入\n\n官方源码固定e996e229，完整调用GSplatVoxel/Dijkstra/碰撞集合/接触分离平面/多面体/六阶Bezier QP。双方共享地面节点过滤、支撑域走廊约束、精确端点和单走廊兼容处理。定位冻结。\n\n'
    text+='free版以原生自由椭球的地面交截椭圆提出候选域，按同一occupied2σ支撑平面和完整球体半径裁剪。整格认证后可重开保守网格，在认证域内缩短官方初始化，并复用走廊约束。失败时在同一60s预算内重试基础链路，记录尝试和全部耗时。\n\n'
    text+='corridor-only关闭free网格重开和初始化缩短，保留走廊复用。四方法均不能飞越障碍；机身球体不含足接触或步态动力学。\n\n'
    text+='ground_rrt是项目已有独立Python RRT-Connect，直接在高斯上连续判碰，其速度不代表OMPL官方实现。\n\n'
    text+='VRAM记录为本进程PyTorch峰值allocated，不含驱动上下文或其他用户占用；时间来自共享服务器实测。\n\n'
    text+='## 配对结果\n\n'
    for r in pairs:text+=f"- 官方基础 → {r['candidate']}：新增{r['gains']}，丢失{r['losses']}，共同成功{r['jointly_successful']}；共同成功长度差{fmt(r['joint_length_delta_m'])}m，查询差{fmt(r['joint_query_delta_s'])}s；场景成功率差及95%CI见paired.json。\n"
    text+='\n## 图表与复现\n\n- [逐场景表](SCENE_METRICS.md)、[CSV](scene_wise.csv)、[aggregate/CI](aggregate.json)、[配对](paired.json)、[地图与atlas字节](maps.json)、[全部失败](failures.json)。\n- [图集](visual_gallery/index.html)、[技术与完整指标PDF](navigation_ground_complex.pdf)。\n- `bash scripts/run-ground-navigation-full.sh <GPU1_UUID> <GPU2_UUID>`；原始资产/地图/控制点/预测在/runs/navigation-ground-*。\n- 首先在4个预设开发场景前2任务验证，锁定后全量；全部失败保留，不按aggregate修改阈值。\n- 查询计时与建图/网格/atlas/独立验收分列；缓存验收记录replay并保留原成本，不当算法加速。\n- 原始图是合成实体资产渲染，不是实拍RGB。原生occupied/free始终完整保留，绘图抽样只为可读性。\n'
    (out/'README.md').write_text(text);save(out/'validation.json',dict(expected=len(cfg['scenes'])*len(cfg['methods'])*len(cfg['seeds'])*cfg['tasks'],rows=len(rows),missing=missing,failed_workers=completion['failed_workers'],source_manifest_sha256=sha(a.root/'manifest.json'),report_sha256=sha(__file__)))
    if a.metrics_only:return
    with PdfPages(out/'navigation_ground_complex.pdf') as pdf:
        fig=plt.figure(figsize=(18,12));fig.text(.04,.95,'Ground navigation: official Splat-Plan + native free ellipsoids',fontsize=22,va='top')
        lines=['Complete metric solids -> 360 calibrated 640x480 depth views -> indoor native GMMap occupied + free.',
          '27 larger flat worlds + 3 two-storey support tasks. No elevated windows. All 300 distinct tasks block a direct line.',
          'Body: radius .23 m sphere. Flat body-center height .55 m fixed in search AND complete spline.',
          'Original Splat classes: voxel / Dijkstra / collision set / ellipsoid separation / polytopes / degree6 QP.',
          'Shared task adapter: ground nodes, support corridor constraints, exact endpoints, single-corridor compatibility.',
          'Native free 3-sigma ellipsoid -> exact plane intersection -> center proposal -> occupied 2-sigma support clipping.',
          'Free extension: certified grid reopening, seed shortcutting, and continuous convex corridor reuse.',
          'Corridor-only ablation keeps the original grid and seed. Uncovered regions use official occupied logic.',
          'No ground-truth mesh or reference route enters any planner. Independent continuous physical validation.',
          'Same total query budget. Fallback costs retained. No per-method smaller robot or hidden obstacle changes.',
          'Primary success is physical + ground + endpoint + solver. Native model/posterior diagnostics separately.',
          'Three seeds; scene-wise mean/std and bootstrap CI. RRT polylines differ from smooth C3 trajectories.',
          'This is a geometric body proxy with nominal support, not articulated quadruped contact/gait dynamics.',
          'Red dashed paths are rejected. Asset renderings are synthetic, not camera photographs.']
        fig.text(.04,.85,'\n\n'.join(lines),fontsize=12,va='top');pdf.savefig(fig);plt.close(fig)
        fig=plt.figure(figsize=(24,20));ordered=sorted(cfg['scenes'],key=lambda s:({'easy':0,'medium':1,'hard':2}[s.split('_')[0]],s))
        for j,s in enumerate(ordered):
            ax=fig.add_subplot(6,5,j+1);packet=read(a.inputs/s/'tasks.json');geometry=read(a.inputs/s/'geometry.json');floorplan(ax,geometry,packet)
            task=packet['tasks'][0];ax.scatter(*task['start'][:2],c='green',s=12);ax.scatter(*task['goal'][:2],c='purple',marker='*',s=18)
            ax.set_title(s.replace('_',' '),fontsize=7);ax.tick_params(labelsize=5);ax.set_xlabel('m',fontsize=6);ax.set_ylabel('m',fontsize=6)
        fig.suptitle('Complete ground-navigation asset catalog | 10 easy / 10 medium / 10 hard\nOriginal footprints, fixed task0 endpoints, no planner output or score selection',fontsize=17)
        fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(out/'scenario_catalog.jpg',dpi=180);pdf.savefig(fig,dpi=110);plt.close(fig)
        total={r['method']:r for r in aggregate if r['group']=='all'}
        fig=plt.figure(figsize=(18,12));fig.text(.04,.95,'Measured outcomes and free-space attribution',fontsize=23,va='top')
        lines=[]
        for m in cfg['methods']:
            r=total[m];lines.append(f"{LABELS[m]}: {r['successes']}/{r['requests']} accepted; query mean {r['query_mean_s']:.3f} s, P95 {r['query_p95_s']:.3f} s; corridor hits {r['corridor_hits']}.")
        for r in pairs:
            lines.append(f"Base -> {LABELS[r['candidate']]}: +{r['gains']} / -{r['losses']} successes; joint-success length delta {fmt(r['joint_length_delta_m'])} m; query delta {fmt(r['joint_query_delta_s'])} s.")
        lines+=['','Ground constraints apply during initialization, corridor construction, complete spline and independent validation.',
            'Native free geometry is useful only when certified regions actually reopen cells, shortcut seeds or reuse corridors.',
            'Model safety refers to the shared bounded occupied ellipsoids, not a calibrated probability of physical safety.',
            'Failed solver attempts and baseline retries stay in total query time. Atlas preprocessing is reported separately.',
            'The Python RRT baseline is not the canonical OMPL implementation; its timing is not a paper reproduction claim.',
            'All scene/task failures retained; no test-aggregate parameter tuning. See paired scene CI, not only net gains.']
        fig.text(.04,.85,'\n\n'.join(lines),fontsize=12,va='top');pdf.savefig(fig);plt.close(fig)
        for group in ['all','easy','medium','hard','flat_ground','stairs']:
            subset=[r for r in aggregate if r['group']==group]
            if not subset:continue
            fig,ax=plt.subplots(figsize=(18,10));ax.axis('off')
            data=[[LABELS[r['method']],f"{r['successes']}/{r['requests']}",f"{r['success_rate']:.1%}",fmt(r['length_success_mean_m']),fmt(r['detour_success_mean']),fmt(r['query_mean_s']),fmt(r['query_p95_s']),str(r['corridor_hits'])] for r in subset]
            tab=ax.table(cellText=data,colLabels=['Method','Success','Rate','Length* m','Detour*','Query mean s','P95 s','Free corridor hits'],loc='center',cellLoc='center');tab.auto_set_font_size(False);tab.set_fontsize(10);tab.scale(1,2.4)
            ax.set_title(group+' | * accepted paths only; joint-success paired values reported separately',fontsize=17);pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(20,6))
        for ax,key,title in zip(axes,['success_rate','length_success_mean_m','query_mean_s'],['Scene success rate','Accepted length / m','Planning time / s']):
            for j,m in enumerate(cfg['methods']):
                values=[r[key] for r in scene_stats if r['method']==m and r[key] is not None];ax.scatter(np.full(len(values),j),values,c=COLORS[j],s=18,alpha=.65)
            ax.set_xticks(np.arange(len(cfg['methods'])),[LABELS[m] for m in cfg['methods']],rotation=30,ha='right',fontsize=8);ax.set_title(title)
        fig.tight_layout();fig.savefig(out/'success_length_timing.png',dpi=170);pdf.savefig(fig);plt.close(fig)
        for scene in cfg['scenes']:gallery(scene,a.inputs/scene,a.root,[r for r in rows if r['scene']==scene],cfg['methods'],out,pdf)
    links=['<!doctype html><meta charset="utf-8"><title>Ground navigation atlas</title><style>body{font-family:sans-serif;margin:30px}img{width:100%;max-width:1800px}section{padding:20px;border-top:2px solid #ddd}</style><h1>Ground navigation: complete assets and native GMMap</h1><p>All methods constrained to ground. Red candidates rejected. Synthetic renderings, not photographs.</p>']
    for scene in cfg['scenes']:
        links.append('<section><h2>'+html.escape(scene)+'</h2>')
        for name in ['assets_and_native_map','all_methods_ground_paths','ellipsoids_robot_and_height']:links.append(f'<a href="{scene}/{name}.jpg"><img loading="lazy" src="{scene}/{name}.jpg"></a>')
        links.append('</section>')
    (out/'visual_gallery/index.html').write_text('\n'.join(links));save(out/'release.json',dict(pdf_sha256=sha(out/'navigation_ground_complex.pdf'),images=len(list((out/'visual_gallery').glob('*/*.jpg'))),metrics_sha256=sha(out/'scene_wise.json'),report_sha256=sha(__file__)))

if __name__=='__main__':main()
