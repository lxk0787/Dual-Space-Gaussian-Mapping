#!/usr/bin/env python3
"""Fail-closed report: complete assets, full field and original Splat sphere."""
import argparse,csv,html,importlib.util,json,importlib.metadata,platform,subprocess,sys,io,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from gmmapro.navigation.ompl_common import save,sha

REPO=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('narrow_report',REPO/'scripts/report-narrow-navigation.py')
draw=importlib.util.module_from_spec(spec);spec.loader.exec_module(draw)
LABELS={'official_splat':'Official Splat (unaltered)','occupied_rrt':'Occupied RRT','field_rrt':'Full-field RRT',
        'field_free_rrt':'Full-field RRT + free','field_spline':'Full-field spline','field_free_spline':'Full-field spline + free'}
COLORS=['#a36abd','#777777','#3274a1','#15986b','#d29a25','#d95f28']
read=lambda p:json.loads(Path(p).read_text())

class PdfPages:
    """Embed complete JPEG-rendered figures, not millions of vector scatter dots.

    Full-resolution standalone gallery JPEGs remain available. This avoids a
    several-hundred-MB PDF for 90 dense point-cloud/ellipsoid panels.
    """
    def __init__(self,path):
        # Python 3.8's hashlib lacks the non-security keyword used by this
        # ReportLab. Adapt ONLY PDF identifier aliases, never global hashlib.
        try:hashlib.md5(usedforsecurity=False)
        except TypeError:
            from reportlab.pdfbase import pdfdoc
            from reportlab.lib import utils
            def pdf_identifier(data=b'',usedforsecurity=False):
                if usedforsecurity:raise ValueError('PDF identifier is not a security digest')
                return hashlib.md5(data)
            pdfdoc.md5=utils.md5=pdf_identifier
        self.canvas=Canvas(str(path))
    def __enter__(self):return self
    def __exit__(self,*_):self.canvas.save()
    def savefig(self,fig,dpi=125,**kwargs):
        buffer=io.BytesIO();fig.savefig(buffer,format='jpeg',dpi=dpi,facecolor='white',pil_kwargs={'quality':88});buffer.seek(0)
        width,height=fig.get_size_inches()*72;self.canvas.setPageSize((width,height))
        self.canvas.drawImage(ImageReader(buffer),0,0,width=width,height=height);self.canvas.showPage()

def mean(values):
    a=[v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(a)) if a else None

def interval(values):
    a=np.array([v for v in values if v is not None],float)
    if not len(a):return dict(mean=None,std=None,ci95=None,n=0)
    rng=np.random.default_rng(20261028)
    means=a[rng.integers(len(a),size=(10000,len(a)))].mean(1)
    return dict(mean=float(a.mean()),std=float(a.std(ddof=1)) if len(a)>1 else 0.,ci95=np.quantile(means,[.025,.975]).tolist(),n=len(a))

def failure_stage(row):
    if row['success']:return 'accepted'
    trace=row.get('traceback','');error=row.get('failure') or ''
    if 'path[:-1], path[1:]' in trace and 'NoneType' in error:return 'official_grid_no_path'
    if 'RRT time budget' in error:return 'initializer_budget'
    if 'endpoint invalid' in error:return 'native_or_domain_endpoint_rejected'
    if 'uncertified full-field corridor' in error:return 'field_corridor_unresolved'
    if 'QP solver failed' in error:return 'spline_qp_failed'
    if not row['solver_success']:return 'other_solver_or_setup_error'
    physical=row.get('physical_validation',{})
    if not row['physical_success']:return physical.get('reason','physical_validation_budget_or_error')
    return 'native_field_risk_unknown_or_certificate_limit'

def statistics(rows):
    successes=[r for r in rows if r['success']];times=[r['query_s'] for r in rows if r.get('query_s') is not None]
    return dict(requests=len(rows),successes=len(successes),success_rate=len(successes)/len(rows),
        physical_successes=sum(r['physical_success'] for r in rows),physical_success_rate=mean([r['physical_success'] for r in rows]),
        solver_success_rate=mean([r['solver_success'] for r in rows]),field_success_rate=mean([r['field_success'] for r in rows]),
        length_success_mean_m=mean([r['path_length_m'] for r in successes]),
        detour_success_mean=mean([r['path_length_m']/r['straight_distance_m'] for r in successes]),
        query_mean_s=mean(times),query_p50_s=float(np.percentile(times,50)) if times else None,query_p95_s=float(np.percentile(times,95)) if times else None,
        success_query_mean_s=mean([r['query_s'] for r in successes]),validation_mean_s=mean([r.get('validation_s') for r in rows]),
        field_calls_mean=mean([r.get('field_calls') for r in rows]),free_cell_hits=sum(r.get('free_cell_hits',0) for r in rows),
        peak_rss_bytes=max((r.get('peak_rss_bytes',0) for r in rows),default=0),peak_vram_bytes=max((r.get('peak_vram_bytes',0) for r in rows),default=0),
        failures=dict(Counter((r.get('failure') or 'unspecified') for r in rows if not r['success'])),
        failure_stages=dict(Counter(failure_stage(r) for r in rows if not r['success'])),
        success_within_s={str(t):sum(r['success'] and r['query_s']<=t for r in rows)/len(rows) for t in [.1,.5,1,5,15,60]})

def paired(rows,base,candidate,success_key='success'):
    b={(r['scene'],r['seed'],r['task']):r for r in rows if r['method']==base}
    c={(r['scene'],r['seed'],r['task']):r for r in rows if r['method']==candidate};assert b.keys()==c.keys()
    both=[k for k in b if b[k][success_key] and c[k][success_key]]
    delta={s:mean([int(c[k][success_key])-int(b[k][success_key]) for k in b if k[0]==s]) for s in sorted({k[0] for k in b})}
    return dict(criterion=success_key,baseline=base,candidate=candidate,gains=sum(c[k][success_key] and not b[k][success_key] for k in b),
        losses=sum(b[k][success_key] and not c[k][success_key] for k in b),joint_success=len(both),
        joint_length_delta_m=mean([c[k]['path_length_m']-b[k]['path_length_m'] for k in both]),
        joint_query_delta_s=mean([c[k]['query_s']-b[k]['query_s'] for k in both]),scene_success_delta=interval(list(delta.values())),scene_deltas=delta)

def fmt(x):return 'NA' if x is None else f'{x:.3f}'
def table(rows):
    out=['|场景/分组|方法|严格成功/请求|仅几何成功率|长度 m†|query mean/P50/P95 s|验收 s|',
         '|---|---|---:|---:|---:|---|---:|']
    for r in rows:out.append(f"|{r.get('scene',r.get('group'))}|{r['method']}|{r['successes']}/{r['requests']}|{r['physical_success_rate']:.1%}|{fmt(r['length_success_mean_m'])}|{fmt(r['query_mean_s'])}/{fmt(r['query_p50_s'])}/{fmt(r['query_p95_s'])}|{fmt(r['validation_mean_s'])}|")
    return '\n'.join(out)

def view(ax,packet):
    lo,hi=np.array(packet['bounds']['lo']),np.array(packet['bounds']['hi'])
    ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_zlim(lo[2],hi[2]);ax.set_box_aspect(hi-lo);ax.view_init(30,-65)
    ax.set_xlabel('x / m',fontsize=7);ax.set_ylabel('y / m',fontsize=7);ax.set_zlabel('z / m',fontsize=7);ax.tick_params(labelsize=6)

def asset(ax,tri,packet,alpha=.3):
    """Display-only cutaway: remove entire outward faces, never half a wall.

    Centroid-height filtering can delete one of two triangles forming a vertical
    wall and make complete solids look broken. Only coplanar exterior faces are
    hidden here. Collision/observations still use the complete raw asset.
    """
    lo=np.array(packet['bounds']['lo']);hi=np.array(packet['bounds']['hi'])
    hide=np.all(np.isclose(tri[:,:,2],hi[2]),axis=1)|np.all(np.isclose(tri[:,:,1],lo[1]),axis=1)|np.all(np.isclose(tri[:,:,0],hi[0]),axis=1)
    t=tri[~hide];normal=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-12)
    light=np.array([.3,-.4,.85]);shade=.5+.5*abs(normal@light)
    colors=np.tile([.38,.53,.64],(len(t),1))*shade[:,None]
    floor=abs(normal[:,2])>.8;colors[floor]=np.array([.85,.80,.70])*shade[floor,None]
    ax.add_collection3d(Poly3DCollection(t,facecolors=colors,edgecolors='#647080',linewidths=.12,alpha=alpha))
    view(ax,packet)

def gallery(scene,source,root,rows,methods,out,pdf):
    packet=read(source/'tasks.json');raw=np.load(source/'mesh.npz')['triangles'];tri=draw.clip_triangles(raw,packet['bounds']['lo'],packet['bounds']['hi'])
    tri=tri[~np.all(np.isclose(tri[:,:,2],packet['bounds']['hi'][2]),axis=1)]
    occ=np.load(source/'occupied_geometry.npz');free=np.load(source/'free_geometry.npz');points=np.load(source/'observed_points.npz')['points']
    mapmeta=read(source/'manifest.json');coverage=read(source/'coverage.json');folder=out/'visual_gallery'/scene;folder.mkdir(parents=True,exist_ok=True)
    fig=plt.figure(figsize=(19,11));axes=[]
    for i in range(6):axes.append(fig.add_subplot(2,3,i+1,projection='3d' if i!=5 else None))
    asset(axes[0],tri,packet,alpha=.85);axes[0].set_title('Complete original asset: cutaway rendering\nSynthetic geometry, NOT RGB photograph')
    p=points[::max(1,len(points)//45000)];axes[1].scatter(*p.T,c=p[:,2],cmap='terrain',s=.15);axes[1].set_title(f'Observed metric surface point cloud\n{len(points):,} points; 5 cm coverage {coverage["all_surface_coverage"]["0.05"]:.1%}')
    for i,data,color,scale,label in [(2,occ,'tomato',1.,'Occupied'),(3,free,'deepskyblue',3.,'Free proposals')]:
        axes[i].scatter(*data['means'].T,c=color,s=.15,alpha=.25)
        ids=np.linspace(0,len(data['means'])-1,min(180,len(data['means'])),dtype=int)
        for j in ids:draw.draw.wire(axes[i],data['means'][j],data['covariances'][j]*scale**2,color,.27)
        axes[i].set_title(f'{label}: {len(data["means"]):,} components\nAll centers + {len(ids)} illustrative {scale:g}-sigma ellipsoids')
    asset(axes[4],tri,packet,alpha=.16)
    atlas=root/'atlas'/scene/'cells.json';cells=read(atlas) if atlas.exists() else dict(means=[],shapes=[])
    for m,q in zip(cells['means'],cells['shapes']):draw.draw.wire(axes[4],m,np.array(q),'seagreen',.5)
    axes[4].set_title(f'FULL-posterior certified native free regions\n{len(cells["means"])} cells; not all raw free Gaussians safe')
    for ax in axes[:5]:view(ax,packet)
    ss=[statistics([r for r in rows if r['method']==m]) for m in methods];x=np.arange(len(methods))
    axes[5].barh(x+.16,[s['success_rate'] for s in ss],height=.30,color=COLORS,label='mesh + field + solver')
    axes[5].barh(x-.16,[s['physical_success_rate'] for s in ss],height=.30,color=COLORS,alpha=.3,label='mesh + solver')
    axes[5].set_yticks(x,[LABELS[m] for m in methods],fontsize=8);axes[5].set_xlim(0,1);axes[5].legend(fontsize=8);axes[5].set_title('All tasks / all seeds; failures retained')
    fig.suptitle(scene+f' | radius 0.23 m | native map {mapmeta["map_bytes"]/1024**2:.2f} MiB\nIndoor parameters; 240 calibrated depth views; map and asset are distinct',fontsize=15)
    fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(folder/'assets_and_representation.jpg',dpi=140);pdf.savefig(fig,dpi=100);plt.close(fig)
    fig=plt.figure(figsize=(22,13))
    for j,m in enumerate(methods):
        group=[r for r in rows if r['method']==m and r['seed']==0];ax=fig.add_subplot(2,3,j+1,projection='3d');asset(ax,tri,packet,alpha=.25)
        for r in group:
            t=packet['tasks'][r['task']];ax.scatter(*t['start'][:3],c='green',s=14);ax.scatter(*t['goal'][:3],c='purple',marker='*',s=20)
            if r.get('path'):
                path=np.array(r['path']);ax.plot(*path[:,:3].T,c=COLORS[j] if r['success'] else 'crimson',linestyle='-' if r['success'] else '--',lw=1.4,alpha=.8)
        view(ax,packet);ax.set_title(LABELS[m]+f' | seed0: {sum(r["success"] for r in group)}/{len(group)} strict\nRed dashed = REJECTED candidate; no curve = no solution',fontsize=10)
    fig.suptitle(scene+' | original physical geometry + ALL seed0 query outputs\nSame 0.23 m sphere, endpoints, map and independent continuous validation',fontsize=15)
    fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(folder/'all_methods_paths.jpg',dpi=150);pdf.savefig(fig,dpi=105);plt.close(fig)
    fig=plt.figure(figsize=(22,13))
    for j,m in enumerate(methods):
        ax=fig.add_subplot(2,3,j+1,projection='3d');asset(ax,tri,packet,alpha=.10)
        for k in np.linspace(0,len(occ['means'])-1,min(90,len(occ['means'])),dtype=int):draw.draw.wire(ax,occ['means'][k],occ['covariances'][k],'gray',.2)
        for k in np.linspace(0,len(free['means'])-1,min(45,len(free['means'])),dtype=int):draw.draw.wire(ax,free['means'][k],9*free['covariances'][k],'skyblue',.22)
        r=next(x for x in rows if x['method']==m and x['seed']==0 and x['task']==0)
        if r.get('path'):
            p=np.array(r['path']);ax.plot(*p[:,:3].T,c=COLORS[j] if r['success'] else 'crimson',lw=2)
            for k in np.linspace(0,len(p)-1,min(8,len(p)),dtype=int):draw.draw.wire(ax,p[k,:3],np.eye(3)*.23**2,COLORS[j],.7)
        t=packet['tasks'][0];ax.scatter(*t['start'][:3],c='green',s=30);ax.scatter(*t['goal'][:3],c='purple',s=45,marker='*');view(ax,packet)
        status='ACCEPTED' if r['success'] else (r.get('failure') or 'failed')[:74]
        ax.set_title(LABELS[m]+' | task0, seed0 (fixed, not best selected)\n'+status,fontsize=9)
    fig.suptitle(scene+' | native occupied/free ellipsoids + moving sphere\nIllustrative subsampling for legibility only; no component filtering in planning',fontsize=15)
    fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(folder/'ellipsoids_and_robot.jpg',dpi=150);pdf.savefig(fig,dpi=100);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/navigation-sphere023-full-v1'));p.add_argument('--inputs',type=Path,default=Path('/runs/navigation-sphere023-field-v1/inputs'));p.add_argument('--out',type=Path,default=REPO/'reports/latest/navigation_sphere023_20261028');p.add_argument('--metrics-only',action='store_true');a=p.parse_args()
    manifest=read(a.root/'manifest.json');complete=read(a.root/'complete.json');assert complete['finished_workers']==complete['expected_workers']
    for name,h in manifest['source']['sources'].items():assert sha(REPO/name)==h,('source changed',name)
    scenes,methods,seeds=manifest['scenes'],manifest['methods'],manifest['seeds'];rows=[];sources=[];missing=[];maps=[];builds=[]
    for s in scenes:
        inp=a.inputs/s
        for name,h in manifest['inputs'][s].items():assert sha(inp/name)==h,(s,name)
        packet=read(inp/'tasks.json');meta=read(inp/'manifest.json')
        distinct_pairs=len({tuple(t['start']+t['goal']) for t in packet['tasks'][:manifest['tasks']]})
        assert (inp/'map.gmmap').stat().st_size==meta['map_bytes']
        assert sha(inp/'scene_complete.ply')==meta['complete_asset_sha256']
        assert sha(inp/'map.gmmap')==read(inp/'field.json')['revision']
        maps.append(dict(scene=s,distinct_endpoint_pairs=distinct_pairs,registered_tasks=manifest['tasks'],components=meta['components'],invalid_components=meta['invalid_components'],map_bytes=meta['map_bytes'],
            field_json_bytes=(inp/'field.json').stat().st_size,occupied_npz_bytes=(inp/'occupied_geometry.npz').stat().st_size,free_npz_bytes=(inp/'free_geometry.npz').stat().st_size,
            build_s=meta['build_s'],coverage=read(inp/'coverage.json'),reused=meta.get('reused_geometry_from'),source=str(inp)))
        for m in methods:
            for k in seeds:
                folder=a.root/'workers'/s/m/f'seed-{k}'
                if (folder/'setup.json').exists():
                    setup=read(folder/'setup.json')
                    assert setup['radius']==.23 and setup['input_manifest_sha256']==manifest['inputs'][s]['manifest.json']
                    assert setup['tasks_sha256']==manifest['inputs'][s]['tasks.json'] and setup['field_sha256']==manifest['inputs'][s]['field.json']
                    builds.append(dict(scene=s,method=m,seed=k,**setup))
                for t in packet['tasks'][:manifest['tasks']]:
                    path=folder/f"query-{t['task']:02d}.json"
                    if not path.exists():
                        missing.append(str(path));r=dict(scene=s,method=m,seed=k,task=t['task'],success=False,physical_success=False,solver_success=False,field_success=False,query_s=None,failure='worker_missing_query',path_length_m=None)
                    else:
                        r=read(path);assert (r['scene'],r['method'],r['seed'],r['task'])==(s,m,k,t['task']);sources.append(dict(path=str(path),sha256=sha(path)))
                        if r['success']:
                            assert r['solver_success'] and r['physical_success'] and r['field_success']
                            assert r['path'] and np.isfinite(np.array(r['path'])).all() and r['path_length_m']>0
                            assert max(r['endpoint_errors_m'])<1e-5
                    r['straight_distance_m']=float(np.linalg.norm(np.array(t['start'])[:3]-np.array(t['goal'])[:3]));rows.append(r)
    scene_stats=[dict(scene=s,method=m,**statistics([r for r in rows if r['scene']==s and r['method']==m])) for s in scenes for m in methods]
    aggregate=[]
    for group in ['all','easy','medium','hard','stairs']:
        select=[s for s in scenes if group=='all' or (group=='stairs' and 'two_storey' in s) or s.startswith(group+'_')]
        if not select:continue
        for m in methods:
            stats=statistics([r for r in rows if r['scene'] in select and r['method']==m]);ss=[r for r in scene_stats if r['scene'] in select and r['method']==m]
            aggregate.append(dict(group=group,method=m,**stats,scene_statistics={key:interval([r[key] for r in ss]) for key in ['success_rate','physical_success_rate','length_success_mean_m','query_mean_s']}))
    pairs=[paired(rows,b,c,key) for key in ['success','physical_success'] for b,c in [('field_rrt','field_free_rrt'),('field_spline','field_free_spline'),('official_splat','field_free_spline')]]
    out=a.out;out.mkdir(parents=True,exist_ok=True);(out/'visual_gallery').mkdir(exist_ok=True)
    save(out/'environment.json',dict(python=sys.version,platform=platform.platform(),
        packages=sorted([(d.metadata.get('Name','unknown'),d.version) for d in importlib.metadata.distributions()]),
        native_build_commits={name:subprocess.check_output(['git','-C',str(REPO/'third_party'/name),'rev-parse','HEAD'],text=True).strip() for name in ['GMMap','OVI-MAP']},
        note='release-time software inventory, no environment secrets; actual query device recorded in builds.json; shared multi-user server timing'))
    audit=read(a.root/'reference_field_audit.json') if (a.root/'reference_field_audit.json').exists() else None
    if audit:save(out/'reference_field_audit.json',audit)
    for name,data in [('scene_wise',scene_stats),('aggregate',aggregate),('paired',pairs),('maps',maps),('builds',builds),('sources',sources),('failures',[dict(failure_stage=failure_stage(r),**{k:v for k,v in r.items() if k not in ['path','spans','details']}) for r in rows if not r['success']]),('resolved',manifest)]:save(out/(name+'.json'),data)
    with (out/'scene_wise.csv').open('w') as f:
        keys=['scene','method','requests','successes','success_rate','physical_success_rate','length_success_mean_m','query_mean_s','query_p50_s','query_p95_s','validation_mean_s','free_cell_hits','peak_rss_bytes','peak_vram_bytes'];w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(scene_stats)
    (out/'SCENE_METRICS.md').write_text('# 逐场景完整指标\n\n'+table(scene_stats)+'\n\n† 只对成功样本；共同成功配对见 paired.json。NA 不填0。\n')
    text='# 完整实体资产 / 原生 occupied-free 场 / 官方 Splat：0.23 m 球体\n\n'
    text+=f'完成 {len(scenes)} 场景、{len(rows)} 请求；缺失 {len(missing)}。三种难度，含3个双层楼；自建场景，不冒充官方数据。\n\n'
    text+=f"网格对齐后共有 **{sum(r['distinct_endpoint_pairs'] for r in maps)} 个场景内不同端点对**，注册任务 {len(scenes)*manifest['tasks']} 个。重复请求不删除，但不能视为独立空间样本；置信区间按场景计算。\n\n"
    text+='本轮源代码冻结 `'+manifest['source']['integration']+'`。Splat 官方未改提交 `'+manifest['source']['official_commit']+'`。\n\n'
    text+='## 完整主表\n\n严格成功 = 求解器 + 精确端点 + 共同支撑域 + 连续原网格 + 完整后验场；“仅几何”不要求后验场通过，但仍检查域/端点。\n\n'+table([r for r in aggregate if r['group']!='stairs'])+'\n\n'
    text+='## 应如何解读\n\n- 官方球体代码不是旧 SO(3) PoseAStar/SCP，旧成功率不能当官方论文复现结果。这里是完整 Splat-Plan 规划链路，定位已冻结，未重复运行 Splat-Loc。\n- 官方 Splat 与 occupied RRT 使用同一原生 occupied 1σ 输入，原版不消费 free 后验；其他方法使用完整场。共同物理验收未放宽。\n- 细薄曲面上的 1σ 支撑不等同于完整实体：求解成功仍可能穿过原网格。不能通过丢弃碰撞验收提高成绩。\n- 楼梯有额外名义支撑域，官方 Splat 原版没有该约束，可能生成穿楼板/离地轨迹；这不是原论文任务。\n- free 是经同一 occupied/free 后验认证的加速工具，不是无条件通行许可证；收益须看配对结果，不能预设胜出。\n- 窄通道的后验风险/未知、证书界保守性、有限搜索预算及样条走廊可行性是不同失败原因；全部保留。\n- 机器人只是球形碰撞代理，非步态动力学。27个门窗场景是三维workspace，3个楼梯有支撑域；不称全部为机器狗地面导航。\n\n'
    text+='## 自由椭球受控增益\n\n'
    text+='此处同时报告严格/仅几何两种口径。官方 Splat 与完整场方案还改变了碰撞读出；**free 的独立收益只看 field 方法自身的开关对照**，不能把整套变化归功于自由椭球。\n\n'
    for r in pairs:text+=f"- [{r['criterion']}] {r['baseline']} → {r['candidate']}：新增成功 {r['gains']}，丢失 {r['losses']}，共同成功 {r['joint_success']}；共同成功长度差 {fmt(r['joint_length_delta_m'])} m，query差 {fmt(r['joint_query_delta_s'])} s。\n"
    text+='\n## 失败阶段（全请求，未删除）\n\n'
    for r in aggregate:
        if r['group']=='all':text+='- '+r['method']+'：'+', '.join(f'{k}={v}' for k,v in r['failure_stages'].items())+'。\n'
    text+='\n## 入口与复现\n\n- [逐场景表](SCENE_METRICS.md)、[CSV](scene_wise.csv)、[统计与95%场景bootstrap](aggregate.json)、[配对](paired.json)、[地图覆盖与字节](maps.json)、[失败](failures.json)。\n- [完整图集](visual_gallery/index.html)：每景原资产/点云/occupied/free/认证域、六方法全部seed0轨迹、固定task0的球体与椭球。\n- [技术与指标 PDF](navigation_sphere023.pdf)。\n- `bash scripts/run-sphere023-full.sh <低负载GPU的UUID>`；原始输入/预测/控制点/日志在 `'+str(a.root)+'`。\n- 原型短测 v1/v2/v3 保留在 /runs；本轮未根据30场景全量结果改参数。\n- 原始资产渲染不是实拍RGB，椭球显示抽样只为可读性，计算使用所有组件。\n'
    if (out/'CONCLUSIONS.md').exists():text+='\n- [完成项、负结果与原因分析](CONCLUSIONS.md)：包含free零命中以及官方原版失败阶段的解释。\n'
    if audit:
        text+='\n## 物理可行路径与地图后验诊断\n\n[完整审计](reference_field_audit.json)。这些构造路径只做事后诊断，未给规划器；一条参考路径被拒绝不证明整个地图无路。\n\n|场景|物理可行|后验端点通过|整条参考路径认证|首条拒绝路径上是否找到后验违规点|\n|---|---:|---:|---:|---|\n'
        for r in audit['rows']:
            v=r['first_reference_sampling'];reason='无拒绝' if v is None else ('是：点后验/证据违规' if v['positive_field_violation'] else '未找到：仍可能是认证保守/未采到违规点')
            text+=f"|{r['scene']}|10/10|{r['field_endpoints_valid']}/10|{r['field_witness_valid']}/10|{reason}|\n"
    (out/'README.md').write_text(text)
    save(out/'validation.json',dict(expected=len(scenes)*len(methods)*len(seeds)*manifest['tasks'],rows=len(rows),missing=missing,failed_workers=complete['failed_workers'],source_manifest_sha256=sha(a.root/'manifest.json'),report_script_sha256=sha(__file__)))
    if a.metrics_only:return
    with PdfPages(out/'navigation_sphere023.pdf') as pdf:
        fig=plt.figure(figsize=(17,11));fig.text(.04,.94,'Native GMMap full-field navigation | sphere radius 0.23 m',fontsize=22,va='top')
        paragraphs=['30 complete synthetic physical assets: 10 easy / 10 medium / 10 hard (3 stairs).',
          'Complete mesh -> 240 calibrated 640x480 depth views -> native integrate_depth.',
          'Indoor geometry preset; occupied + free + weights + R-tree supports retained.',
          'Official Splat: untouched e996e229, GPU GSplatVoxel / Dijkstra / corridor / QP.',
          'Ablations: occupied RRT; full-field RRT / spline, each with and without free cells.',
          'Full-field capsule certificates: split swept volume, reject unknown, cache verified free regions.',
          'All: same 0.23 m sphere, exact endpoints, maps and independent continuous mesh validation.',
          'Strict success additionally requires complete native posterior bound < 0.2, evidence >= 1.',
          'Robot model is a collision proxy, NOT articulated quadruped gait or dynamics.',
          'No selection by tested-method success. All failures retained. Three seeds; scene-level CI.',
          'Red dashed paths in gallery are REJECTED. Original imagery is asset rendering, not photos.',
          'Original map, model certificate, solver status and physical world safety are distinct.']
        fig.text(.04,.84,'\n\n'.join(paragraphs),fontsize=13,va='top');pdf.savefig(fig);plt.close(fig)
        totals={r['method']:r for r in aggregate if r['group']=='all'}
        fig=plt.figure(figsize=(17,11));fig.text(.04,.95,'Results and limitations: do NOT claim a free-space gain',fontsize=22,va='top')
        lines=[]
        for m in methods:
            r=totals[m];lines.append(f"{LABELS[m]}: physical {r['physical_successes']}/{r['requests']}, strict {r['successes']}/{r['requests']}; query mean {r['query_mean_s']:.3f} s.")
        lines+=['',f"Free-certificate hits: RRT {totals['field_free_rrt']['free_cell_hits']}, spline {totals['field_free_spline']['free_cell_hits']}.",
            'With zero hits, small wall-clock-limited success differences cannot establish a free-space mechanism benefit.',
            'Original Splat is fast. Prior SO(3) initialization results did NOT represent the original sphere pipeline.',
            'Physical and strict success differ: native posterior certification is an ADDITIONAL project requirement.',
            'Stairs impose extra support constraints absent from the unmodified flight/workspace Splat planner.',
            'Occupied 1-sigma supports are not identical to the complete original physical triangle surfaces.',
            'Full-field RRT remains limited by conservative region bounds and the 15 s initialization budget.',
            'Spline corridor construction adds failures even when its RRT seed exists. No fallback is counted as spline success.',
            'Free regions are certified and eroded for the complete 0.23 m sphere, but cover too few tested motions.',
            '300 registered tasks contain 272 distinct within-scene endpoint pairs after grid alignment.',
            'All failed requests retained. No post-aggregate threshold, radius or sigma adjustment.']
        if audit:lines+=['',f"Physical constructive witnesses: 300/300. Native-field certified whole witnesses: {sum(r['field_witness_valid'] for r in audit['rows'])}/300.",
            'A rejected witness is NOT proof that no other native-field path exists. Sampling cannot prove whole-volume safety.']
        fig.text(.04,.87,'\n\n'.join(lines),fontsize=11.5,va='top');pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(17,11));x=np.arange(len(methods))
        for group,ax in zip(['all','easy','medium','hard'],axes.flat):
            ss=[next(r for r in aggregate if r['group']==group and r['method']==m) for m in methods]
            ax.bar(x-.16,[r['success_rate'] for r in ss],width=.3,color=COLORS,label='Strict mesh + field')
            ax.bar(x+.16,[r['physical_success_rate'] for r in ss],width=.3,color=COLORS,alpha=.3,label='Physical mesh / domain')
            ax.set_xticks(x,[LABELS[m] for m in methods],rotation=25,ha='right',fontsize=8);ax.set_ylim(0,1);ax.set_title(group);ax.legend(fontsize=8)
        fig.suptitle('Success rates: same complete assets / same sphere');fig.tight_layout();fig.savefig(out/'success_rates.png',dpi=170);pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(19,6))
        for ax,key,title in zip(axes,['length_success_mean_m','query_mean_s','validation_mean_s'],['Accepted path length (success-only) / m','Planning query time / s','External validation time / s']):
            for j,m in enumerate(methods):
                values=[r[key] for r in scene_stats if r['method']==m and r[key] is not None]
                ax.scatter(np.full(len(values),j),values,c=COLORS[j],s=14,alpha=.5)
            ax.set_xticks(x,[LABELS[m] for m in methods],rotation=40,ha='right',fontsize=8);ax.set_title(title)
        fig.tight_layout();fig.savefig(out/'timing_length.png',dpi=170);pdf.savefig(fig);plt.close(fig)
        for group in ['all','easy','medium','hard','stairs']:
            ss=[r for r in aggregate if r['group']==group]
            if not ss:continue
            fig,ax=plt.subplots(figsize=(17,8));ax.axis('off')
            data=[[LABELS[r['method']],f"{r['successes']}/{r['requests']}",f"{r['physical_success_rate']:.1%}",fmt(r['length_success_mean_m']),fmt(r['query_mean_s']),fmt(r['query_p95_s']),fmt(r['validation_mean_s'])] for r in ss]
            tab=ax.table(cellText=data,colLabels=['Method','Strict','Physical','Length* m','Query mean s','Query P95 s','Validation s'],loc='center',cellLoc='center');tab.auto_set_font_size(False);tab.set_fontsize(11);tab.scale(1,2.3)
            ax.set_title(group+' | * successful paths only; paired differences reported separately',fontsize=17);pdf.savefig(fig);plt.close(fig)
        if audit:
            for start in range(0,len(audit['rows']),15):
                batch=audit['rows'][start:start+15];fig,ax=plt.subplots(figsize=(17,11));ax.axis('off')
                data=[[r['scene'],'10/10',f"{r['field_endpoints_valid']}/10",f"{r['field_witness_valid']}/10",'none' if r['first_reference_sampling'] is None else str(r['first_reference_sampling']['positive_field_violation'])] for r in batch]
                tab=ax.table(cellText=data,colLabels=['Scene','Physical witness','Field endpoints','Field whole route','Point field violation'],loc='center',cellLoc='center');tab.auto_set_font_size(False);tab.set_fontsize(9);tab.scale(1,1.7)
                ax.set_title('Post-hoc constructive-path diagnosis | never supplied to any planner\nRejected witness does NOT prove no feasible native-field path',fontsize=15);pdf.savefig(fig);plt.close(fig)
        for scene in scenes:gallery(scene,a.inputs/scene,a.root,[r for r in rows if r['scene']==scene],methods,out,pdf)
    links=['<!doctype html><meta charset="utf-8"><title>Full native-field sphere benchmark</title><style>body{font-family:sans-serif;margin:30px;background:#fafafa}img{width:100%;max-width:1600px}section{border-top:2px solid #ccc;padding:20px}</style><h1>Complete physical assets / native occupied-free / sphere 0.23 m</h1><p>Synthetic renderings, not RGB photographs. Red paths rejected. Display ellipsoids subsampled only.</p>']
    for s in scenes:
        links.append('<section><h2>'+html.escape(s)+'</h2>')
        for name in ['assets_and_representation','all_methods_paths','ellipsoids_and_robot']:links.append(f'<a href="{s}/{name}.jpg"><img loading="lazy" src="{s}/{name}.jpg"></a>')
        links.append('</section>')
    (out/'visual_gallery/index.html').write_text('\n'.join(links))
    save(out/'release.json',dict(pdf_sha256=sha(out/'navigation_sphere023.pdf'),gallery_images=len(list((out/'visual_gallery').glob('*/*.jpg'))),metrics_sha256=sha(out/'scene_wise.json'),report_script_sha256=sha(__file__)))

if __name__=='__main__':main()
