#!/usr/bin/env python3
"""Pair complete 1/2-sigma protocols; never select scenes or successful runs."""
import argparse,importlib.util,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from gmmapro.navigation.ompl_common import save

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('graded',ROOT/'scripts/report-graded-navigation.py')
graded=importlib.util.module_from_spec(spec);spec.loader.exec_module(graded)
read=lambda p:json.loads(Path(p).read_text())

def local_wire(ax,mean,cov,lo,hi):
    u=np.linspace(0,2*np.pi,25);v=np.linspace(0,np.pi,13)
    points=np.stack(np.broadcast_arrays(np.cos(u)[:,None]*np.sin(v),np.sin(u)[:,None]*np.sin(v),np.cos(v)[None,:]),-1)@np.linalg.cholesky(cov).T+mean
    points[np.any((points<lo)|(points>hi),axis=-1)]=np.nan
    ax.plot_wireframe(points[:,:,0],points[:,:,1],points[:,:,2],color='#1976b4',alpha=.25,linewidth=.35,rstride=2,cstride=2)

def contact_gallery(raw_root,out,pdf):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from gmmapro.navigation.se3_body import EllipsoidBody
    source_file=raw_root/'reference_contact_witnesses.json'
    if not source_file.exists():return []
    audit=read(source_file);save(out/'reference_contact_witnesses.json',audit);pictures=[]
    for example in audit['rows']:
        contact=example['contact']
        if contact is None:continue
        source=raw_root/'inputs'/example['scene'];packet=read(source/'tasks.json');tri=np.load(source/'mesh.npz')['triangles']
        hi=np.array(packet['bounds']['hi']);lo=np.array(packet['bounds']['lo']);tri=graded.report.clip_triangles(tri,lo,hi);tri=tri[~np.all(np.isclose(tri[:,:,2],hi[2]),axis=1)]
        d=read(example['source']);r=next(r for r in d['rows'] if r['task']==example['task']);path=np.array(r['poses']);pose=np.array(contact['pose'])
        body=EllipsoidBody(d['manifest']['body_axes']);occ=np.load(source/'occupied_geometry.npz');cov=occ['covariances'];means=occ['means']
        local=np.flatnonzero(np.linalg.norm(means-pose[:3],axis=1)<1.8)
        fig,axes=plt.subplots(1,3,figsize=(19,6),subplot_kw={'projection':'3d'})
        for i,ax in enumerate(axes):
            if i!=1:graded.report.original(ax,tri if i==0 else graded.report.clip_triangles(tri,pose[:3]-.65,pose[:3]+.65),alpha=.12)
            if i:
                for j in local:local_wire(ax,means[j],cov[j],pose[:3]-.65,pose[:3]+.65)
            ax.plot(*path[:,:3].T,c='red',lw=1.7)
            graded.report.draw.wire(ax,pose[:3],body.shape(pose),'orange',.9)
            contact_tri=np.array([contact['triangle']])
            contact_tri=graded.report.clip_triangles(contact_tri,pose[:3]-.65 if i else lo,pose[:3]+.65 if i else hi)
            ax.add_collection3d(Poly3DCollection(contact_tri,facecolors='red',edgecolors='red',alpha=.2))
            if i==0:
                ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_zlim(lo[2],hi[2]);ax.set_box_aspect(hi-lo)
            else:
                for k,setter in enumerate([ax.set_xlim,ax.set_ylim,ax.set_zlim]):setter(pose[k]-.65,pose[k]+.65)
                ax.set_box_aspect([1,1,1])
        axes[0].set_title('Original geometry + REJECTED path\nRed triangle = explicit reference contact')
        axes[1].set_title('Local native 1-sigma ellipsoids\nOrange body passes native test here')
        axes[2].set_title('Same pose + original surface\nBody/triangle contact: not safe to execute')
        fig.suptitle(f'{example["scene"]} | seed {example["seed"]}, task {example["task"]} | whitened triangle distance {contact["whitened_triangle_distance"]:.4f} < 1\nFirst rejected RRT query in deterministic order; not a safety-acceptance sampling test')
        fig.tight_layout();name=f'{example["scene"]}_reference_contact.jpg';fig.savefig(out/'visual_gallery'/name,dpi=130);pdf.savefig(fig);plt.close(fig);pictures.append(name)
    (out/'visual_gallery/reference_contacts.md').write_text('# 1σ 漏检反例：原几何 / 高斯支撑 / 本体碰撞位置\n\n这些红色路径均已拒绝，不能执行。各场景按固定顺序取首个反例，不用于调参。\n\n'+'\n\n'.join(f'![{n}]({n})' for n in pictures)+'\n')
    return pictures

def compare(two,one):
    keys=lambda rs:{(r['scene'],r['method'],r['seed'],r['task']):r for r in rs}
    a,b=keys(two),keys(one)
    assert len(a)==len(two)==len(b)==len(one) and a.keys()==b.keys()
    for k,x in a.items():
        assert x['start']==b[k]['start'] and x['goal']==b[k]['goal']
    records=[]
    for group in ['easy','medium','hard','hard_narrow','hard_stairs']:
        def belongs(s):
            if group=='hard_narrow':return s.startswith('hard_') and 'two_storey' not in s
            if group=='hard_stairs':return 'two_storey' in s
            return s.startswith(group+'_')
        for method in graded.METHODS:
            keys0=[k for k in a if k[1]==method and belongs(k[0])]
            if not keys0:continue
            aa=[a[k] for k in keys0];bb=[b[k] for k in keys0]
            scenes=sorted({k[0] for k in keys0})
            delta=[np.mean([int(b[k]['success'])-int(a[k]['success']) for k in keys0 if k[0]==s]) for s in scenes]
            joint=[k for k in keys0 if a[k]['success'] and b[k]['success']]
            records.append(dict(group=group,method=method,requests=len(keys0),
                sigma2_success_rate=np.mean([r['success'] for r in aa]),sigma1_success_rate=np.mean([r['success'] for r in bb]),
                gains=sum(b[k]['success'] and not a[k]['success'] for k in keys0),losses=sum(a[k]['success'] and not b[k]['success'] for k in keys0),
                delta_scene_ci=graded.report.interval(delta),joint_success=len(joint),
                joint_length_delta=graded.mean([b[k]['length']-a[k]['length'] for k in joint]),
                sigma2_query_s=np.mean([r['query_s'] for r in aa]),sigma1_query_s=np.mean([r['query_s'] for r in bb]),
                sigma1_rejected_by_mesh=sum(r['solver_success'] and r['native_validation']['valid'] and not r['reference_validation']['valid'] for r in bb)))
    return records

def main():
    p=argparse.ArgumentParser();p.add_argument('--sigma2',type=Path,default=ROOT/'reports/latest/navigation_graded_20261028');p.add_argument('--sigma1',type=Path,default=ROOT/'reports/latest/navigation_graded_sigma1_20261028');a=p.parse_args()
    two=read(a.sigma2/'per_query.json');one=read(a.sigma1/'per_query.json');assert len(two)==len(one)==5400
    for folder in [a.sigma2,a.sigma1]:assert read(folder/'release_validation.json')['queries']==5400
    rows=compare(two,one);save(a.sigma1/'sigma_comparison.json',rows)
    # Geometry-only mask computed before the 1-sigma runs; no method's score
    # participates. Keep ALL 5400 rows in the primary report nevertheless.
    input_root=Path(read(a.sigma1/'manifest.json')['resolved']['config']['input_root'])
    feasibility=read(input_root.parent/'sigma_feasibility.json')
    certified={(r['scene'],t['task']) for r in feasibility['rows'] for t in r['tasks'] if t['physical_feasible'] and t['native_witness_valid']}
    subset=[]
    for group in ['all','easy','medium','hard']:
        for method in graded.METHODS:
            rr=[r for r in one if r['method']==method and (r['scene'],r['task']) in certified and (group=='all' or r['scene'].startswith(group+'_'))]
            if not rr:continue
            sr=[np.mean([r['success'] for r in rr if r['scene']==s]) for s in sorted({r['scene'] for r in rr})]
            subset.append(dict(group=group,method=method,scenes=len(sr),**graded.metrics(rr),scene_success=graded.report.interval(sr)))
    save(a.sigma1/'certified_feasible_subset.json',dict(selection='physical AND native constructive witness accepted before all planner runs; witness not supplied to planners',
        tasks=len(certified),scenes=len({s for s,t in certified}),rows=subset))
    (a.sigma1/'FEASIBLE_SUBSET.md').write_text('# 已证几何可行子集（辅助分析，不替代30场景主表）\n\n'
        +f'{len(certified)} 对任务 / {len({s for s,t in certified})} 场景，筛选仅用运行前的原网格与native连续几何可行证据，不用任何方法成功率。\n'
        +'此子集有选择偏差，不能代表全部困难场景；其他任务保留在完整主表，不能把未获可行证明说成已证明无解。\n\n'
        +graded.summary_table(subset)+'\n')
    lines=['# 同地图、同任务：2σ / 1σ 完整对照','',
        '30场景×10任务×3seeds×6方法，每个协议5400请求。所有失败保留；未换地图、未改变本体、未按成功筛任务。',
        '1σ 是用户追加的支撑尺度敏感性实验，不是新算法。全部成功仍须通过原始网格连续验收；不能把1σ解释为概率安全边界。',
        '时间来自同服务器分批运行，非独占硬件；成功集不同，长度只比较共同成功任务。困难档3个楼梯采用名义支撑，不代表步态验证。','',
        '|难度|方法|2σ成功率|1σ成功率|增加/失去成功|2σ/1σ 查询均值 s|共同成功路径 Δm|1σ 原网格拒绝数|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'|{r["group"]}|{r["method"]}|{r["sigma2_success_rate"]:.1%}|{r["sigma1_success_rate"]:.1%}|{r["gains"]}/{r["losses"]}|{r["sigma2_query_s"]:.3f}/{r["sigma1_query_s"]:.3f}|{graded.report.fmt(r["joint_length_delta"])}|{r["sigma1_rejected_by_mesh"]}|')
    lines+=['','不能因为所有方法在某场景失败就宣称场景无解。所有原始网格任务都有预先构造的连续可行证据，但不保证 native 高斯支撑也保留该通道。','',
        '[1σ 完整逐场景表](scene_metrics.md) · [已证可行子集](FEASIBLE_SUBSET.md) · [1σ 完整PDF](navigation_graded_report.pdf) · [2σ 完整报告](../navigation_graded_20261028/README.md)']
    lines+=['','## 为什么不能只把 2σ 改成 1σ','',
        '当前规划把每个 occupied 分量解释为有界实体 Eβ={(x−μ)ᵀΣ⁻¹(x−μ)≤β²}，然后取这些实体的并集。它不是直接对完整GMMap占据后验等值面规划。',
        'β 从2变1时每个半轴减半、体积降到八分之一；既可能开放窄门，也可能破坏墙面覆盖。固定σ不是概率安全保证。最终成功仍要求原网格连续验收，所以不会用漏检路径虚增成功率。',
        '自由提案始终先对 occupied 支撑做裁剪。旋转本体位于凸安全单元 Ax≤b 的约束为 A p + sqrt(diag(A R diag(a²) Rᵀ Aᵀ)) ≤ b。自由椭球不能撤销 occupied 冲突；因此错误封路首先是几何支撑问题，不是提高free采样权重就能解决。',
        '楼梯中的长高斯、窄窗边缘和被缩小支撑漏掉的墙面，是下一步应修正的观测支持范围问题。可研究从已有深度观测限制切平面支持域、在深度不连续处拆分，而不是逐场景选择σ。此次未用这些测试结果重新调算法或地图。',
        '', '## 如何解读成功率与速度', '',
        '简单档100条任务均可直达，主要测试直接连接，不足以证明搜索优势。中等档无直达任务，最有区分度。困难档同时包含地图支撑冲突和SO(3)搜索困难；3个楼梯仅名义地面支撑，不是完整机器狗步态。',
        'RRT输出折线+SLERP，Splat输出带导数约束的C3曲线，不能把二者成功率差直接等同控制品质差。项目Splat SO(3)的姿态格搜索也不是原论文球体Dijkstra初始化，不能据此声称原论文结果不可复现。',
        '自由增益需比较同一初始化/优化器的成对no-free与free，查看paired.json的scene-bootstrap区间；区间跨零时不能宣称显著提升。地图加载、atlas构建、查询和最终验收分别统计，均值包含失败。']
    (a.sigma1/'SIGMA_COMPARISON.md').write_text('\n'.join(lines)+'\n')
    with PdfPages(a.sigma1/'sigma_comparison.pdf') as pdf:
        for group in ['easy','medium','hard','hard_narrow','hard_stairs']:
            part=[r for r in rows if r['group']==group];fig,axes=plt.subplots(1,2,figsize=(17,7));y=np.arange(len(part))
            for ax,key,label in [(axes[0],'success_rate','Success / all requests'),(axes[1],'query_s','Mean query time, including failures (s)')]:
                ax.barh(y-.18,[r['sigma2_'+key] for r in part],height=.36,label='2 sigma');ax.barh(y+.18,[r['sigma1_'+key] for r in part],height=.36,label='1 sigma')
                ax.set_yticks(y,graded.LABELS);ax.set_xlabel(label);ax.legend()
            axes[0].set_xlim(0,1.04);fig.suptitle(group+' | SAME maps, tasks, budgets and original-mesh acceptance');fig.tight_layout();fig.savefig(a.sigma1/f'{group}_sigma_comparison.png',dpi=140);pdf.savefig(fig);plt.close(fig)
        contact_gallery(input_root.parent,a.sigma1,pdf)
    print('Compared 5400 paired requests; all five groups, six methods retained')

if __name__=='__main__':main()
