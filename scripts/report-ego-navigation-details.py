#!/usr/bin/env python3
"""Audit the completed additional navigation cohort; no threshold tuning."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import numpy as np
from gmmapro.navigation.ompl_common import save,sha,AXES,ray_scene,distance

ROOT=Path(__file__).resolve().parents[1]
INPUT=Path('/runs/ego-navigation-inputs-v1')


def sphere_endpoint_clearance(means,cov,endpoints):
    """Same pinned sphere/ellipsoid kernel as RRT, with complete AABB filter."""
    import torch
    path=Path('/data/external/navigation_references/splatnav/ellipsoids/intersection_utils.py')
    spec=importlib.util.spec_from_file_location('endpoint_intersections',path)
    kernel=importlib.util.module_from_spec(spec);spec.loader.exec_module(kernel)
    eigenvalues,rot=np.linalg.eigh(cov);half=np.sqrt(np.diagonal(cov,axis1=1,axis2=2))
    radius=float(max(AXES));parameter=torch.linspace(0,1,100)[1:-1].reshape(1,-1,1)
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float32)
    clear=[]
    for point in endpoints:
        ids=np.flatnonzero(((point>=means-half-radius)&(point<=means+half+radius)).all(1))
        if not len(ids):clear.append(True);continue
        separated,_=kernel.gs_sphere_intersection_test(tensor(rot[ids]),tensor(np.sqrt(eigenvalues[ids])),radius,
            tensor(means[ids]),tensor(point),parameter)
        clear.append(bool(separated.all()))
    return np.array(clear)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--report',type=Path,required=True);args=parser.parse_args()
    spec=importlib.util.spec_from_file_location('reporter',ROOT/'scripts/report-foci-navigation-full.py')
    r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
    report=args.report;manifest=json.loads((report/'manifest.json').read_text())
    assert set(manifest)==r.EGO_SCENES
    mapping=[];provenance=[];initialization_errors=[];all_groups={};comparisons={};seed_rates={}
    hashes_equal={}
    for new,old in [('ego-navigation-foci-v1','foci-gmmap-full-v1'),('ego-navigation-baselines-v1','certified-free-full-v2'),
                    ('ego-navigation-gridfix-v1','certified-free-baseline-gridfix-v2')]:
        a=Path('/runs')/new/'config.resolved.json';b=Path('/runs')/old/'config.resolved.json'
        assert json.loads(a.read_text())['code']==json.loads(b.read_text())['code'],new
        hashes_equal[new]=dict(matches_old_batch=old,new_config_sha256=sha(a),old_config_sha256=sha(b))
    for name in sorted(manifest):
        scene=INPUT/'scenes'/name;m=json.loads((scene/'manifest.json').read_text())
        p=json.loads((scene/'asset_provenance.json').read_text())
        assert sha(INPUT/'assets'/(name+'.bin'))==p['raw_pointcloud_sha256']
        assert sha(m['source'])==p['asset_sha256']==m['source_sha256']
        assert m['views']==192 and not m['invalid_covariance_component_ids']
        provenance.append(p)
        packet=json.loads((scene/'tasks.json').read_text())
        assert packet['seeds']['0']==packet['seeds']['1']==packet['seeds']['2']
        endpoints=np.array([t[k][:3] for t in packet['seeds']['0'] for k in ['start','goal']])
        occ=np.load(scene/'occupied_geometry.npz');cov=4*occ['covariances']
        diff=endpoints[:,None,:]-occ['means'][None,:,:]
        q=np.einsum('pni,nij,pnj->pn',diff,np.linalg.inv(cov),diff)
        marked=(q<=1).any(1)
        sphere_clear=sphere_endpoint_clearance(occ['means'],cov,endpoints)
        surface_clear=distance(ray_scene(np.load(scene/'mesh.npz')['triangles']/AXES),endpoints/AXES)>1
        diameters=2*np.sqrt(np.linalg.eigvalsh(cov)[:,-1])
        mapping.append(dict(scene=name,raw_points=p['raw_points'],reference_cells=p['occupied_reference_cells'],
            reference_triangles=p['reference_triangles'],occupied=m['components']['occupied'],free=m['components']['free'],
            map_bytes=m['map_bytes'],native_integration_s=r.stats(m['integration_s']),build_s=m['build_s'],
            unique_task_endpoints=len(endpoints),reference_surface_clear_endpoints=int(surface_clear.sum()),
            surface_clear_endpoints_inside_occupied_2sigma=int((surface_clear & marked).sum()),
            surface_clear_endpoints_rejected_by_official_sphere_kernel=int((surface_clear & ~sphere_clear).sum()),
            occupied_2sigma_longest_diameter_normalized=r.stats(diameters),
            endpoint_audit_note='No voxel/robot inflation in the GMM point test. Reference uses surface clearance, not solid inside/outside.'))
        tasks=json.loads((scene/'tasks.json').read_text())['seeds'];groups={};seed_rates[name]={}
        for method,refs in manifest[name].items():
            groups[method]=[];seed_rates[name][method]={}
            for ref in refs:
                assert sha(ref['path'])==ref['sha256']
                d=json.loads(Path(ref['path']).read_text());seed=d['manifest']['seed']
                if d['manifest'].get('initialization_error'):
                    initialization_errors.append(dict(scene=name,method=method,seed=seed,error=d['manifest']['initialization_error']))
                assert d['complete'] and len(d['rows'])==20
                for row in d['rows']:
                    task=tasks[str(seed)][row['task']]
                    row['path_metrics']=r.path_metrics(row['samples'],np.array(task['start']),np.array(task['goal']))
                groups[method]+=d['rows']
                seed_rates[name][method][str(seed)]=sum(x['success'] for x in d['rows'])/20
        all_groups[name]=groups;comparisons[name]={}
        rejected={x['task'] for x in groups['splat'] if 'endpoint_occupied_or_outside' in str(x.get('error',''))}
        mapping[-1]['splat_gate_rejected_unique_tasks']=len(rejected)
        mapping[-1]['gate_rejected_but_both_endpoints_sphere_kernel_clear']=sum(
            bool(sphere_clear[2*i] and sphere_clear[2*i+1]) for i in rejected)
        for left,right in [('splat','native_free_seed'),('splat','native_free_constraints'),
                           ('foci_common','foci_free_seed'),('foci_common','foci_free_field'),
                           ('foci_free_seed','foci_free_field')]:
            comparisons[name][right+'_minus_'+left]=r.paired(groups[left],groups[right])
    assert len({p['raw_pointcloud_sha256'] for p in provenance})==3
    paired={}
    for key in next(iter(comparisons.values())):
        rows=[comparisons[n][key] for n in sorted(comparisons)]
        paired[key]=dict(success_delta=r.stats([p['success_delta'] for p in rows]),
            success_delta_ci95=r.ci([p['success_delta'] for p in rows]),
            recovered=sum(p['recovered'] for p in rows),lost=sum(p['lost'] for p in rows),
            common_success=sum(p['common_success'] for p in rows),
            common_success_query_delta_macro=r.stats([p['query_delta']['mean'] for p in rows]),
            common_success_length_delta_macro=r.stats([p['length_delta']['mean'] for p in rows]))
    save(report/'paired_all_extensions.json',dict(scene_wise=comparisons,aggregate=paired))
    save(report/'mapping_statistics.json',mapping);save(report/'seed_success_rates.json',seed_rates)
    previous=ROOT/'reports/latest/navigation_official_ompl18_20261023/aggregate.json'
    old=json.loads(previous.read_text())['OMPL_official_asset_derived_tasks']
    current=json.loads((report/'aggregate.json').read_text())['EGO_official_generator_surface_adapter']
    save(report/'cohort_comparison.json',dict(old_report_sha256=sha(previous),ompl18=old,ego3=current,
        note='Same planner hashes and task contract; different scene families, do not claim matched physical difficulty.'))
    overview=['# 旧OMPL与新增EGO场景：同协议分组比较','',
        '旧18配置未重跑；新增3张地图全部重新建图并完成12方法评测。算法hash一致。',
        '场景家族和几何难度不同，分列而非混成单一均值；低耗时可能是快速失败，不等于规划更快。','',
        '| 方法 | OMPL成功率 | EGO成功率 | EGO query mean/P95(ms) | EGO成功路径长 |',
        '|---|---:|---:|---|---:|']
    for method in r.METHODS:
        x=current[method]['pooled'];length=x['quality_valid_only']['path_length']['mean']
        length_text='NA' if length is None else f'{length:.3f}'
        overview.append(f'| {method} | {old[method]["pooled"]["success_rate"]*100:.2f}% | {x["success_rate"]*100:.2f}% | {1000*x["query_s"]["mean"]:.1f}/{1000*x["query_s"]["p95"]:.1f} | {length_text} |')
    overview += ['', '长度为归一化单位；质量仅统计成功输出，不能跨不同成功子集直接排名。',
        'FOCI为共同任务/MUMPS适配，不是原论文配置；NeRF-on-GMM为诊断适配。',
        '本轮不能证明自由椭球扩展比所有基线更强；三场景配对CI见CONCLUSIONS.md。']
    (report/'COHORT_COMPARISON.md').write_text('\n'.join(overview)+'\n')
    save(report/'source_audit.json',dict(complete=True,source_configuration=json.loads((INPUT/'generator_config.json').read_text()),
        generator_binary_sha256=sha(INPUT/'official_generator'),generator_cpp_sha256=sha(INPUT/'official_generator_transport_adapter.cpp'),
        provenance=provenance,planner_hashes_equal_to_ompl=hashes_equal,initialization_errors=initialization_errors,
        source_assertion='official generator function executed; ROS transport and reference mesh are explicit adaptations',
        independent_scene_family_count=1,map_realizations=3))
    # Per-method failures include missing paths, solver failures, and external vetoes.
    failures={m:dict(Counter(str(x.get('error') or (x.get('solver_status') if not x.get('solver_success') else None)
                             or x['validation']['reason']) for n in all_groups for x in all_groups[n][m] if not x['success']))
              for m in r.METHODS}
    save(report/'failures.json',failures)
    categories=['success','endpoint','connectivity','optimizer','validation','other']
    def category(row):
        if row['success']:return 'success'
        error=str(row.get('error',''))
        if 'endpoint_occupied_or_outside' in error:return 'endpoint'
        if 'no_grid_path' in error:return 'connectivity'
        if error:return 'other'
        if not row.get('solver_success'):return 'optimizer'
        return 'validation'
    failure_stages={n:{m:dict(Counter(category(x) for x in all_groups[n][m])) for m in r.METHODS} for n in all_groups}
    save(report/'failure_stages.json',failure_stages)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(20,7),sharey=True)
    for ax,name in zip(axes,sorted(all_groups)):
        bottom=np.zeros(len(r.METHODS))
        for cat in categories:
            values=np.array([failure_stages[name][m].get(cat,0)/60 for m in r.METHODS])
            ax.bar(np.arange(len(r.METHODS)),values,bottom=bottom,label=cat);bottom+=values
        ax.set_xticks(np.arange(len(r.METHODS)));ax.set_xticklabels(r.METHODS,rotation=90)
        ax.set_title(name);ax.set_ylim(0,1)
    axes[0].set_ylabel('Fraction of ALL requests');axes[-1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(report/'failure_stages.png',dpi=140);plt.close(fig)
    # Original generator points, not colored/imagined photographic scenery.
    from gmmapro.navigation.scene_visualization import camera,project
    fig,axes=plt.subplots(1,3,figsize=(18,6))
    cam=camera(np.array([5.,5.,.375])+10*np.array([.85,-1.15,1.15]),np.array([5.,5.,.375]))
    for ax,name in zip(axes,sorted(all_groups)):
        points=np.fromfile(INPUT/'assets'/(name+'.bin'),np.float32).reshape(-1,3)
        keep=((points>=np.array([-20,-20,0]))&(points<np.array([20,20,3]))).all(1)
        visible=points[keep];uv=project((visible-np.array([-20,-20,0]))*.25,cam)
        ax.scatter(uv[:,0],uv[:,1],s=.12,c=visible[:,2],vmin=0,vmax=3,cmap='cividis',rasterized=True)
        ax.set(xlim=(0,cam['width']),ylim=(cam['height'],0),title=f'{name} | {len(visible)} source points in workspace')
        ax.axis('off')
    fig.suptitle('Official generator point clouds | height colors only, NOT RGB or semantic labels')
    fig.tight_layout();fig.savefig(report/'source_pointclouds.png',dpi=160);plt.close(fig)
    provenance_text=['# 新增导航场景：EGO-Planner官方生成器','',
        '[官方源码](https://github.com/ZJU-FAST-Lab/ego-planner/blob/bfda51284c8c1b476043255a8145ef925a3778a5/src/uav_simulator/map_generator/src/random_forest_sensing.cpp) · '
        '[RA-L论文](https://arxiv.org/abs/2008.08835)','',
        '这些是明确用于四旋翼路径规划仿真的三维森林/环形障碍，不是Replica，也不是本项目重新编写的随机场景生成算法。',
        '执行官方C++函数，替换ROS/PCL传输接口；使用其可选random_forest配置而非默认mockamap。',
        '40×40×3坐标范围、200柱体+200环，地图seed1/2/3在运行前指定；环半径倒置区间修复为[.5,.7]。',
        '官方点云→0.1立方体并集的完整外露面→固定192帧模拟深度→原生GMMap逐帧积分。',
        '外露面是本轮合成参考世界，不是真实GT网格；其与GMMap独立。没有实拍RGB，图片均明确为合成渲染。',
        '所有规划器只使用同一GMMap；点云/参考mesh不提供给规划器。图中的体素化参考世界不是规划器使用的体素地图。',
        '沿用OMPL主表的归一化固定yaw椭球任务、20端点、3规划seed、全部12方法及独立验收，不调算法阈值。',
        '新批次规划器代码hash与旧OMPL批次完全一致，详见source_audit.json。',
        '所有三图都保留，没有根据成绩筛选。只有一种场景家族、三份地图，不能冒充大规模室外数据集。','',
        '| 场景 | 原始点 | 参考三角面 | occupied/free | 原生地图MiB | depth integration mean(ms) |',
        '|---|---:|---:|---:|---:|---:|']
    for m in mapping:
        provenance_text.append(f'| {m["scene"]} | {m["raw_points"]} | {m["reference_triangles"]} | {m["occupied"]}/{m["free"]} | {m["map_bytes"]/2**20:.3f} | {1000*m["native_integration_s"]["mean"]:.3f} |')
    provenance_text += ['', '![官方生成器原始点云（workspace内全部点）](source_pointclouds.png)',
        'map字节是裸native geometry序列化，未包含规划器atlas、缓存、样条solver及进程内存；不能称为全系统内存。',
        '官方模拟世界40m的长边在评测中归一化为10，所以任务距离和机器人尺寸不是原论文米制飞行参数。',
        '本轮没有运行EGO的规划器、ROS闭环或动态控制器；只使用其官方场景生成器。',
        '避开把场景名称相同误写成原论文同任务；FOCI与NeRF适配限制继续保留。',
        '复现：`bash scripts/run-ego-navigation-full.sh`。全部原始产物保留在`/runs/ego-navigation-*`。']
    (report/'SCENE_PROVENANCE.md').write_text('\n'.join(provenance_text)+'\n')
    text=['# 新增官方导航生成器：完整结果与配对结论','',
        '三图×12方法×20任务×3seed=2,160请求；无缺失。地图seed与规划seed不同。',
        '初始化错误：'+str(len(initialization_errors))+'；全部具体失败见failures.json，不删除。',
        '3个地图的bootstrap CI只描述该小样本，不代表跨环境家族泛化。','',
        '| 扩展对照 | 成功率变化(pp) | scene bootstrap95%CI(pp) | 恢复/丢失请求 | 共同成功query变化(ms) |',
        '|---|---:|---|---:|---:|']
    for key,v in paired.items():
        ci=v['success_delta_ci95'];dt=v['common_success_query_delta_macro']['mean']
        ms='NA' if dt is None else f'{1000*dt:+.2f}'
        text.append(f'| {key} | {100*v["success_delta"]["mean"]:+.2f} | [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}] | {v["recovered"]}/{v["lost"]} | {ms} |')
    text += ['', '所有硬件/计时/质量限制保持OMPL表约定：FOCI GPU与CPU基线不可直接宣称纯算法加速；RRT 5秒不是首次解时间；',
        '成功子集路径长度不能跨不同成功任务直接判优；free不是替代occupied碰撞验证的权限。',
        '这次完全冻结规划器与建图参数；新场景不足会如实表现出来，没有根据全场景成绩回调阈值。','',
        '[完整12方法与逐场景指标](README.md) · [原始场景/GMMap/路径画廊](visual_gallery/README.md) · [场景适配](SCENE_PROVENANCE.md)']
    text += ['', '[与旧OMPL结果分组对比](COHORT_COMPARISON.md)']
    text += ['', '## 失败发生在哪一步','', '![逐场景失败阶段](failure_stages.png)',
        'endpoint是占据表征/栅格入口拒绝，并不等于原始世界一定碰撞；connectivity是初始化无路。',
        'optimizer指求解器未成功；validation指求解器称成功但未通过共同原场景验收。分类按流水线最先失败阶段，不重复计数。',
        '这可以定位下一步修复，但本轮不会以测试成绩调GMMap阈值或规划器参数。']
    text += ['', '## 地图支撑的独立诊断','',
        '| 场景 | 原参考表面有机器人净空的端点 | 中心落入occupied 2σ | 外接球被官方连续碰撞核拒绝 |',
        '|---|---:|---:|---:|']
    for m in mapping:
        text.append(f'| {m["scene"]} | {m["reference_surface_clear_endpoints"]}/{m["unique_task_endpoints"]} | {m["surface_clear_endpoints_inside_occupied_2sigma"]} | {m["surface_clear_endpoints_rejected_by_official_sphere_kernel"]} |')
    text += ['', '中心测试不含机器人；外接球列使用与RRT相同的官方核与98个分离参数采样，两者都不经初始化栅格。',
        '它不是完整误占据率，也不是全空间安全真值；仅检查这40个固定任务端点，不能据此裁掉高斯或筛选任务。',
        '原始场景中的细柱/环与GMMap中长椭球可在画廊逐项对照；下一步应把几何覆盖、2σ实体适配和初始化保守性分开验证。']
    if not any(m['surface_clear_endpoints_inside_occupied_2sigma'] for m in mapping):
        text += ['', '**本轮120个固定端点中心均未落入occupied 2σ内部，因此不能把大量入口拒绝直接说成“端点被大高斯吞没”。**',
            '应进一步区分外接球（比原椭球机器人保守）、Gaussian支撑形状，以及栅格单元/膨胀带来的拒绝；不能只凭图像判断。']
    text += ['', '| 场景 | Splat入口拒绝的不同任务 | 其中两个端点均通过官方外接球连续核 |',
        '|---|---:|---:|']
    for m in mapping:
        text.append(f'| {m["scene"]} | {m["splat_gate_rejected_unique_tasks"]} | {m["gate_rejected_but_both_endpoints_sphere_kernel_clear"]} |')
    text += ['', '**这直接支持下一步优先审计栅格入口/膨胀与连续碰撞核的一致性；不证明两端之间一定存在路径。**',
        '本轮只诊断，不修改冻结结果，也不以此跳过occupied碰撞检查。']
    (report/'CONCLUSIONS.md').write_text('\n'.join(text)+'\n')
    print('EGO extra-scene source, code equality, and paired audits passed:',report)


if __name__=='__main__':main()
