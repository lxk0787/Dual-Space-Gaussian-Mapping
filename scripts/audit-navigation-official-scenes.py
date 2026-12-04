#!/usr/bin/env python3
"""Audit OMPL source provenance and publish failure-inclusive paired analyses.

No planner, map, threshold, or experimental output is changed by this script.
"""
import argparse
import configparser
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import numpy as np
from gmmapro.navigation.ompl_common import save, sha

ROOT=Path(__file__).resolve().parents[1]
REPO=Path('/data/external/navigation_benchmarks/omplapp')
PIN='958884d6593809ee6a564907ff4e796691d48ffc'


def git_digest(path):
    rel=path.relative_to(REPO).as_posix()
    data=subprocess.check_output(['git','-C',str(REPO),'show',PIN+':'+rel])
    return hashlib.sha256(data).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    spec=importlib.util.spec_from_file_location('reporter',ROOT/'scripts/report-foci-navigation-full.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    catalog=json.loads((a.report/'scene_catalog.json').read_text())
    manifest=json.loads((a.report/'manifest.json').read_text())
    cfg=json.loads((a.report/'config.resolved.json').read_text())
    assert set(cfg['scenes'])==mod.OMPL_SCENES and len(catalog)==18
    assets=[];comparisons={};seed_rates={};mapping=[]
    for entry in catalog:
        name=entry['scene'];m=entry['native_manifest'];source=Path(m['source'])
        c=source.parent/(name+'.cfg')
        assert git_digest(source)==sha(source)==m['source_sha256'],name
        assert git_digest(c)==sha(c)==m['cfg_sha256'],name
        parsed=configparser.ConfigParser(strict=False);parsed.read(c)
        problem=dict(parsed['problem'])
        assets.append(dict(scene=name,source=str(source),source_sha256=sha(source),config_sha256=sha(c),
            upstream_commit=PIN,original_problem=problem,
            original_benchmark=dict(parsed['benchmark']) if 'benchmark' in parsed else {},
            category='building_layout' if name in ['Apartment','Apartment_hard','Home','cubicles','cubicles_opt'] else 'geometric_planning_stress_test',
            official_config_url='https://github.com/ompl/omplapp/blob/'+PIN+'/resources/3D/'+name+'.cfg'))
        mapping.append(dict(scene=name,triangles=m['triangles'],views=m['views'],
            occupied=m['components']['occupied'],free=m['components']['free'],map_bytes=m['map_bytes'],
            integration_mean_s=float(np.mean(m['integration_s'])),integration_sum_s=float(sum(m['integration_s'])),
            build_s=m['build_s'],invalid_components=m['invalid_covariance_component_ids']))
        groups={};seed_rates[name]={}
        for method,refs in manifest[name].items():
            groups[method]=[];seed_rates[name][method]={}
            for ref in refs:
                assert sha(ref['path'])==ref['sha256']
                data=json.loads(Path(ref['path']).read_text())
                rows=data['rows'];seed=ref['manifest']['seed']
                packet=json.loads((Path(cfg['input_root'])/name/'tasks.json').read_text())['seeds'][str(seed)]
                for row in rows:
                    task=packet[row['task']]
                    row['path_metrics']=mod.path_metrics(row['samples'],np.array(task['start']),np.array(task['goal']))
                groups[method]+=rows
                seed_rates[name][method][str(seed)]=sum(r['success'] for r in rows)/len(rows)
        comparisons[name]={}
        for left,right in [('splat','native_free_seed'),('splat','native_free_constraints'),
                           ('foci_common','foci_free_seed'),('foci_common','foci_free_field'),
                           ('foci_free_seed','foci_free_field')]:
            comparisons[name][right+'_minus_'+left]=mod.paired(groups[left],groups[right])
    aggregate={}
    for key in next(iter(comparisons.values())):
        rows=[comparisons[n][key] for n in cfg['scenes']]
        delta=[r['success_delta'] for r in rows]
        clusters={}
        for entry in assets:clusters.setdefault(entry['source_sha256'],[]).append(comparisons[entry['scene']][key]['success_delta'])
        aggregate[key]=dict(scene_delta=mod.stats(delta),scene_ci95=mod.ci(delta),
            asset_delta=mod.stats([np.mean(v) for v in clusters.values()]),
            asset_ci95=mod.ci([np.mean(v) for v in clusters.values()]),
            recovered=sum(r['recovered'] for r in rows),lost=sum(r['lost'] for r in rows),
            common_success=sum(r['common_success'] for r in rows),
            common_success_query_delta_macro=mod.stats([r['query_delta']['mean'] for r in rows]),
            common_success_query_delta_ci95=mod.ci([r['query_delta']['mean'] for r in rows]),
            common_success_length_delta_macro=mod.stats([r['length_delta']['mean'] for r in rows]))
    save(a.report/'official_source_audit.json',dict(commit=PIN,configurations=18,
        independent_assets=len({x['source_sha256'] for x in assets}),assets=assets,verified=True))
    save(a.report/'mapping_statistics.json',mapping)
    save(a.report/'paired_all_extensions.json',dict(scene_wise=comparisons,aggregate=aggregate))
    save(a.report/'seed_success_rates.json',seed_rates)
    text=['# 官方路径规划场景来源与适配','',
        '主表来源是 OMPL.app 的 motion-planning benchmark，不是 Replica 重建数据。',
        '所有18个配置保留，15份不同网格；相同网格的不同配置不是独立环境。',
        '分类只按资产用途，不按结果筛选。Apartment/Easy属于此前开发集，主表不是纯未见测试集。',
        '原资产来自上述固定commit，并逐文件与git对象核验。','',
        '| 配置 | 类型 | 原机器人/问题 | occupied/free | 原生地图 MiB |','|---|---|---|---:|---:|']
    for x,m in zip(assets,mapping):
        text.append(f'| [{x["scene"]}]({x["official_config_url"]}) | {x["category"]} | {x["original_problem"].get("robot")} | {m["occupied"]}/{m["free"]} | {m["map_bytes"]/2**20:.3f} |')
    text += ['', '## 统一协议，不冒充官方原任务','',
        '完整原场景网格 → 固定192帧160×120模拟首交深度 → 原生GMMap逐帧integrate_depth → 冻结occupied/free。',
        '没有把原场景网格直接拟合成测试用椭球，也没有把free高斯直接当成无碰撞证明。',
        '规划器只访问同一GMMap；原网格只用于模拟观测、预先固定任务及独立验收。有限视角仍会漏表面。',
        '最长场景边归一化为10；机器人半轴(.12,.08,.08)、固定yaw，内部外接球半径.12。',
        '因此这是官方规划场景上的统一适配任务，不是原有钢琴/刚体SE(3)基准，也不是米制无人机导航。',
        '20固定起终点×seeds0/1/2；含原配置平移任务，其余随机任务没有可达性筛选；失败全部计入。',
        '独立原网格对输出折线做白化距离细分验收；不是连续样条/真实控制器安全证明。',
        '12列保持原冻结算法；NeRF-on-GMM明确为诊断适配；FOCI使用官方优化核心但为共同任务/MUMPS适配。',
        'FOCI用GPU，其他列为CPU；只能做同一实现的配对消融，不能把跨列耗时当纯算法提速。','',
        '## 未混入主表的资料','',
        '8个Replica、自建机制场景、Stonehenge GSplat代理完整结果保留在 `/runs/foci-gmmap-full-v1/report`。',
        'Stonehenge代理没有独立真实GT几何，不能把它当真实室外安全验证。',
        '已核查 [EGO-Planner官方生成器](https://github.com/ZJU-FAST-Lab/ego-planner/blob/master/src/uav_simulator/map_generator/src/random_forest_sensing.cpp)：',
        '其输出是点云，包含随机柱体和环；接入本轮网格独立验收需另行冻结点云→表面及随机种子适配。',
        '**本报告没有运行EGO-Planner森林，也没有下载/运行AvoidBench。不能将文献调研写成新增实验。**',
        '本次完成的是OMPL 18配置主表，不代表真实室外导航或动态闭环实验已经完成。']
    (a.report/'SCENE_PROVENANCE.md').write_text('\n'.join(text)+'\n')
    text=['# 结论：官方规划场景，同一GMMap','',
        '18配置/15独立场景资产，12方法×20任务×3seed=12,960请求。无缺失；所有失败保留。',
        'Replica、自建场景、代理GS世界已排除；此选择依据用户对数据集用途的要求，不按成绩筛场景。','',
        '| 配对扩展 | 配置宏变化及95%CI(pp) | 独立资产宏变化及95%CI(pp) | 恢复/丢失请求 | 共同成功query变化(ms) |',
        '|---|---|---|---:|---:|']
    for key,v in aggregate.items():
        ci=v['asset_ci95'];sc=v['scene_ci95'];dt=v['common_success_query_delta_macro']['mean']
        text.append(f'| {key} | {100*v["scene_delta"]["mean"]:+.2f} [{100*sc[0]:+.2f}, {100*sc[1]:+.2f}] | {100*v["asset_delta"]["mean"]:+.2f} [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}] | {v["recovered"]}/{v["lost"]} | {1000*dt:+.2f} |')
    text += ['', '## 能支持与不能支持的结论','',
        '- 自由椭球有正的配对成功率收益，但并未超过所有基线；RRT*成功率仍更高。',
        '- FOCI软碰撞目标仍会被独立网格验收拒绝；求解Restoration/Infeasible失败也全部计入。',
        '- FOCI可微free项相对仅free初始化提升很小，不宣称已经解决复杂绕障或证明新的最优主方案。',
        '- FOCI成功子集几乎都是直线路径，不能拿其较短的条件平均路径长证明比其他方法更优。',
        '- 当前最可靠的正证据仍是Splat配对free初始化的成功率增益；硬约束复用暂未带来端到端加速。',
        '- RRT*的5秒是优化预算，不是首次可行解时间；快失败也会压低平均耗时。',
        '- 本表只控制规划器轴，不能由此证明GMMap比体素更省内存或更准；这需要另一组表征对照。','',
        '[完整指标](README.md) · [场景/构建来源](SCENE_PROVENANCE.md) · [原场景、椭球和全部方案路径](visual_gallery/README.md)']
    (a.report/'CONCLUSIONS.md').write_text('\n'.join(text)+'\n')
    print('Official source and paired-result audit passed:',a.report)


if __name__=='__main__':main()
