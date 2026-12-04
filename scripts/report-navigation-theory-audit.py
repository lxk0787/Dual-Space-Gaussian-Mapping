#!/usr/bin/env python3
"""Pin inspected primary sources and report CPU integration checks honestly."""
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import numpy as np
import scipy

ROOT=Path(__file__).resolve().parents[1]
REF=Path('/data/external/navigation_references')
OUT=ROOT/'reports/latest/navigation_theory_audit_20261014'


def record(p):
    p=Path(p);return dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def main():
    packet=json.loads((OUT/'kernel_integration_results.json').read_text());rows=packet['rows']
    assert len(rows)==6 and {r['seed'] for r in rows}=={0,1,2}
    files={
        'foci':['README.md','foci/planners/planner.py','foci/optim/solvers.py','foci/optim/initial_guess.py',
                'foci/convolution/gaussian_robot.py','foci/convolution/gaussian_robot_warp.py','demos/stonehenge.py'],
        'hrm':['README.md','src/planners/HRM3D.cpp','src/geometry/TightFitEllipsoid.cpp','src/datastructure/FreeSpace3D.cpp'],
        'splatnav':['run_splatplan.py','splatplan/splatplan.py','splatplan/spline_utils.py','initialization/grid_utils.py','ellipsoids/intersection_utils.py'],
        'ca_motion_planning_optimal_control':['README.md']+['camp_cdc24/cf_ellipsoid_traj_tracking/cf_ellipsoid_traj_tracking/'+s+'.py'
            for s in ['sum_ellip_solver','acados_sum_ellip_solver','acados_zo_ellip_solver','acados_separating_plane_solver']]}
    manifest=dict(environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,cpu=platform.processor()),sources=[],papers=[])
    manifest['environment']['lscpu']=json.loads(subprocess.check_output(['lscpu','-J'],text=True))
    for repo,paths in files.items():
        manifest['sources'].append(dict(repository=repo,commit=subprocess.check_output(['git','-C',str(REF/repo),'rev-parse','HEAD'],text=True).strip(),
            dirty=subprocess.check_output(['git','-C',str(REF/repo),'status','--porcelain'],text=True),files=[record(REF/repo/p) for p in paths]))
    for stem in ['2104.04658','2409.12007','2505.08510','2403.02751']:manifest['papers'].append(record(REF/'papers'/(stem+'.pdf')))
    aggregate=[]
    for method in sorted({r['method'] for r in rows}):
        r=[r for r in rows if r['method']==method];v=np.array([x['total_s'] for x in r])
        aggregate.append(dict(method=method,runs=len(r),certified=sum(x['continuous_certificate'] for x in r),
            mean_total_s=float(v.mean()),std_total_s=float(v.std(ddof=1)),p50_s=float(np.median(v)),p95_s=float(np.percentile(v,95)),
            path_length_sampled_mean=float(np.mean([x['path_length_sampled'] for x in r])),
            scene_bootstrap_ci=None,scope='one analytic CPU integration fixture, not official planner result'))
    manifest['test']=record('/runs/navigation-theory-20261014-pytest.log');manifest['ctest']=record('/runs/navigation-theory-20261014-ctest.log')
    (OUT/'source_audit_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (OUT/'kernel_aggregate.json').write_text(json.dumps(aggregate,indent=2)+'\n')
    for name in ['pytest','ctest']:shutil.copy2('/runs/navigation-theory-20261014-'+name+'.log',OUT/(name+'.log'))
    lines=['# 朝向感知规划：源码审计与CPU集成检查','',
        '详细分析：[docs/78](../../../docs/78_朝向感知双空间规划的论文源码审计与实现.md)。',
        '对比契约：[dual_space_pose_comparison_v1.json](../../../configs/navigation/dual_space_pose_comparison_v1.json)。','',
        '本轮不是重新发布完整导航成功率：新增数学内核与样条原型，只运行一个解析窄缝的CPU检查。',
        '官方FOCI/HRM/CDC完整基线尚未运行；已有官方Splat-Plan/SFC结果见[上一份报告](../navigation_longrange_paper_20261013/README.md)。','',
        '| 独立实现的内核组合（不是论文方法名） | 连续几何验证/3 | 总耗时均值±std s | P95 s |',
        '|---|---:|---:|---:|']
    for a in aggregate:lines.append('| %s | %d/3 | %.3f ± %.3f | %.3f |'%(a['method'],a['certified'],a['mean_total_s'],a['std_total_s'],a['p95_s']))
    lines+=['','所有端点位置与朝向精确固定；已验证的是明确的有限障碍实体，不是原生GMMap的概率支持。',
        '姿态含xyz+yaw，无控制器、无时间速度/加速度约束，free走廊尚未接入；不能声称实时或论文级性能提升。',
        'soft-only和初始25点hard collocation的求解器都可能收敛，但连续验证仍发现碰撞。',
        '硬约束版本按验证失败自动加密到97点后通过，失败的粗网格结果保留在每次diagnostics中。',
        '仅一处解析fixture，无跨scene置信区间。前两个开发尝试在/runs/pose-spline-kernel-check-20261014及-v2保留。','',
        '![姿态和椭球验证](pose_spline_fixture.png)','',
        '源码核对发现：CDC acados路径有collision slack；FOCI实际公式、容差、角运动约束和ubg更新与论文描述存在差异，详见docs/78。',
        '不修改上游官方源码掩盖这些差异；官方与修复/适配版本要分开列。','',
        '下一阶段：原生occupied/free风险契约 → 朝向相关free通道 → free走廊约束 → 按三轨协议补全室内外/论文场景。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
