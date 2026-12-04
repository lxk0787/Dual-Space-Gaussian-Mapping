#!/usr/bin/env python3
"""Reuse immutable certified paths; report C2 timing separately from QP success."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from gmmapro.navigation.stop_trajectory import parameterize_polyline


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows=[]
    for scene in ('office0','room0','kitti360-0000','semantickitti-0008'):
        path=(Path('/runs/capsule-navigation-v3-20261014')/scene/'base.json' if '-' not in scene else
              Path('/runs/native-free-weighted-20261015')/scene/'complete.json')
        raw=path.read_bytes();d=json.loads(raw);assert d['complete']
        tasks=[];times=[]
        for t in d['tasks']:
            tick=time.perf_counter()
            result=parameterize_polyline(t['path']) if t['success'] else None
            times.append(time.perf_counter()-tick)
            tasks.append(dict(seed=t['seed'],start=t['start'],goal=t['goal'],source_status=t['status'],
                              inherited_model_certificate=bool(t['success']),trajectory=result))
        valid=[t['trajectory'] for t in tasks if t['trajectory']]
        rows.append(dict(scene=scene,tasks=len(tasks),timed_paths=len(valid),
            median_traversal_s=float(np.median([t['total_time_s'] for t in valid])),
            median_parameterization_s=float(np.median(times)),
            official_qp_success=sum(t.get('refinement',{}).get('success',False) for t in d['tasks']),
            source=str(path),source_sha256=hashlib.sha256(raw).hexdigest(),
            source_manifest=d['manifest'],all_tasks=tasks))
    result=dict(rows=rows,source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        (Path(__file__),Path('src/gmmapro/navigation/stop_trajectory.py'))})
    (a.out/'stop_trajectories.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    header='\n\n## 保守可执行回退：C2 拐点停车轨迹'
    text=header+'\n\n复用已认证折线，不重新运行建图或搜索。每段五阶Bezier控制点为 `[a,a,a,b,b,b]`，图像严格仍在原线段上；拐点速度和加速度均为零。按解析导数上界限制1m/s和1m/s²。由原路径继承同一冻结地图及球形机器人证书，不产生新的物理安全证明。\n\n'
    text+='|场景|原模型认证路径/任务|C2停车轨迹|行驶时间中位数s|\n|---|---:|---:|---:|\n'
    for r in rows:text+='|{scene}|{timed_paths}/{tasks}|{timed_paths}|{median_traversal_s:.3f}|\n'.format(**r)
    text+='\n这不是官方QP优化成功，不适用于非完整约束车辆，不是无停顿最优轨迹。未找到/未认证路径仍失败，不会被时间参数化变成成功。室外主瓶颈仍是路径覆盖与验证/搜索预算。完整系数、时长、源哈希及所有失败见 stop_trajectories.json。\n'
    f=a.out/'README.md';f.write_text(f.read_text().split(header)[0]+text)


if __name__=='__main__':main()
