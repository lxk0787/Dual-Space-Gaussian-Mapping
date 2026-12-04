#!/usr/bin/env python3
"""Independent final timing-scope supplement; never pools shared/exclusive runs."""
import argparse
import json
from pathlib import Path

from gmmapro.outdoor.field_replay import atomic_json, digest


def audit_ticks(ticks, policy):
    allowed=set(policy['gpus']);cap=policy['maximum_gpu_processes_per_device']
    maximum={gpu:0 for gpu in allowed};maximum_cpu=0;shared_tasks=set()
    for tick in ticks:
        rows=tick['active_map_set'];cpu=tick['active_cpu_tasks']
        names=[row['name'] for row in rows]
        if len(set(names+cpu))!=len(names+cpu):raise ValueError('duplicate active task')
        if len(cpu)>policy['maximum_cpu_workers']:raise ValueError('CPU concurrency bound exceeded')
        maximum_cpu=max(maximum_cpu,len(cpu))
        if any(row['physical_gpu'] not in allowed for row in rows):raise ValueError('unregistered GPU')
        for gpu in allowed:
            peers=[row['name'] for row in rows if row['physical_gpu']==gpu]
            if len(peers)>cap:raise ValueError('GPU concurrency bound exceeded')
            maximum[gpu]=max(maximum[gpu],len(peers))
            if len(peers)>1:shared_tasks.update(peers)
    return dict(maximum_active_per_gpu=maximum,maximum_cpu_scorers=maximum_cpu,
        tasks_observed_with_shared_gpu=sorted(shared_tasks),tick_count=len(ticks),
        caveat='30-second tick snapshots are not continuous GPU utilization or peak-memory measurements')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=args.root
    sources={}
    def read(path):
        sources[str(path.resolve())]=digest(path)
        return json.loads(path.read_text())
    tasks={path.stem:read(path) for path in (root/'tasks').glob('*.json')}
    if len(tasks)!=181 or any(task['status']!='complete' for task in tasks.values()):
        raise ValueError('full registered cohort has not completed')
    policy_path=root/'runtime_shared_gpu_policy.json';policy=read(policy_path)
    policy_hash=digest(policy_path)
    for path,expected in policy['helpers'].items():
        if digest(Path(path))!=expected:raise ValueError('resource implementation changed: '+path)
        sources[path]=expected
    tick_path=root/'runtime_shared_gpu_ticks.jsonl'
    ticks=[json.loads(line) for line in tick_path.read_text().splitlines() if line]
    sources[str(tick_path.resolve())]=digest(tick_path)
    if any(tick['resource_policy_sha256']!=policy_hash for tick in ticks):
        raise ValueError('tick resource policy mismatch')
    bounds=audit_ticks(ticks,policy);rows=[]
    for name,task in sorted(tasks.items()):
        if task['operation']!='transfer':continue
        path=root/'runtime_resources'/name/('a'+str(len(task['attempts']))+'.json')
        runtime_path=Path(task['runtime_attempt_receipt']);runtime=read(runtime_path)
        row=dict(task=name,scene=task['scene'],seed=task['params']['seed'],
            runtime_family=runtime['runtime_family'],measured_end_to_end_fps=None,
            shared_in_tick_samples=name in bounds['tasks_observed_with_shared_gpu'])
        if path.exists():
            receipt=read(path)
            if (receipt['resource_policy_sha256']!=policy_hash or receipt['task']!=name
                    or receipt['runtime_family']!=runtime['runtime_family']
                    or receipt['worker_command']!=runtime['worker_command']):
                raise ValueError('task resource receipt mismatch: '+name)
            row.update(adopted=receipt['adopted'],physical_gpu=receipt['physical_gpu'],
                timing_scope=receipt['timing_scope'],resource_policy_sha256=policy_hash,
                peers_at_adoption_or_launch=receipt['active_gpu_peers_at_launch'])
        else:
            if task['started']>=policy['created']:raise ValueError('missing post-handover resource receipt: '+name)
            row.update(adopted=False,physical_gpu=task.get('gpu'),
                timing_scope='pre-sharing controller; retain original capture/runtime classification',
                resource_policy_sha256=None,peers_at_adoption_or_launch=None)
        rows.append(row)
    if len(rows)!=60:raise ValueError('expected60 transfer rows')
    args.output.mkdir(parents=True,exist_ok=False)
    atomic_json(args.output/'resource_scope.json',rows);atomic_json(args.output/'bounds.json',bounds)
    (args.output/'README.md').write_text(
        '# 批量评测资源并发补充\n\n'
        '仅GPU3、6，最多每卡3个transfer，CPU评分最多6个。第二/第三槽有不同的连续低负载与显存/主机门禁。'
        '交接时存活任务可能跨独占和共享阶段；新任务的同卡并发也随时间变化。逐任务来源见resource_scope.json。\n\n'
        '这是吞吐调度，不是算法加速，也不是端到端实时性证明。不合并独占、共享、采集、回放和不同索引版本的延迟，'
        '不由任务总耗时推算方法实时FPS。30秒采样不能声称测得完整GPU峰值。所有工作进程未被交接操作终止或重启。\n')
    atomic_json(args.output/'manifest.json',dict(status='complete',source_hashes=sources,
        script_sha256=digest(Path(__file__)),validated_transfer_tasks=60,
        outputs={p.name:digest(p) for p in args.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
