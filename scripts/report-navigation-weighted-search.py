#!/usr/bin/env python3
"""Paired search-only comparison; retain every task and failed refinement."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();rows=[];sources={}
    for scene in ('kitti360-0000','semantickitti-0008'):
        reference=None
        for name,root in [('weight1','/runs/native-free-trajectory-20261014'),
                          ('weight1.5','/runs/native-free-weighted-20261015')]:
            path=Path(root)/scene/'complete.json';d=json.loads(path.read_text())
            assert d['complete'] and len(d['tasks'])==96
            sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
            keys=[(r['seed'],r['start'],r['goal']) for r in d['tasks']]
            if reference is None:reference=keys
            assert reference==keys
            r=d['tasks'];ok=[t for t in r if t['success']]
            times=[t['query_s']+t.get('refinement',{}).get('seconds',0) for t in r]
            rows.append(dict(scene=scene,method=name,success=len(ok),tasks=len(r),
                smooth_success=sum(t.get('refinement',{}).get('success',False) for t in ok),
                failures=dict(Counter(t['status'] for t in r if not t['success'])),
                budget_reasons=dict(Counter(t.get('reason','') for t in r if t['status']=='search_budget_exhausted')),
                query_mean=float(np.mean(times)),query_p50=float(np.median(times)),query_p95=float(np.percentile(times,95)),
                setup_s=d['field_build_s']+d['proposal_s']+d['graph_build_s'],
                longest_path=max((t['path_length'] for t in ok),default=None),
                per_seed={str(s):dict(tasks=sum(t['seed']==s for t in r),success=sum(t['success'] and t['seed']==s for t in r)) for s in (0,1,2)},
                manifest=d['manifest'],all_tasks=r))
    aggregates={};rng=np.random.RandomState(0)
    for method in ('weight1','weight1.5'):
        rates=np.array([r['success']/r['tasks'] for r in rows if r['method']==method])
        boot=rates[rng.randint(0,len(rates),(10000,len(rates)))].mean(1)
        aggregates[method]=dict(macro_success=float(rates.mean()),scene_std=float(rates.std()),
            scene_bootstrap95=np.percentile(boot,[2.5,97.5]).tolist(),
            scope='two development maps only; not generalization evidence')
    paired=[]
    for scene in ('kitti360-0000','semantickitti-0008'):
        rr=[r for r in rows if r['scene']==scene]
        both=[(x,y) for x,y in zip(rr[0]['all_tasks'],rr[1]['all_tasks']) if x['success'] and y['success']]
        paired.append(dict(scene=scene,matched_success_tasks=len(both),
            base_mean_length=float(np.mean([x['path_length'] for x,y in both])) if both else None,
            weighted_mean_length=float(np.mean([y['path_length'] for x,y in both])) if both else None))
    payload=dict(rows=rows,sources=sources,aggregates=aggregates,paired_lengths=paired)
    (a.out/'weighted_search.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    text='\n\n## 搜索效率补充：同安全检查，加权 A*\n\n'
    text+='固定 heuristic weight=1.5，只改变搜索顺序并缓存固定边长/启发值；不修改风险阈值、机器人或碰撞认证。仍有相同工作量上限，不保证最短路。两个版本都启用认证采集轨迹初始化。\n\n'
    text+='|场景|权重|通过/96|平滑通过|查询含平滑P50/P95秒|最长路径m|\n|---|---|---:|---:|---:|---:|\n'
    for r in rows:text+='|{scene}|{method}|{success}|{smooth_success}|{query_p50:.3f}/{query_p95:.3f}|{longest_path}|\n'.format(**r)
    text+='\n全部失败、逐seed与参数见 weighted_search.json。时间包含搜索实现缓存优化，因此是完整搜索工程版本比较，不是只归因于启发权重的严格消融。室外仍未做独立物理碰撞真值验证，不宣称实时车载导航。\n'
    text+='\n当前权重1.5版本的路径和 occupied/free 椭球图见 [独立图集](weighted_search_visuals/gallery.html)。此子目录的 native_proposals 专指该版本，不是上面历史 free-proposal 版本；manifest 记录原始路径及哈希。\n'
    f=a.out/'README.md';header='\n\n## 搜索效率补充：同安全检查，加权 A*'
    f.write_text(f.read_text().split(header)[0]+text)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for index,scene in enumerate(('kitti360-0000','semantickitti-0008')):
        rr=[r for r in rows if r['scene']==scene]
        for j,r in enumerate(rr):
            x=index+(j-.5)*.36
            axes[0].bar(x,r['success']/96,width=.32,label=r['method'] if index==0 else None)
            axes[1].bar(x,r['query_p95'],width=.32,label=r['method'] if index==0 else None)
    for ax in axes:
        ax.set_xticks([0,1]);ax.set_xticklabels(['KITTI-360 0000','SemanticKITTI 0008']);ax.legend()
    axes[0].set_ylabel('Certified polyline success rate');axes[1].set_ylabel('Query + refinement P95 (s)')
    fig.tight_layout();fig.savefig(a.out/'weighted_search.png',dpi=160);plt.close(fig)
    f=a.out/'gallery.html';html=f.read_text()
    if 'weighted_search.png' not in html:f.write_text(html+'<h2>Search engineering comparison</h2><img style="max-width:100%" src="weighted_search.png">')


if __name__=='__main__':main()
