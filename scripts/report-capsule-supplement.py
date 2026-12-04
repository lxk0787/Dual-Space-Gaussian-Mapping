#!/usr/bin/env python3
"""Add factor audit and adaptive-corridor results without overwriting raw runs."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    scenes=['office0','room0','kitti360-0000','semantickitti-0008'];rows=[];sources={}
    for scene in scenes:
        f=Path('/runs/capsule-adaptive-corridor-20261014')/scene/'complete.json';d=json.loads(f.read_text())
        if not d['complete']:raise ValueError('unfinished refinement')
        sources[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
        rr=d['rows'];valid=[r['refinement'] for r in rr if r['refinement']['success']]
        rows.append(dict(scene=scene,tasks=len(rr),smooth_success=len(valid),
            refinement_total_s=sum(r['refinement'].get('seconds',0) for r in rr),
            source_path_success=sum(r['refinement']['status']!='source_path_failed' for r in rr),
            max_endpoint_error=max([r['endpoint_error'] for r in valid],default=None),
            max_hull_residual=max([r['control_hull_residual'] for r in valid],default=None)))
    factor=[];gaps=[];prefilter=[];trajectory=[]
    for scene in scenes[2:]:
        f=Path('/runs/native-factor-audit-20261014')/(scene+'.json');audit=json.loads(f.read_text())
        (a.out/(scene+'_factor_audit.json')).write_text(json.dumps(audit,indent=2)+'\n')
        f=Path('/runs/native-free-factor-20261014')/scene/'complete.json';d=json.loads(f.read_text())
        if not d['complete']:raise ValueError('unfinished factor run')
        sources[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
        tasks=d['tasks'];ok=[r for r in tasks if r['success']]
        from collections import Counter
        factor.append(dict(scene=scene,tasks=len(tasks),success=len(ok),smooth_success=sum(r.get('refinement',{}).get('success',False) for r in ok),
            failures=dict(Counter(r['status'] for r in tasks if not r['success'])),
            longest_path=max([r['path_length'] for r in ok],default=None),
            query_p50=float(np.median([r['query_s'] for r in tasks])),query_p95=float(np.percentile([r['query_s'] for r in tasks],95)),
            setup_s=d['field_build_s']+d['proposal_s']+d['graph_build_s'],
            per_seed={str(seed):dict(tasks=sum(r['seed']==seed for r in tasks),success=sum(r['success'] and r['seed']==seed for r in tasks)) for seed in (0,1,2)},
            all_tasks=tasks))
        gaps.append(json.loads((Path('/runs/capsule-field-gaps-20261014')/(scene+'.json')).read_text()))
        f=Path('/runs/native-free-prefilter-20261014')/scene/'complete.json';pd=json.loads(f.read_text())
        if not pd['complete']:raise ValueError('unfinished prefilter run')
        sources[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
        pr=pd['tasks'];yes=[r for r in pr if r['success']]
        prefilter.append(dict(scene=scene,tasks=len(pr),success=len(yes),valid_centers=pd['valid_centers'],nodes=pd['nodes'],
            setup_s=pd['field_build_s']+pd['proposal_s']+pd['graph_build_s'],
            query_mean=float(np.mean([r['query_s'] for r in pr])),
            query_p50=float(np.median([r['query_s'] for r in pr])),query_p95=float(np.percentile([r['query_s'] for r in pr],95)),
            total_s=pd['field_build_s']+pd['proposal_s']+pd['graph_build_s']+sum(r['query_s']+r.get('refinement',{}).get('seconds',0) for r in pr),
            longest_path=max([r['path_length'] for r in yes],default=None),
            smooth_success=sum(r.get('refinement',{}).get('success',False) for r in yes),
            failures=dict(Counter(r['status'] for r in pr if not r['success'])),
            budget_reasons=dict(Counter(r.get('reason','') for r in pr if r['status']=='search_budget_exhausted')),all_tasks=pr))
        f=Path('/runs/native-free-trajectory-20261014')/scene/'complete.json';td=json.loads(f.read_text())
        if not td['complete']:raise ValueError('unfinished trajectory run')
        sources[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest();tr=td['tasks'];yes=[r for r in tr if r['success']]
        if [(r['seed'],r['start'],r['goal']) for r in tr]!=[(r['seed'],r['start'],r['goal']) for r in tasks]:raise ValueError('task mismatch')
        latency=np.array([r['query_s']+r.get('refinement',{}).get('seconds',0) for r in tr]);setup=td['field_build_s']+td['proposal_s']+td['graph_build_s']
        trajectory.append(dict(scene=scene,tasks=len(tr),success=len(yes),smooth_success=sum(r.get('refinement',{}).get('success',False) for r in yes),
            failures=dict(Counter(r['status'] for r in tr if not r['success'])),
            budget_reasons=dict(Counter(r.get('reason','') for r in tr if r['status']=='search_budget_exhausted')),
            longest_path=max([r['path_length'] for r in yes],default=None),query_p50=float(np.median(latency)),query_p95=float(np.percentile(latency,95)),
            setup_s=setup,total_s=setup+float(latency.sum()),
            per_seed={str(seed):dict(tasks=sum(r['seed']==seed for r in tr),success=sum(r['success'] and r['seed']==seed for r in tr)) for seed in (0,1,2)},
            all_tasks=tr))
    for name,value in [('adaptive_corridor',rows),('native_factor_results',factor),('field_gap_audit',gaps),('prefilter_results',prefilter),('trajectory_seed_results',trajectory),('supplement_sources',sources)]:
        (a.out/(name+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    rng=np.random.RandomState(0);aggregate={}
    for name,values in [('native_factor',factor),('center_prefilter',prefilter),('trajectory_seed',trajectory)]:
        rates=np.array([r['success']/r['tasks'] for r in values])
        boot=rates[rng.randint(0,len(rates),(10000,len(rates)))].mean(1)
        aggregate[name]=dict(success_rate_macro=float(rates.mean()),scene_std=float(rates.std()),
            scene_bootstrap95=np.percentile(boot,[2.5,97.5]).tolist(),
            scope='only two development maps; not independent randomized maps or evidence of generalization')
    (a.out/'supplement_aggregate.json').write_text(json.dumps(aggregate,indent=2)+'\n')
    for scene in scenes[:2]:
        f=Path('/runs/capsule-navigation-v3-20261014')/scene/'adaptive_independent_mesh.json'
        (a.out/(scene+'_adaptive_mesh.json')).write_text(f.read_text())
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    axes[0].bar(np.arange(4),[r['source_path_success'] for r in rows],label='certified polyline',color='#0072b2')
    axes[0].bar(np.arange(4),[r['smooth_success'] for r in rows],width=.45,label='adaptive official Bezier',color='#009e73')
    axes[0].set_xticks(np.arange(4));axes[0].set_xticklabels(scenes,rotation=20,ha='right');axes[0].legend();axes[0].set_title('Same saved paths; unchanged robot radius')
    legacy=json.loads((a.out/'scene_wise.json').read_text())
    for i,scene in enumerate(scenes[2:]):
        old=next(r for r in legacy if r['scene']==scene and r['method']=='native_proposals')
        axes[1].bar(i-.2,old['success'],width=.35,color='#999999',label='float32 export' if i==0 else None)
        axes[1].bar(i+.2,factor[i]['success'],width=.35,color='#d55e00',label='native factor + status' if i==0 else None)
    axes[1].set_xticks([0,1]);axes[1].set_xticklabels(scenes[2:]);axes[1].set_title('Fixed 96 tasks; export contract audit');axes[1].legend()
    fig.tight_layout();fig.savefig(a.out/'numerics_and_smoothing.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,6))
    for ax,scene in zip(axes,scenes[2:]):
        z=np.load(Path('/runs/capsule-field-gaps-20261014')/(scene+'.npz'));points=z['points']-z['origin'];mean=z['mean']
        dims=[0,2] if scene.startswith('semantic') else [0,1]
        good=np.isfinite(mean)&(mean<.2);bad=np.isfinite(mean)&(mean>=.2);invalid=~np.isfinite(mean)
        for mask,color,label in [(good,'#009e73','center passes (not body certificate)'),(bad,'#d55e00','risk / unknown'),(invalid,'#cc79a7','invalid exported covariance')]:
            ax.scatter(points[mask,dims[0]],points[mask,dims[1]],s=3,color=color,label=label)
        ax.set_title(scene+' — fixed trajectory sample witnesses');ax.set_aspect('equal');ax.legend(fontsize=7)
        ax.set_xlabel('world x - origin (m)');ax.set_ylabel('world '+('z' if dims[1]==2 else 'y')+' - origin (m)')
    fig.tight_layout();fig.savefig(a.out/'field_gap_witnesses.png',dpi=160);plt.close(fig)
    text='\n\n## 数值导出与自适应平滑补充\n\n'
    text+='历史非正定导出并不全部等于地图坏了：有效Cholesky因子double重建可恢复KITTI的94个、SemanticKITTI的1299个组件。另有14/72个实际LLT失败，仍按unknown处理，绝不使用失败分解残余。\n\n'
    text+='原生加载的float32协方差LLT没有状态检查；本轮只增加状态导出，不修改地图文件、积分或语义。旧结果仅针对旧导出场，不能提升为原生/物理安全证明。\n\n'
    text+='|场景|有效因子+free候选通过/任务|平滑通过|最长路径m|查询P50/P95秒|\n|---|---:|---:|---:|---:|\n'
    for r in factor:text+='|{scene}|{success}/{tasks}|{smooth_success}|{longest_path}|{query_p50:.3f}/{query_p95:.3f}|\n'.format(**r)
    text+='\n独立的自适应走廊实验复用旧读出已认证路径，不换机器人、不降风险阈值，只缩小优化余量：\n\n'
    for r in rows:text+='- '+r['scene']+'：'+str(r['smooth_success'])+'/'+str(r['tasks'])+' 平滑成功，源折线通过 '+str(r['source_path_success'])+'。\n'
    text+='\n室内这些新增平滑路径全部通过完整Replica三角网格的独立连续表面净空检查，见 *_adaptive_mesh.json。\n'
    text+='\n### 中心预过滤性能对照（不是新增安全证书）\n\n'
    text+='只提前移除中心点就不通过的搜索节点；任何保留点仍必须进行完整机器人扫掠体检查。原生因子、阈值、任务和工作预算不变。\n\n'
    text+='|场景|通过/96|保留中心/节点|启动秒|查询P50/P95秒|含启动及平滑总秒|\n|---|---:|---:|---:|---:|---:|\n'
    for r in prefilter:text+='|{scene}|{success}|{valid_centers}/{nodes}|{setup_s:.2f}|{query_p50:.3f}/{query_p95:.3f}|{total_s:.2f}|\n'.format(**r)
    text+='\n预过滤版本未通过任务的主要原因是**工作量预算耗尽，不是已证明无路**：\n\n'
    for r in prefilter:text+='- '+r['scene']+'：'+json.dumps(r['failures'],ensure_ascii=False)+'；预算细分 '+json.dumps(r['budget_reasons'],ensure_ascii=False)+'。\n'
    text+='\n### 共享工作预算内的认证采集轨迹初始化\n\n最多5000次区域界用于验证初始路径，余下预算用于捷径或原图搜索；总预算仍20000。不直接相信采集轨迹安全。\n\n'
    text+='|场景|通过/96|平滑通过|最长路径m|查询含平滑P50/P95秒|含启动总秒|\n|---|---:|---:|---:|---:|---:|\n'
    for r in trajectory:text+='|{scene}|{success}|{smooth_success}|{longest_path}|{query_p50:.3f}/{query_p95:.3f}|{total_s:.2f}|\n'.format(**r)
    text+='\n这些额外机制不保证每场景单调改善；完整失败类型与逐seed计数见 trajectory_seed_results.json，不能选择不同版本逐场景拼成一套方法。\n'
    text+='\n### 仍未解决，不能写成完成\n\n室外仍有预算耗尽、未知区域、坏LLT组件及窄走廊QP不可行；未实现高成功率、车辆动力学或实时全局规划。需用原始观测修复/重建坏地图并做共享协议验证，不能删坏Gaussian或把unknown直接当free。\n\n'
    text+='图中1σ椭球是显示，不是碰撞膨胀阈值。完整任务、失败、耗时和原始来源见JSON。\n'
    readme=a.out/'README.md';content=readme.read_text();header='\n\n## 数值导出与自适应平滑补充'
    readme.write_text(content.split(header)[0]+text)
    gallery=a.out/'gallery.html';html=gallery.read_text()
    for name in ['numerics_and_smoothing','field_gap_witnesses']:
        if name+'.png' not in html:html+='<h2>'+name+'</h2><img style="max-width:100%" src="'+name+'.png">'
    gallery.write_text(html)


if __name__=='__main__':main()
