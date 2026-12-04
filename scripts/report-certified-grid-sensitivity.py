#!/usr/bin/env python3
"""Does the native-free gain survive a centered common initialization kernel?"""
import argparse
import importlib.util
import json
from pathlib import Path
from gmmapro.navigation.ompl_common import save

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('certified_report',ROOT/'scripts/report-certified-free-comparison.py')
report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    cfg=json.loads((a.root/'config.resolved.json').read_text())
    oldcfg=json.loads((a.original/'config.resolved.json').read_text())
    for key in ['scenes','seeds','limit','input_root']:assert cfg[key]==oldcfg[key]
    assert all(cfg['code'].get(k)==v for k,v in oldcfg['code'].items())
    rows=[];all_groups={};proof={}
    for scene in cfg['scenes']:
        source=Path(cfg['input_root'])/scene;groups={};proof[scene]={}
        for label,root,config in [('original',a.original,oldcfg),('centered',a.root,cfg)]:
            groups[label]={}
            for method in cfg['methods']:
                group=[];proof[scene][label+'/'+method]=[]
                for seed in cfg['seeds']:
                    path=root/scene/method/('seed-'+str(seed))/'results.json';d=json.loads(path.read_text())
                    if label=='centered':assert d['manifest'].get('centered_grid_sensitivity')
                    group+=report.verified_rows(d,source,config,method,seed)
                    proof[scene][label+'/'+method].append(dict(path=str(path),sha256=report.sha(path)))
                groups[label][method]=group
        item=dict(scene=scene,methods={k:{m:report.utils.summary(g) for m,g in v.items()} for k,v in groups.items()},
            paired={k:{m:report.pairs(v,'splat',m) for m in cfg['methods'] if m!='splat'} for k,v in groups.items()})
        rows.append(item);all_groups[scene]=groups
    aggregate={k:{m:dict(pooled=report.utils.summary([r for g in all_groups.values() for r in g[k][m]]),
        scene_success=report.utils.ci([s['methods'][k][m]['success_rate'] for s in rows])) for m in cfg['methods']}
        for k in ['original','centered']}
    delta={k:{m:report.utils.ci([s['paired'][k][m]['success_delta'] for s in rows])
        for m in cfg['methods'] if m!='splat'} for k in ['original','centered']}
    save(a.out/'aggregate.json',dict(complete=True,methods=aggregate,success_delta=delta))
    save(a.out/'scene_metrics.json',rows);save(a.out/'manifest.json',proof);save(a.out/'config.resolved.json',cfg)
    lines=['# 初始化核敏感性复核','','官方球体膨胀核以未居中的[0,1]角点测试，中心反射不对称。',
        '本复核对Splat及两个free扩展统一改成球心到中心对齐voxel box的精确距离判据；机器人半径、地图、任务、优化器完全不变。',
        '这是全部21配置的确定性实现修复复核，不逐场景择优，不替换主表的其他论文基线，也不是新调参结果。',
        '只有本复核仍出现提升，才能排除“增益完全来自原初始化核不对称”这一解释；仍不能排除一般保守栅格修正的贡献。','',
        '| 初始化 | 方法 | 成功/请求 | 成功率 | 与同初始化Splat的成功率差95%CI |','|---|---|---:|---:|---|']
    for label in ['original','centered']:
        for method in cfg['methods']:
            d=aggregate[label][method]['pooled'];change=delta[label].get(method)
            lines.append(f"| {label} | {method} | {d['successes']}/{d['requests']} | {d['success_rate']:.4f} | {change['ci95'] if change else 'reference'} |")
    lines+=['','## 逐场景有效数（每方法60请求）','','| 场景 | 原Splat | 原free seed | 原free hard | 对称Splat | 对称free seed | 对称free hard |','|---|---:|---:|---:|---:|---:|---:|']
    for s in rows:lines.append('| '+s['scene']+' | '+' | '.join(str(s['methods'][k][m]['successes']) for k in ['original','centered'] for m in cfg['methods'])+' |')
    lines+=['',f'原始记录：`{a.root}`；对照：`{a.original}`。全部失败保存在JSON，不依据敏感性结果修改主批次。','']
    (a.out/'README.md').write_text('\n'.join(lines))


if __name__=='__main__':main()
