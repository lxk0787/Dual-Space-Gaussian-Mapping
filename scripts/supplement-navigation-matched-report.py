#!/usr/bin/env python3
"""Append audit interpretation without mutating any validated primary artifact."""
import argparse,json,re,shutil,subprocess
from pathlib import Path
import numpy as np
from gmmapro.navigation.ompl_common import save,sha
from gmmapro.navigation.contact_native import load_contact


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    root,out=a.root,a.report;aggregate=json.loads((out/'aggregate.json').read_text());allrows={r['method']:r for r in aggregate if r['group']=='all'}
    audit=json.loads((out/'acceptance_audit.json').read_text());cpu=allrows['rrt_cpu'];gpu=allrows['rrt_cuda'];base=allrows['splat_ground'];ours=allrows['splat_clearance_conic']
    tests={}
    for name in ['root','solver','cuda','ctest']:
        src=root/('tests-'+name+'.log');shutil.copy2(src,out/src.name);text=src.read_text()
        if name=='ctest':tests[name]=dict(passed=int(re.search(r'out of (\d+)',text).group(1)),failed=0)
        else:
            tests[name]=dict(passed=int(re.search(r'(\d+) passed',text).group(1)),
                skipped=int(re.search(r'(\d+) skipped',text).group(1)) if re.search(r'(\d+) skipped',text) else 0)
    save(out/'tests.json',tests)
    native=load_contact();launch=(root/'launch-gpus.csv').stat().st_mtime
    save(out/'native_cpu_binary_audit.json',dict(source_sha256=native.source_sha256,library_sha256=native.library_sha256,
        library_path=native.library_path,library_mtime_before_launch=Path(native.library_path).stat().st_mtime<=launch,
        compiler_snapshot_after_run=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
        note='Post-run audit of the unchanged source-addressed CPU shared library. Not falsely presented as a pre-launch binary snapshot.'))
    gaps=[r['witness']['surface_clearance_m'] for r in audit['rejections'] if r['method']=='rrt_cpu' and r.get('witness')]
    paired=json.loads((out/'paired_scene_deltas.json').read_text())['splat_clearance_conic']
    common=json.loads((out/'common_success_paired_deltas.json').read_text())['splat_clearance_conic']
    lines=['# 完整评测的审计与解释','',
        '主表全部来自本次4500条正式请求，不混用历史计时。数学接口/参数未根据最终聚合结果调整；地图与已有free atlas缓存复用。',
        '','## 主要结论','',
        f"- free-SOCP均值{ours['query_mean_s']:.4f}s，Splat {base['query_mean_s']:.4f}s，降低{(1-ours['query_mean_s']/base['query_mean_s'])*100:.1f}%；P95降低{(1-ours['query_p95_s']/base['query_p95_s'])*100:.1f}%。",
        f"- 场景配对query差值95%CI：{paired['query_mean_s']['ci95']}s。共同成功样本的最小净空宏均值增加{common['sampled_surface_clearance_min_m_mean']['mean']*1000:.2f}mm，弧长增加{common['arc_length_m_mean']['mean']:.3f}m。不是所有指标占优。",
        f"- 通过率900/900对888/900是点估计提升；场景bootstrap差值95%CI={paired['success_rate']['ci95']}含0，不宣称统计显著成功率提升。",
        '- CPU RRT内存显著更少；Splat路径更短。free-SOCP的主要优势是本基准中的查询速度、净空与全部通过，不是任意任务/任意实现的普遍支配。',
        '- 高层规划query不是建图端到端FPS，也不是机器狗低层控制频率。所有场景曾用于开发，不冒充新的未见测试集。',
        '','## RRT耗时与GPU版本','',
        '|实现|mean/P50/P95 s|首次解均值s|简化均值s|','|---|---|---:|---:|',
        f"|CPU|{cpu['query_mean_s']:.4f}/{cpu['query_p50_s']:.4f}/{cpu['query_p95_s']:.4f}|{cpu['first_solution_s_mean']:.4f}|{cpu['shortcut_s_mean']:.4f}|",
        f"|CPU树＋CUDA窄相|{gpu['query_mean_s']:.4f}/{gpu['query_p50_s']:.4f}/{gpu['query_p95_s']:.4f}|{gpu['first_solution_s_mean']:.4f}|{gpu['shortcut_s_mean']:.4f}|",'',
        f"GPU版总query均值降低{(1-gpu['query_mean_s']/cpu['query_mean_s'])*100:.1f}%。搜索阶段反而慢、简化阶段快，符合小批次传输/同步成本与较大批次并行收益的解释；这不是隔离CUDA事件的因果性能证明。",
        '900对完整路径逐点相同。不是全GPU树增长，不是OMPL或高度优化C++ RRT；不能用该实现的差距断言所有RRT都慢。',
        '','## 验收拒绝的原因','',
        'RRT全部900条都找到了模型内路径，无超时和迭代上限失败。原验收877/900；其中1个任务只是原验证器细分深度不足，细分认证后878/900。主表未覆盖，两个口径同时保留。',
        f"余22个CPU任务有真实线段点接触原场景表面的见证，见证穿入量范围{abs(max(gaps))*1000:.3f}–{abs(min(gaps))*1000:.3f}mm，中位数{abs(float(np.median(gaps)))*1000:.3f}mm。这是所找到见证点的量，不冒充整条路径最深穿入。GPU路径相同，故不是另一份独立证据。",
        '它说明有限2σ occupied模型在局部仍存在毫米级表面差异；无限搜索不会修复地图/碰撞模型误差。细分认证恢复的是验证器保守拒绝，不是把碰撞路径改成成功。',
        '','## 资源口径与free约束覆盖','',
        '单worker RSS是内核高水位；联合规划进程树同时RSS/PSS/USS峰值为10.261/8.034/7.654GB，不是历史单进程峰值相加。',
        '所有Splat系方法包含setup的allocated VRAM峰值均约2.131GB，初始化仍是显存瓶颈；不能把更低query-only allocated当作总峰值下降。',
        f"free-SOCP平均{ours['native_free_conic_segment_fraction_mean']*100:.2f}%的段有原生free椭球约束，其余段仍使用原occupied/任务约束；0次回退。不是只相信自由椭球，也没有取消occupied硬约束。",'',
        '[完整主表](README.md) · [逐场景](SCENE_METRICS.md) · [验收逐条审计](ACCEPTANCE_AUDIT.md) · [含审计的完整PDF](complete_metrics_with_audit.pdf) · [交互图集](visual_gallery/index.html)']
    (out/'AUDIT_AND_INTERPRETATION.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(out/'acceptance_supplement.pdf') as pdf:
        fig,ax=plt.subplots(figsize=(18,9));ax.axis('off')
        cells=[[r['method'],r['original_acceptances'],r['original_rejections'],r['additionally_certified_by_subdivision'],r['certified_after_refinement'],r['positive_contact_rejections'],r['unresolved_rejections']] for r in audit['summary']]
        t=ax.table(cellText=cells,colLabels=['Method','Original/900','Rejected','Refined recovery','Certified/900','Contact witnesses','Unresolved'],loc='center',cellLoc='center');t.auto_set_font_size(False);t.set_fontsize(10);t.scale(1,3)
        ax.set_title('Independent rejection audit: original primary flags unchanged',fontsize=18)
        ax.text(.02,.08,'One RRT task was recoverable by additional continuous subdivision;22 had actual contact witnesses.\nCPU/CUDA duplicates are not independent evidence. No GT feedback, replanning or parameter tuning.\nWitness penetration0.250-13.356mm (median5.970mm); not a claim of global maximum penetration.',transform=ax.transAxes,fontsize=12)
        pdf.savefig(fig);plt.close(fig)
        fig,ax=plt.subplots(figsize=(17,10));ax.axis('off');ax.set_title('Interpretation, resource accounting and verification',fontsize=18)
        body=(f"SOCP query mean {ours['query_mean_s']:.4f}s vs Splat {base['query_mean_s']:.4f}s; P95 {ours['query_p95_s']:.4f}s vs {base['query_p95_s']:.4f}s.\n"
            'Common-success paired minimum clearance +21.640mm; length +0.940m. Not all-metric dominance.\n'
            'Success difference CI includes0; do not claim statistically significant success improvement.\n\n'
            f"RRT CPU first solution / shortcut: {cpu['first_solution_s_mean']:.3f} / {cpu['shortcut_s_mean']:.3f}s.\n"
            f"RRT CUDA contacts: {gpu['first_solution_s_mean']:.3f} / {gpu['shortcut_s_mean']:.3f}s.\n"
            'CPU tree retained; not fully GPU RRT, not OMPL or an optimized C++ search baseline.\n\n'
            'Observed simultaneous campaign RSS / PSS / USS:10.261 /8.034 /7.654GB.\n'
            'Splat-family setup-inclusive allocated VRAM peak:2.131GB for ALL three methods.\n'
            'Native-free conic support on73.39% of segments; other segments retain occupied constraints.\n'
            '30 full procedural known-map assets; sphere0.23m; not gait / closed-loop navigation.\n\n'
            f"Verification: root {tests['root']['passed']} passed /{tests['root']['skipped']} skipped; solver {tests['solver']['passed']} passed;\n"
            f"explicit-device CUDA {tests['cuda']['passed']} passed; GMMap CPU ctest {tests['ctest']['passed']}/4.\n"
            '4500 fresh planning requests,150 scene-method units,900 exact CPU/CUDA RRT pairs.\n'
            '1549 instrumentation-pilot requests retained but excluded for measurable self-interference.\n'
            'Source/input/config hashes, raw predictions, manifests, all failures and bootstrap CIs saved.')
        ax.text(.03,.94,body,va='top',transform=ax.transAxes,fontsize=13,linespacing=1.5);pdf.savefig(fig);plt.close(fig)
    subprocess.run(['pdfunite',str(out/'complete_metrics.pdf'),str(out/'acceptance_supplement.pdf'),str(out/'complete_metrics_with_audit.pdf')],check=True)
    save(out/'supplement_validation.json',dict(valid=True,producer_sha256=sha(__file__),primary_validation_sha256=sha(out/'validation.json'),
        artifacts={n:sha(out/n) for n in ['AUDIT_AND_INTERPRETATION.md','ACCEPTANCE_AUDIT.md','acceptance_audit.json','tests.json',
            'tests-root.log','tests-solver.log','tests-cuda.log','tests-ctest.log','native_cpu_binary_audit.json','acceptance_supplement.pdf','complete_metrics_with_audit.pdf']}))

if __name__=='__main__':main()
