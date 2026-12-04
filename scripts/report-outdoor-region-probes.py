#!/usr/bin/env python3
"""Validated frontend-only three-dataset comparison; never a 3D baseline table."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def record(path):
    path=Path(path)
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--runs',type=Path,default=Path('/runs/outdoor-shared-20260914'))
    p.add_argument('--output',type=Path,default=Path('reports/latest/outdoor_shared_v71'))
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    datasets=('semantickitti','kitti360','tartanground');encoders=('dense_b32','shared_b16','siglip')
    results={};sources=[];failures=[]
    for dataset in datasets:
        rows={}
        for encoder in encoders:
            path=a.runs/f'probe-{dataset}-{encoder}'/'manifest.json'
            row=json.loads(path.read_text())
            if row['status']!='complete':raise ValueError(f'incomplete probe: {path}')
            if len(row['frames'])!=10:raise ValueError('expected exactly10 preregistered frames')
            if encoder!=encoders[0]:
                reference=rows[encoders[0]]
                assert row['selected_frames']==reference['selected_frames']
                assert row['target_ids']==reference['target_ids'] and row['prompts']==reference['prompts']
                for left,right in zip(row['frames'],reference['frames']):
                    for key in ('gt_hash','query_selection_hash','points','rgb','proposals','query_sources'):
                        if left[key]!=right[key]:raise ValueError(f'non-comparable {dataset}: {key}')
            for error in row.get('failure_history',[]):failures.append(dict(dataset=dataset,encoder=encoder,phase='evaluation_retry',error=error))
            rows[encoder]=row;sources.append(record(path))
        results[dataset]=rows
    failed_log=a.runs/'proposals-kitti360.log'
    if failed_log.exists():failures.append(dict(phase='proposal_adapter_initialization',error='Kitti360Dataset has no public image_path; fixed to dataset image_dir, retried in r2',log=record(failed_log)))
    out=dict(scope='Three registered development scenes, 10 frames each; region-encoder diagnostic ONLY; not complete online3D pipelines',
        results=results,sources=sources,failures=failures,gt_used_for_inference=False,
        seed_std=None,scene_bootstrap95=None,macro_across_datasets=None,
        no_pool_reason='Different datasets, target taxonomies and native GT sampling; one scene each, no test statistics')
    (a.output/'region_probe_scene_wise.json').write_text(json.dumps(out,indent=2)+'\n')
    fig,axes=plt.subplots(3,1,figsize=(17,12))
    for ax,dataset in zip(axes,datasets):
        rows=results[dataset];matrix=np.array([rows[e]['metrics']['class_iou'] for e in encoders])
        im=ax.imshow(matrix,vmin=0,vmax=1,aspect='auto',cmap='viridis')
        ax.set_yticks(range(3));ax.set_yticklabels(encoders)
        ax.set_xticks(range(matrix.shape[1]));ax.set_xticklabels(rows[encoders[0]]['target_names'],rotation=60,ha='right',fontsize=8)
        ax.set_title(dataset+': same masks, RGB and GT queries; no confidence threshold')
        for y in range(3):
            for x in range(matrix.shape[1]):ax.text(x,y,f'{matrix[y,x]:.2f}',ha='center',va='center',fontsize=7,color='white' if matrix[y,x]<.5 else 'black')
        fig.colorbar(im,ax=ax,label='Per-class IoU (frontend only)')
    fig.tight_layout();fig.savefig(a.output/'region_probe_per_class.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4));x=np.arange(3)
    for j,e in enumerate(encoders):
        axes[0].bar(x+(j-1)*.24,[results[d][e]['metrics']['fixed_taxonomy_miou'] for d in datasets],.24,label=e)
        axes[1].bar(x+(j-1)*.24,[results[d][e]['latency_after_first_mean_s'] for d in datasets],.24,label=e)
    for ax in axes:ax.set_xticks(x);ax.set_xticklabels(datasets);ax.legend()
    axes[0].set_ylabel('Fixed native-taxonomy frontend mIoU');axes[1].set_ylabel('Seconds/frame excluding first call, no FastSAM')
    fig.tight_layout();fig.savefig(a.output/'region_probe_accuracy_latency.png',dpi=160);plt.close(fig)
    lines=['# 三数据集区域语义前端对照','',
        '只有前端诊断，不是三个数据集的完整实例/语义GMM评测，不与RayFronts/OVI的完整建图分数混排。每数据集一个登记开发场景10帧，所有模型同RGB、同FastSAM区域、同词表、同GT查询；完整类别分母，区域外为unknown。','',
        '| Dataset / scene | Encoder | semantic mIoU | f-mIoU | mAcc | after-first s/frame |',
        '|---|---|---:|---:|---:|---:|']
    for dataset in datasets:
        for encoder in encoders:
            r=results[dataset][encoder];m=r['metrics']
            lines.append(f"| {dataset}/{r['sequence']} | {encoder} | {m['fixed_taxonomy_miou']:.5f} | {m['frequency_weighted_iou']:.5f} | {m['mean_accuracy']:.5f} | {r['latency_after_first_mean_s']:.4f} |")
    lines+=['','## 解释与边界','',
        '- 对象优先级统一为proposal质量；不混用不同模型的softmax/sigmoid阈值。此诊断有意隔离描述方式，不等于已接入完整OVI或v71线上语义融合。',
        '- SigLIP复用本机室内google/siglip-large-patch16-384，batch8单个紧裁剪掩膜，背景0.45；不是OVI的三尺度×背景/无背景六裁剪，也没有执行OVI多视角融合。不能据此说SigLIP普遍不适合室外。',
        '- dense_b32是既有NACLIP式B32 patch pooling；shared_b16使用原生B16滑窗，同次前向产生局部类别与对象描述。二者不是只换权重、保持处理完全不变的模型排名。',
        '- 当前真实运行支持共享B16作为更简洁候选；它不需要另一个B32模型。但v71仍保留B0结构先验，因此只是语义视觉编码器3→2，不是单模型，更不是端到端10Hz。',
        '- SemanticKITTI08：0..90 step10；KITTI3600000：0:243:11中前10个可用帧；TartanGround Downtown：0..990 step110。明确使用开发场景，不选GT容易的帧。Tartan固定32类不能和另外两个19类直接求平均。',
        '- 三个数据集均按80m欧氏传感器距离筛选。KITTI360使用native static PLY可见查询，SK使用native LiDAR静态可见查询，Tartan使用valid RGBD像素；无Tartan持久3D实例GT，不报伪实例指标。',
        '- KITTI掩膜路径错误与第一次评估缺失kitti360Scripts路径均保留。后者直接复用已存预测CPU续评；本轮无新权重/数据下载，无全数据集重跑。',
        '', '## 为什么不直接再加一个网络','',
        'SigLIP原生接口输出图像/文本描述，不自动解决像素定位。SigLIP2增强dense features也不意味着已有无训练的像素分类头。可以统一对象语言空间，但须重建对象库且审计crop/patch读出，不直接拼不同模型的向量。',
        '[SigLIP官方模型接口](https://huggingface.co/google/siglip-large-patch16-384)、[SigLIP2论文](https://arxiv.org/abs/2502.14786)。',
        'SED的实际forward复用CLIP层级dense特征，调用分割头；当前main代码还显式关闭sliding_window并固定768输入。这说明仅看README配置不足以确定宽幅图像处理。[SED源码](https://github.com/xb534/SED/blob/main/sed/sed_model.py)。',
        'SAN把mask预测和CLIP识别结合；更适合作为单套开放词汇分割适配候选，而非简单替换region CLS。[SAN源码](https://github.com/MendelXu/SAN/blob/main/san/model/san.py)。',
        'YOLOE官方文本流程先set_classes/get_text_pe，再预测区域；这很适合检测/实例候选，但仍需实测道路、树干、parking等完整stuff/part词表覆盖，不能从检测FPS推断本任务mIoU。[YOLOE源码](https://github.com/THU-MIG/yoloe/blob/main/predict_text_prompt.py)。',
        '这些源码审计不等于本轮已运行SED/SAN/YOLOE；本轮不下载大模型、不新增依赖污染现有环境。','']
    (a.output/'REGION_PROBES.md').write_text('\n'.join(lines))


if __name__=='__main__':main()
