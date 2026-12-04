#!/usr/bin/env python3
"""Preserve native GT smoke outcomes, including failure and zero-object gate."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/latest/findanything_native_gt"
BASE=Path("/runs/findanything-native-gt-smoke")


def main():
    runs={name:json.loads((BASE/name/"manifest.json").read_text()) for name in ("runtime-r1","runtime-r2")}
    good=runs["runtime-r2"]
    assert runs["runtime-r1"]["status"]=="failed"
    assert good["status"]=="complete" and not good["failures"]
    assert all(command["returncode"]==0 for command in good["commands"])
    assert good["environment"]["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
    for run in runs.values():
        for entry in run["commands"]:
            assert record(entry["log"]["path"])["sha256"]==entry["log"]["sha256"]
    for item in good["artifacts"]:
        assert record(item["path"])["sha256"]==item["sha256"]
    timing=list(csv.DictReader((BASE/"runtime-r2/native/timing.csv").open()))
    assert [int(row["integrated_observations"]) for row in timing]==[1,2]
    assert all(int(row["objects"])==0 for row in timing)
    data=json.loads((BASE/"input-r3/input.json").read_text())
    OUT.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(13,5.2))
    for column, frame in enumerate(data["frames"]):
        image=cv2.cvtColor(cv2.imread(frame["rgb_path"]),cv2.COLOR_BGR2RGB)
        depth=np.fromfile(frame["depth_path"],"<f4").reshape(image.shape[:2])
        axes[0,column].imshow(image); axes[0,column].set_title(f"Input RGB / frame {frame['frame_id']}")
        shown=np.ma.masked_where(depth<=0,depth)
        palette=plt.get_cmap("turbo").copy(); palette.set_bad("black")
        axes[1,column].imshow(shown,cmap=palette,vmin=0,vmax=80,interpolation="nearest")
        axes[1,column].set_facecolor("black")
        axes[1,column].set_title(f"Sparse LiDAR camera-z / valid {(depth>0).mean():.1%}; not stereo depth")
    for ax in axes.ravel(): ax.axis("off")
    fig.suptitle("FindAnything native smoke INPUT audit — 2 frames, zero output objects, no accuracy claim")
    fig.tight_layout(); fig.savefig(OUT/"input_depth_audit.png",dpi=130); plt.close(fig)
    report={"schema":"findanything-gt-smoke-report-v1","runs":runs,"timing":timing,
        "input_manifest":record(BASE/"input-r3/input.json"),"runtime_completed":True,
        "accuracy_comparison_ready":False,"reason":"zero objects; sparse LiDAR is not paper FoundationStereo input",
        "failures_preserved":["runtime-r1 wrong CUDA ordinal selected sm120",
                              "input YAML indentation; input-r2 unsupported YAML alias"],
        "tests":{"python_integration_and_ovi_passed":688,"skipped":1,"cpu_ctest_passed":3}}
    (OUT/"smoke_summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    (OUT/"README.md").write_text("""# FindAnything 原生 GT 输入：两帧运行验收

**原生网络与积分已跑通；准确率对比尚未就绪。** 2026-09-11，SemanticKITTI08
frame0/1，GT pose，original eSAM + 官方 CLIP + 未替换的 ObjectMap/积分核。
上游 GT 分支 `2268d3e`，原版分支保留；无 SLAM/IMU/回环估计。

| 运行 | 输入检查 | CPU积分契约 | 真实网络/积分 | 对象 |
|---|---|---|---|---:|
| r1 | 通过 | 通过 | 失败：新wrapper误用CUDA ordinal | — |
| r2（GPU UUID） | 通过 | 通过 | 通过，2帧恰好各积分1次 | 0 |

r2 network+input / integration：frame0 `.10412/.07394s`，frame1
`1.69007/.06677s`。含模型warmup/导出9.81s；两帧不能推断实时吞吐。
对象数为0，不能生成有效原生实例对比表，也不写成 GMMap 胜过 FindAnything。
论文使用 FoundationStereo 稠密深度/10m，本次是80m稀疏LiDAR投影坐标smoke。
其最少有效像素/深度覆盖门控是需要进一步检查的因素，不擅自放松基线阈值。

输入图中黑色为无深度，不是未显示的已建模表面：

![RGB与稀疏深度](input_depth_audit.png)

[完整机器可读记录](smoke_summary.json)；[实现边界与复现命令](../../../docs/23_FindAnything因果GT输入与原生运行.md)。
原始产物 `/runs/findanything-native-gt-smoke/`，旧失败与旧输入均保留。
验证：688 passed、1 skipped；GMMap CPU ctest 3/3。
""")
    manifest={"generator":record(__file__),"artifacts":[record(p) for p in sorted(OUT.iterdir())
        if p.is_file() and p.name!="manifest.json"]}
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(OUT)


if __name__=="__main__": main()
