#!/usr/bin/env python3
"""Aggregate the deadline OVO-to-OVI18 NYU40 adapter run without pooling it.

OVO uses its official ScanNet20 frontend; this script reports its mapped NYU40
outputs separately from the native OVI rows and records class support.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/latest/deadline_20260912/indoor'
SCENES=['scene0011_00','scene0011_01','scene0050_00','scene0050_01','scene0050_02','scene0084_00','scene0084_01','scene0084_02','scene0168_00','scene0168_01','scene0168_02','scene0231_00','scene0231_01','scene0231_02','scene0378_00','scene0378_01','scene0378_02','scene0518_00']
METRICS=['instance_miou','instance_ap25','instance_ap50','instance_ap75',
         'semantic_miou','semantic_fmiou','semantic_macc',
         'semantic_instance_ap25','semantic_instance_ap50','semantic_instance_ap_all']

def load(path): return json.loads(Path(path).read_text())
def stats(values):
    a=np.asarray(values,float); rng=np.random.default_rng(20260912)
    if not a.size or not np.isfinite(a).all():
        raise ValueError('Cannot aggregate missing or nonfinite scene metrics')
    means=rng.choice(a,(20000,len(a)),replace=True).mean(1)
    return {'mean':float(a.mean()),'std_across_scenes':float(a.std(ddof=1)),'scene_bootstrap_95_ci':[float(x) for x in np.quantile(means,[.025,.975])],'n':len(a)}
def main():
    roots={s: ROOT/f'/runs/deadline-20260912-indoor/ovo_scannet_ovi18_nyu40_default5_r1/{s}/scene_metrics.json' for s in ['scene0011_00','scene0050_00','scene0231_00','scene0378_00','scene0518_00']}
    roots['scene0050_01']=ROOT/'/runs/deadline-20260912-indoor/ovo_scannet_ovi18_nyu40_scene0050_01_r3/scene_metrics.json'
    for s in SCENES:
        if s not in roots: roots[s]=ROOT/f'/runs/deadline-20260912-indoor/ovo_scannet_ovi18_nyu40_remaining12_r1/{s}/scene_metrics.json'
    ovo={s:load(p) for s,p in roots.items()}
    v25=load(ROOT/'reports/latest/indoor_ovi_protocol_v25/scene_wise.json')['scannet_ovi18_nyu40']
    native={m:{r['scene']:r for r in rows if r['seed']==0} for m,rows in v25.items()}
    native_detail={m:{scene:load(row['source']) for scene,row in by_scene.items()} for m,by_scene in native.items()}
    rows=[]
    for s in SCENES:
        r={'scene':s,'ovo_adapted':ovo[s]['metrics'],'ovi_tsdf':native['ovi_tsdf'][s]['metrics'],'gmmap_v25':native['indoor_online_v25'][s]['metrics']}
        rows.append(r)
    aggregate={name:{metric:stats([r[name][metric] for r in rows]) for metric in METRICS} for name in ('ovo_adapted','ovi_tsdf','gmmap_v25')}
    paired={name:{metric:stats([r['ovo_adapted'][metric]-r[name][metric] for r in rows]) for metric in METRICS} for name in ('ovi_tsdf','gmmap_v25')}
    payload={'protocol':'OVO official ScanNet20 frontend adapted to OVI18 selected RGB-D/pose frames and OVI NYU40 evaluator; not ScanNet200 and not a same-frontend representation ablation','coverage':{'ovo_adapted':'18/18 deterministic seed0','ovi_tsdf':'18/18 seed0 reference','gmmap_v25':'18/18 seed0 reference'},'class_coverage':{'ovo_frontend_output':'20 reduced classes plus background mapped to NYU40; absent NYU40 classes remain prediction label 0','ovi_evaluator':'NYU40'},'scenes':rows,'aggregate':aggregate,'paired_ovo_minus':paired,'raw_paths':{s:str(p) for s,p in roots.items()}}
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'ovo18_adapted_aggregate.json').write_text(json.dumps(payload,indent=2)+'\n')
    # paired plot
    fig,ax=plt.subplots(figsize=(15,5)); x=np.arange(len(METRICS)); w=.25
    for i,name in enumerate(('ovo_adapted','ovi_tsdf','gmmap_v25')): ax.bar(x+(i-1)*w,[aggregate[name][m]['mean'] for m in METRICS],w,label=name)
    ax.set_xticks(x,METRICS,rotation=30,ha='right'); ax.set_ylabel('scene macro mean'); ax.legend(); ax.set_title('OVI18-NYU40, seed 0: different frontends, identical evaluation'); fig.tight_layout(); fig.savefig(OUT/'01_ovo18_paired_metrics.png',dpi=180); plt.close(fig)
    # coverage
    fig,ax=plt.subplots(figsize=(8,2)); ax.barh(['OVO adapted','OVI TSDF','GMMap v25'],[18,18,18],color=['#9467bd','#1f77b4','#2ca02c']); ax.set_xlim(0,18); ax.set_xlabel('successful scene seed-0 cells / 18'); fig.tight_layout(); fig.savefig(OUT/'02_ovo18_coverage.png',dpi=180); plt.close(fig)
    # all-scene semantic per-class delta heatmap, common class names only
    labels=sorted({k for s in SCENES for k in ovo[s].get('semantic_per_class',{})} & {k for s in SCENES for k in native_detail['ovi_tsdf'][s].get('semantic_per_class',{})})
    mat=np.array([[ovo[s]['semantic_per_class'][c]['iou']-native_detail['ovi_tsdf'][s]['semantic_per_class'][c]['iou'] if c in ovo[s]['semantic_per_class'] and c in native_detail['ovi_tsdf'][s].get('semantic_per_class',{}) else np.nan for c in labels] for s in SCENES])
    fig,ax=plt.subplots(figsize=(max(10,len(labels)*.28),7)); im=ax.imshow(mat,aspect='auto',vmin=-1,vmax=1,cmap='coolwarm'); ax.set_yticks(range(len(SCENES)),SCENES,fontsize=7); ax.set_xticks(range(len(labels)),labels,rotation=90,fontsize=6); ax.set_title('semantic IoU: OVO-adapted minus OVI TSDF (NYU40 evaluator; unsupported classes blank)'); fig.colorbar(im,ax=ax,label='IoU delta'); fig.tight_layout(); fig.savefig(OUT/'03_ovo18_per_class_all_scene_delta.png',dpi=180); plt.close(fig)
if __name__=='__main__': main()
