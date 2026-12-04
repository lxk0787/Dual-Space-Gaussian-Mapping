#!/usr/bin/env python3
"""Render strictly separated outdoor comparison artifacts from frozen JSONs."""
import argparse,json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from gmmapro.evaluation.semantic_kitti import OFFICIAL_CLASS_NAMES
ROOT=Path(__file__).resolve().parents[1]
SOURCES={
 'OVI':('/runs/deadline-20260912-outdoor-baselines/outdoor-common-ovi-sparse80m-dev100-r2/aggregate.json','ovi_sparse80m/native19/radius-0.5m'),
 'RayFronts':('/runs/outdoor-common-canonical-dev100-r2/aggregate.json','rayfronts_80m/native19/radius-0.5m'),
 'FindAnything':('/runs/outdoor-common-canonical-dev100-r2/aggregate.json','findanything_canonical_80m/native19/radius-0.5m'),
 'NACLIP-3D':('/runs/deadline-20260912-outdoor-baselines/outdoor-common-naclip3d-canonical-dev100-r1/aggregate.json','rayfronts_80m/native19/radius-0.5m'),
 'Trident-3D':('/runs/deadline-20260912-outdoor-baselines/outdoor-common-trident-canonical-dev100-r1/aggregate.json','rayfronts_80m/native19/radius-0.5m'),
 'v51':('/runs/deadline-20260912-outdoor-dev/common-frozen-v51-v56-r1/aggregate.json','v51/native19/radius-0.5m'),
 'v52':('/runs/deadline-20260912-outdoor-dev/common-frozen-v51-v56-r1/aggregate.json','v52/native19/radius-0.5m'),
 'v55':('/runs/deadline-20260912-outdoor-dev/common-frozen-v51-v56-r1/aggregate.json','v55/native19/radius-0.5m'),
 'v56':('/runs/deadline-20260912-outdoor-dev/common-frozen-v51-v56-r1/aggregate.json','v56/native19/radius-0.5m')}
def load(path,key):
 x=json.loads(Path(path).read_text())[key]['all'];return x
def dump(path,x):Path(path).write_text(json.dumps(x,indent=2,sort_keys=True))
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 rows={}
 for name,(path,key) in SOURCES.items():
  if Path(path).is_file(): rows[name]=load(path,key); rows[name]['source']={'path':path,'key':key}
 summary={'scope':'SemanticKITTI08 frames0-99, frozen observed/static retrospective query packets, native19, radius0.5m','not_a_cross_protocol_leaderboard':True,'methods':{},'missing_methods':[n for n in SOURCES if n not in rows]}
 for n,x in rows.items():
  s=x['semantic'];i=x.get('instance');summary['methods'][n]={'fixed19_miou':s['miou_fixed_taxonomy'],'frequency_weighted_iou':s['frequency_weighted_iou'],'mean_accuracy':s['mean_accuracy'],'unknown_fraction':s['unknown_prediction_fraction'],'class_iou':s['class_iou'],'instance':i,'instance_status':x.get('instance_status'),'source':x['source']}
 dump(a.output/'comparison_metrics.json',summary)
 names=list(rows); vals=lambda k:[summary['methods'][n][k] for n in names]
 fig,ax=plt.subplots(figsize=(11,4));z=np.arange(len(names));w=.36;ax.bar(z-w/2,vals('fixed19_miou'),w,label='fixed-19 mIoU');ax.bar(z+w/2,vals('mean_accuracy'),w,label='mAcc');ax.set_xticks(z,names,rotation=30,ha='right');ax.set_ylim(0,max(vals('fixed19_miou')+vals('mean_accuracy'))*1.15);ax.legend();ax.set_title('Matched 80m/100-frame common query (semantic only)');fig.tight_layout();fig.savefig(a.output/'common19_summary.png',dpi=180);plt.close(fig);dump(a.output/'common19_summary_data.json',{n:{k:summary['methods'][n][k] for k in ('fixed19_miou','mean_accuracy','frequency_weighted_iou','unknown_fraction')} for n in names})
 fig,ax=plt.subplots(figsize=(12,6));im=ax.imshow(np.array([summary['methods'][n]['class_iou'] for n in names]),aspect='auto',vmin=0,vmax=1,cmap='viridis');ax.set_yticks(range(len(names)),names);ax.set_xticks(range(19),[OFFICIAL_CLASS_NAMES[i] for i in range(1,20)],rotation=45,ha='right');ax.set_xlabel('fixed SemanticKITTI classes (absent classes retained)');ax.set_title('Fixed-19 per-class IoU');fig.colorbar(im,ax=ax,label='IoU');fig.tight_layout();fig.savefig(a.output/'common19_class_iou.png',dpi=180);plt.close(fig);dump(a.output/'common19_class_iou_data.json',{n:summary['methods'][n]['class_iou'] for n in names})
 native=[n for n in names if summary['methods'][n]['instance'] is not None];f1=[summary['methods'][n]['instance']['metrics']['one_to_one_f1_50'] for n in native];mi=[summary['methods'][n]['instance']['matched_instance_miou'] for n in native]
 fig,ax=plt.subplots(figsize=(9,4));z=np.arange(len(native));ax.bar(z-.18,mi,.36,label='matched instance mIoU');ax.bar(z+.18,f1,.36,label='F1@.50');ax.set_xticks(z,native,rotation=25,ha='right');ax.legend();ax.set_title('Native-ID-only common instance diagnostic');fig.tight_layout();fig.savefig(a.output/'common_native_instance.png',dpi=180);plt.close(fig);dump(a.output/'common_native_instance_data.json',{n:summary['methods'][n]['instance'] for n in native})
 hist=json.loads((a.output/'historical_semantickitti_fullscan.json').read_text()) if (a.output/'historical_semantickitti_fullscan.json').is_file() else json.loads((ROOT/'reports/latest/deadline_20260912/outdoor_baselines/historical_semantickitti_fullscan.json').read_text())
 fig,ax=plt.subplots(figsize=(10,4));
 for name,series in hist.items(): ax.plot([r['sequence'] for r in series],[r['semantic_api_miou'] for r in series],marker='o',label=name)
 ax.set_title('Historical SemanticKITTI fullscan family: own API mIoU');ax.set_xlabel('sequence');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(a.output/'historical_sk11_miou.png',dpi=180);plt.close(fig);dump(a.output/'historical_sk11_data.json',hist)
 k=json.loads((ROOT/'reports/latest/outdoor_kitti360_public9_v22/aggregate.json').read_text());dump(a.output/'kitti9_coverage_data.json',k)
 fig,ax=plt.subplots(figsize=(8,4));ax.bar(['v22 voxel\nfull public GT','v22 GMMap\nfull public GT','Ray/NAC/OVI\nhistorical partial drives'],[9,9,3]);ax.set_ylim(0,9.8);ax.set_ylabel('drives with results (frame scopes differ)');ax.set_title('KITTI-360 coverage, not a same-protocol accuracy table');fig.tight_layout();fig.savefig(a.output/'kitti360_coverage.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
