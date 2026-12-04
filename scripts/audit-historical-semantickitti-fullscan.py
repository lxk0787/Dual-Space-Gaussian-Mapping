#!/usr/bin/env python3
"""Write a machine-readable, non-pooled historical SemanticKITTI ledger."""
import argparse, hashlib, json
from pathlib import Path
RUNS={
 'v22_gmmap':('/runs/semantickitti-v22-public-full','/runs/semantickitti-v22-seq08-gmmap-final/seq08/seed-0/scene_metrics.json','gmmap'),
 'v30_compact_naradio_gmmap':('/runs/semantickitti-v30-compact-naradio-public11',None,'gmmap'),
 'historical_rayfronts':('/runs/semantickitti-rayfronts-public-full','/runs/semantickitti-rayfronts-seq08-full/seq08/evaluation/metrics.json',None)}
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out={}
 for name,(root,extra,key) in RUNS.items():
  rows=[]
  for metric in sorted(Path(root).glob('seq*/**/'+('scene_metrics.json' if key else 'metrics.json'))):
   x=json.loads(metric.read_text());x=x[key] if key else x; seq=metric.parts[-3] if key else metric.parts[-3]
   manifest=metric.parent/'manifest.json' if key else metric.parents[1]/'manifest.json';m=json.loads(manifest.read_text());n=len(m.get('selected_frames',())) or x.get('frames')
   rows.append({'sequence':seq,'frames':n,'semantic_api_miou':x['semantic_official']['miou'],'instance_scan_macro_f1_50':x['instance_official_scan_macro']['one_to_one_f1_50'],'metrics_sha256':digest(metric),'metric_path':str(metric)})
  if extra:
   x=json.loads(Path(extra).read_text());x=x[key] if key else x; mp=Path(extra).parent/'manifest.json' if key else Path(extra).parents[1]/'manifest.json';m=json.loads(mp.read_text());rows.append({'sequence':'seq08','frames':len(m.get('selected_frames',())) or x.get('frames'),'semantic_api_miou':x['semantic_official']['miou'],'instance_scan_macro_f1_50':x['instance_official_scan_macro']['one_to_one_f1_50'],'metrics_sha256':digest(extra),'metric_path':extra})
  out[name]=sorted(rows,key=lambda z:z['sequence'])
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2,sort_keys=True));print(json.dumps({k:len(v) for k,v in out.items()}))
if __name__=='__main__':main()
