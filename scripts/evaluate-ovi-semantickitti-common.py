#!/usr/bin/env python3
"""Score an OVI native surface against frozen common SemanticKITTI packets."""
import argparse,json,sys,importlib.util
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from gmmapro.evaluation.outdoor_common import CommonSurfaceEvaluator,OutdoorCommonProtocol,COMMON_TAXONOMY,common_semantic_ids
from gmmapro.evaluation.semantic_kitti import remap_official
spec=importlib.util.spec_from_file_location('common_summary',ROOT/'scripts'/'evaluate-outdoor-common-semantic-dev.py'); module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);summarize=module.summarize
def main():
 p=argparse.ArgumentParser();p.add_argument('--surface',type=Path,required=True);p.add_argument('--queries',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 with np.load(a.surface) as x: engine=CommonSurfaceEvaluator(x['xyz'],x['labels'],x['instance_ids'])
 rows={'native19':[],'common13_secondary':[]}; a.output.mkdir(parents=True)
 for path in sorted(a.queries.glob('*.npz')):
  with np.load(path) as x: packet={k:x[k] for k in x.files}
  raw=packet.pop('gt_semantic_raw'); frame=int(path.stem)
  for name,tax,things,mapping in [('native19',{i:str(i) for i in range(1,20)},tuple(range(1,9)),remap_official),('common13_secondary',COMMON_TAXONOMY,(9,10,11,12,13),lambda z:common_semantic_ids(z,'semantickitti'))]:
   row=engine.evaluate(**packet,gt_semantic=mapping(raw),taxonomy=tax,thing_ids=things,dataset='semantickitti',sequence='08',frame_id=frame,snapshot_last_frame=99,protocol=OutdoorCommonProtocol(temporal_mode='retrospective',max_projection_distance_m=.5),semantic_mapping=mapping)
   rows[name].append(row)
 aggregate={f'ovi_sparse80m/{name}/radius-0.5m':summarize(value,19 if name=='native19' else 13,True) for name,value in rows.items()}
 (a.output/'aggregate.json').write_text(json.dumps(aggregate,indent=2));(a.output/'manifest.json').write_text(json.dumps({'surface':str(a.surface),'queries':str(a.queries),'frames':len(rows['native19']),'native_instances':True,'aggregate':'aggregate.json'},indent=2));print(json.dumps(aggregate,indent=2))
if __name__=='__main__':main()
