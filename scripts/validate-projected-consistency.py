#!/usr/bin/env python3
"""Paired causal smoke gate, not a prefix scored on a future final surface."""
import argparse
from dataclasses import replace, asdict
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time
import numpy as np
from gmmapro.outdoor.field_backend import FieldBackend, graph_state
from gmmapro.outdoor.field_evidence import FieldConfig
from gmmapro.outdoor.field_replay import ReplayReader, atomic_json, digest
from gmmapro.outdoor.ellipsoid_instances import OnlineEllipsoidInstanceGraphConfig


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frames',type=int,default=50)
    p.add_argument('--scenes',nargs='+',default=['kitti360-0000','semantickitti-0008'])
    p.add_argument('--config',type=Path,default=Path('configs/benchmark/outdoor_projected_consistency_dev_v1.json'))
    args=p.parse_args()
    if args.frames < 1: raise ValueError('positive frame count required')
    resolved=json.loads(args.config.read_text());sys.path.insert(0,str(Path(resolved['native_build'])/'python'))
    config=FieldConfig.from_mapping(resolved['field']);args.output.mkdir(parents=True,exist_ok=False)
    root=Path('/runs/outdoor-field-v1-full-20260929');code=Path(__file__).resolve().parents[1]
    report=dict(schema='projected_consistency_smoke_v1',status='running',accuracy_evaluated=False,
        resolved_field=asdict(config),config_sha256=digest(args.config),scenes={},failures=[],
        sources={str(f.relative_to(code)):digest(f) for f in (
            Path(__file__).resolve(),code/'src/gmmapro/outdoor/observation_consistency.py',
            code/'src/gmmapro/core/gaussian_projection.py',code/'src/gmmapro/outdoor/field_backend.py')})
    for scene in args.scenes:
        try:
            path=Path(json.loads((root/'tasks'/('capture-'+scene+'.json')).read_text())['output'])/'replay'
            reader=ReplayReader(path)
            graph=OnlineEllipsoidInstanceGraphConfig(**reader.manifest['provenance']['graph_config'])
            feature=reader.manifest['provenance']['feature_provenance']
            base,candidate=[FieldBackend(c,graph,feature) for c in (replace(config,observation_consistency=False),config)]
            rows=[]
            for obs,snapshot,lineage in itertools.islice(reader,args.frames):
                t=time.perf_counter();a,ra=base.update(obs,snapshot,lineage);ta=time.perf_counter()-t
                t=time.perf_counter();b,rb=candidate.update(obs,snapshot,lineage);tb=time.perf_counter()-t
                # Frontend audit branch is unchanged; candidate only reweights
                # separate field evidence. No label oracle enters either path.
                assert graph_state(base.legacy)==graph_state(candidate.legacy)
                rows.append(dict(frame_id=obs.frame_id,points=len(a),changed=int(np.count_nonzero(a!=b)),
                    control_s=ta,candidate_s=tb,diagnostics=rb,labels_sha256=hashlib.sha256(b.tobytes()).hexdigest()))
                if (obs.index+1)%10==0: print(scene,obs.index+1,rows[-1]['changed'],rb.get('consistency_matched'),flush=True)
            if len(rows)!=args.frames: raise ValueError('incomplete selected frame prefix')
            candidate.save(args.output/scene/'candidate_map')
            restored=FieldBackend.load(args.output/scene/'candidate_map')
            assert restored.consistency.state()==candidate.consistency.state()
            np.testing.assert_array_equal(restored.decode(obs.points)[0],candidate.decode(obs.points)[0])
            report['scenes'][scene]=dict(frames=rows,source_sha256=digest(path/'manifest.json'),
                history_json_bytes=len(json.dumps(candidate.consistency.state()).encode()),resume_exact=True)
        except Exception as error:
            report['failures'].append(dict(scene=scene,error=repr(error)))
        atomic_json(args.output/'smoke.json',report)
    report['status']='failed' if report['failures'] else 'complete'
    atomic_json(args.output/'smoke.json',report)
    if report['failures']: raise SystemExit(str(report['failures']))


if __name__=='__main__':main()
