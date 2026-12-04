#!/usr/bin/env python3
"""Compare optimized consistency against its frozen scalar implementation."""
import argparse
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from gmmapro.outdoor.field_replay import ReplayReader,atomic_json,digest
from gmmapro.outdoor.field_evidence import FieldConfig
from gmmapro.outdoor.field_backend import FieldBackend,graph_state
from gmmapro.outdoor.ellipsoid_instances import OnlineEllipsoidInstanceGraphConfig


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frames',type=int,default=50)
    args=p.parse_args();root=Path(__file__).resolve().parents[1]
    if args.frames<1:raise ValueError('positive frame count required')
    cfg=json.loads((root/'configs/benchmark/outdoor_projected_consistency_dev_v1.json').read_text())
    sys.path.insert(0,str(Path(cfg['native_build'])/'python'))
    config=FieldConfig.from_mapping(cfg['field'])
    # This committed, locally reviewed implementation is the code that produced
    # the full development predictions. No third-party/untrusted code fetch.
    source=subprocess.check_output(['git','show','bbb6495:src/gmmapro/outdoor/observation_consistency.py'],cwd=root,text=True)
    scope={'__name__':'frozen_observation_consistency'}
    exec(compile(source,'bbb6495:observation_consistency.py','exec'),scope)
    result=dict(schema='consistency_batch_parity_v1',status='running',reference_commit='bbb6495',field=asdict(config),scenes={})
    for scene in ('kitti360-0000','semantickitti-0008'):
        capture=Path(json.loads((Path('/runs/outdoor-field-v1-full-20260929/tasks')/f'capture-{scene}.json').read_text())['output'])
        reader=ReplayReader(capture/'replay');provenance=reader.manifest['provenance']
        graph=OnlineEllipsoidInstanceGraphConfig(**provenance['graph_config'])
        base=FieldBackend(config,graph,provenance['feature_provenance'])
        base.consistency=scope['ObservationConsistency'](config)
        candidate=FieldBackend(config,graph,provenance['feature_provenance'])
        times=[]
        for obs,snapshot,lineage in itertools.islice(reader,args.frames):
            a,ta=base.update(obs,snapshot,lineage);b,tb=candidate.update(obs,snapshot,lineage)
            np.testing.assert_array_equal(a,b)
            assert graph_state(base.graph)==graph_state(candidate.graph)
            assert base.consistency.state()==candidate.consistency.state()
            for key in ta:
                if key.startswith('consistency_') and key!='consistency_s':assert ta[key]==tb[key],key
            times.append(dict(index=obs.index,scalar_s=ta['consistency_s'],batch_s=tb['consistency_s']))
        if len(times)!=args.frames:raise ValueError('incomplete causal prefix')
        result['scenes'][scene]=dict(frames=times,exact_labels_graph_history_and_statistics=True,
            replay_sha256=digest(capture/'replay/manifest.json'))
        atomic_json(args.output,result)
    result['status']='complete';atomic_json(args.output,result)


if __name__=='__main__':main()
