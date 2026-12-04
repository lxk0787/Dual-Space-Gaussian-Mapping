#!/usr/bin/env python3
"""Read-only re-load audit of all native maps, source/task units and free evidence."""
import json,sys,os,platform,importlib.metadata,argparse
from pathlib import Path
import numpy as np
from gmmapro.backends.gmmap_instance import load_native_module
from gmmapro.navigation.ompl_common import save,sha

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/navigation-narrow-v1'));args=p.parse_args()
ROOT=args.root;native=load_native_module();rows=[]
for source in sorted((ROOT/'inputs').iterdir()):
    if not (source/'tasks.json').exists():continue
    packet=json.loads((source/'tasks.json').read_text());meta=json.loads((source/'manifest.json').read_text())
    mapper=native.InstanceMap(native.MapConfig());mapper.load(str(source/'map.gmmap'))
    counts={};excluded={};roundtrip={}
    for flag,name in [(True,'occupied'),(False,'free')]:
        components=mapper.query_components(np.full(3,-1e4,np.float32),np.full(3,1e4,np.float32),flag)
        exported=np.load(source/(name+'_geometry.npz'));ids=set(exported['component_ids'].tolist())
        valid={x['component_id'] for x in components if x['covariance_factor_valid']}
        allids={x['component_id'] for x in components}
        assert ids<=allids,(source.name,name,'export identity missing from serialized map')
        # A near-singular float covariance may change Cholesky-valid status
        # after native binary serialization. Do not silently replace the frozen
        # factor-derived SPD export used by EVERY planner. Record the mismatch.
        roundtrip[name]=dict(exported_but_reload_invalid=sorted(int(i) for i in ids-valid),reload_valid_not_exported=sorted(int(i) for i in valid-ids))
        assert np.all(np.linalg.eigvalsh(exported['covariances'])>0),(source.name,name,'non-SPD exported shape')
        if not flag:assert all(not x.get('instance_evidence') for x in components),(source.name,'free semantic evidence')
        counts[name]=len(components);excluded[name]=[int(x['component_id']) for x in components if not x['covariance_factor_valid']]
    if packet.get('original_task_source'):
        original=json.loads(Path(packet['original_task_source']).read_text())
        assert original['coordinate_mode']=='normalized','legacy coordinate conversion required'
        assert all(t.get('setup_failure') is None for t in original['tasks_by_seed']['0'])
    rows.append(dict(scene=source.name,native_map_sha256=sha(source/'map.gmmap'),total_components=counts,invalid_covariance_excluded_ids=excluded,
        body_axes=packet['body_axes'],units=meta.get('units'),free_has_no_instance_evidence=True,tasks=len(packet['tasks']),roundtrip_validity=roundtrip))
packages={}
for package in ['numpy','scipy','torch','cvxpy','clarabel','open3d']:
    try:packages[package]=importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:packages[package]=None
save(ROOT/'input_audit.json',dict(scenes=len(rows),rows=rows,all_free_without_instance_evidence=True,native_binding_sha256=sha(native.__file__),
    environment=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),cpu_count=os.cpu_count(),allowed_cpus=sorted(os.sched_getaffinity(0)),packages=packages)))
print('Audited',len(rows),'native maps; invalid covariance exclusions',sum(len(v) for r in rows for v in r['invalid_covariance_excluded_ids'].values()))
