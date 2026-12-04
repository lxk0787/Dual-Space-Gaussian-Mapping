#!/usr/bin/env python3
"""Run unchanged official online mapping, with real-sensor publication only."""
import argparse,json,runpy,sys
from pathlib import Path
from gmmapro.real_capture.mapping import validate_sensor_mapping_manifest
from gmmapro.real_capture.publication import install
from gmmapro.real_capture.io import sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--sensor-input-manifest',type=Path,required=True)
    p.add_argument('--upstream-entrypoint',type=Path,required=True);a,rest=p.parse_known_args()
    def value(flag):
        if flag not in rest:raise ValueError('Missing frozen sensor input flag '+flag)
        return rest[rest.index(flag)+1]
    data_root=Path(value('--data_folder'));scene=value('--scene_num')
    if value('--dataset')!='scannet_nyu' or scene!='indoor':raise ValueError('Not a registered real indoor scene')
    scope=validate_sensor_mapping_manifest(a.sensor_input_manifest,scenes=[scene],data_root=data_root,
        start=int(value('--start')),end=int(value('--end')),step=int(value('--step')),stop_after='mapping')
    expected=Path(__file__).resolve().parents[1]/'third_party/OVI-MAP/scripts/panoptic_mapping_.py'
    if a.upstream_entrypoint.resolve()!=expected:raise ValueError('Unexpected mapping entrypoint')
    scope.update(upstream_entrypoint_sha256=sha256(expected),publication_adapter_sha256=sha256(__file__))
    sys.path.insert(0,str(expected.parent))
    from backend_runtime import BackendRuntime
    install(BackendRuntime,scope)
    sys.argv=[str(expected)]+rest
    runpy.run_path(str(expected),run_name='__main__')


if __name__=='__main__':main()
