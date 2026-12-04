#!/usr/bin/env python3
"""Paired same-device timing on the four predeclared development scenes only."""
import argparse,importlib.util,json,os,pickle,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from gmmapro.navigation.ground_benchmark import domain_from_packet
from gmmapro.navigation.ompl_common import save,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',required=True);a=p.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==a.gpu
    import torch
    torch.set_num_threads(1)
    repo=Path(__file__).resolve().parents[1];spec=importlib.util.spec_from_file_location('free_equations',repo/'scripts/run-free-equations-navigation.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    methods=['splat_ground','splat_ground_free_corridor']+list(mod.VARIANTS)
    scenes=['easy_01_offset_doors','medium_03_pillar_gates','hard_05_warehouse','hard_09_two_storey_switchback'];rows=[];warm=[]
    for scene in scenes:
        inp=Path('/runs/navigation-ground-field-v1/inputs')/scene;packet=json.loads((inp/'tasks.json').read_text());domain=domain_from_packet(packet);occ=np.load(inp/'occupied_geometry.npz');plans={}
        for method in methods:
            args=SimpleNamespace(scene=scene,method=method,inputs=inp.parent,root=Path('/runs/navigation-free-equations-timing-v1'),metric_weight=.001)
            if method in mod.VARIANTS:query,state=mod.make_planner(args,occ,domain,None)
            else:
                atlas=None
                if method!='splat_ground':
                    with (Path('/runs/navigation-ground-full-v1/atlas')/scene/'atlas.pkl').open('rb') as f:atlas=pickle.load(f)
                query,state=mod.reference.make_planner(args,occ,domain,atlas)
            plans[method]=query;t=packet['tasks'][0];tick=time.perf_counter();query(np.array(t['start']),np.array(t['goal']));warm.append(dict(scene=scene,method=method,seconds=time.perf_counter()-tick))
        for repeat in range(3):
            for task in packet['tasks'][:2]:
                offset=(2*repeat+task['task'])%len(methods);order=methods[offset:]+methods[:offset]
                for position,method in enumerate(order):
                    tick=time.perf_counter();path,spans,details=plans[method](np.array(task['start']),np.array(task['goal']))
                    rows.append(dict(scene=scene,task=task['task'],repeat=repeat,method=method,position=position,query_s=time.perf_counter()-tick,
                        path_length_m=float(np.linalg.norm(np.diff(path[:,:3],axis=0),axis=1).sum()),equations=details.get('equations'),spans_sha256=__import__('hashlib').sha256(spans.tobytes()).hexdigest()))
        print('timed',scene,flush=True)
    out=Path('/runs/navigation-free-equations-timing-v1');save(out/'timing.json',dict(rows=rows,warmups=warm,gpu=a.gpu,torch=torch.__version__,
        source_sha256=sha(__file__),note='Same GPU sequential cyclic method ordering, equal warmups, shared server not exclusive. Query timing only; primary physical results are in the full benchmark.'))


if __name__=='__main__':main()
