#!/usr/bin/env python3
"""Deterministic native/reference checks on prespecified development scenes."""
import json,time
from pathlib import Path
import numpy as np
from gmmapro.navigation import se3_body
from gmmapro.navigation.contact_native import load_contact
from gmmapro.navigation.ellipsoid_constraints import optimized_contact
from gmmapro.navigation.ground_benchmark import domain_from_packet
from gmmapro.navigation.se3_planner import plan_se3
from gmmapro.navigation.ompl_common import save,sha


class FirstReady(Exception):pass


def main():
    inputs=Path('/runs/navigation-ground-field-v1/inputs');out=Path('/runs/navigation-rrt-native-equivalence-v1')
    scenes=['easy_01_offset_doors','medium_03_pillar_gates','hard_05_warehouse','hard_09_two_storey_switchback']
    native=load_contact();rng=np.random.default_rng(2910);pairs=[];maxerr=0.;mismatch=0
    for i in range(2000):
        x=rng.normal(size=(3,3));y=rng.normal(size=(3,3));a=x@x.T+.002*np.eye(3);b=y@y.T+.002*np.eye(3);d=rng.normal(size=3)
        q=optimized_contact(d,a,b);d*=np.sqrt((1+1e-8+[-1e-7,1e-7][i%2])/q['value']);q=optimized_contact(d,a,b);r=native(d,a,b)
        maxerr=max(maxerr,abs(q['value']-r['value']));mismatch+=((q['value']>1+1e-8)!=(r['value']>1+1e-8));pairs.append((d,a,b))
    times={}
    for name,fn in [('python',optimized_contact),('native',native)]:
        t=time.perf_counter()
        for args in pairs:fn(*args)
        times[name]=time.perf_counter()-t
    results=[]
    for scene in scenes:
        inp=inputs/scene;packet=json.loads((inp/'tasks.json').read_text());domain=domain_from_packet(packet);occ=np.load(inp/'occupied_geometry.npz')
        check=se3_body.SE3Collision(domain.body,occ['means'],occ['covariances']*4);errors=0
        for i in range(100):
            a=domain.sample(rng,False);b=domain.sample(rng,False)
            if i%2:b[:3]=a[:3]+(b[:3]-a[:3])*.02
            se3_body.optimized_contact=optimized_contact;p=check(a,b)
            se3_body.optimized_contact=native;q=check(a,b)
            errors+=p!=q
        task=packet['tasks'][0];capture={}
        def first(path,details):capture.update(path=path,details=details);raise FirstReady()
        try:plan_se3(task['start'],task['goal'],check,domain,seed=0,timeout=None,max_iterations=None,rotate=False,on_first_solution=first)
        except FirstReady:pass
        reference=Path('/runs/navigation-ground-rrt-uncapped-smoke-v1/workers')/scene/'ground_rrt_uncapped/first-0-00.json'
        old=json.loads(reference.read_text());equal=np.array_equal(capture['path'],old['path'])
        row=dict(scene=scene,swept_edges=100,swept_decision_mismatches=errors,first_path_bitwise_equal=equal,
                 native_first=capture['details'],reference_first=old['details'],input_sha=sha(inp/'occupied_geometry.npz'))
        results.append(row);print(row,flush=True)
        assert errors==0 and equal,row
    assert mismatch==0
    save(out/'audit.json',dict(pair_cases=2000,max_contact_value_error=maxerr,contact_decision_mismatches=mismatch,
        timing_s=times,scenes=results,cpp_sha256=native.source_sha256,library_sha256=native.library_sha256,
        source_sha256=sha(__file__),note='Agreement on tested cases, not a universal floating-point equivalence proof'))


if __name__=='__main__':main()
