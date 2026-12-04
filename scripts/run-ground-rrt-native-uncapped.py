#!/usr/bin/env python3
"""Same RRT/search/recursive certificates, explicit native scalar contact kernel.

No deadline/iteration cap. Results are separate from the Python reference run.
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from gmmapro.navigation.contact_native import load_contact
from gmmapro.navigation.ompl_common import save
from gmmapro.navigation import se3_body

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('ground_rrt_uncapped_runner',ROOT/'scripts/run-ground-rrt-uncapped.py')
runner=importlib.util.module_from_spec(spec);sys.modules[spec.name]=runner;spec.loader.exec_module(runner)
reference_worker=runner.worker
CONTACT=None


def native_worker(job):
    global CONTACT
    if CONTACT is None:CONTACT=load_contact()
    se3_body.optimized_contact=CONTACT
    return reference_worker(job)


if __name__=='__main__':
    if '--root' not in sys.argv:sys.argv.extend(['--root','/runs/navigation-ground-rrt-native-uncapped-v1'])
    root=Path(sys.argv[sys.argv.index('--root')+1]);root.mkdir(parents=True,exist_ok=True)
    kernel=load_contact()
    meta=dict(formula='original optimized Minkowski, same eigenvalue bounds and 1e-8 acceptance margin',
        implementation='Eigen LDLT + bounded golden maximization, 100 reductions / 1e-12 bracket',
        cpp_sha256=kernel.source_sha256,library_sha256=kernel.library_sha256,library=kernel.library_path,
        compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0])
    path=root/'native_kernel.json'
    if path.exists():assert json.loads(path.read_text())==meta
    else:save(path,meta)
    runner.SOURCES.extend(['scripts/run-ground-rrt-native-uncapped.py','src/gmmapro/navigation/contact_native.py','src/gmmapro/navigation/contact_native.cpp'])
    runner.worker=native_worker
    runner.main()
