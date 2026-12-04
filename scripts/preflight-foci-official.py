#!/usr/bin/env python3
"""Fail closed before expensive official FOCI runs; never substitute MUMPS."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import os

PROBE = '''import json, casadi as c
x=c.MX.sym("x")
s=c.nlpsol("official_ma27_probe","ipopt",{"x":x,"f":(x-1)**2},
 {"ipopt.linear_solver":"ma27","ipopt.print_level":0,"print_time":False})
r=s(x0=0)
print("FOCI_MA27_PROBE="+json.dumps({"success":bool(s.stats().get("success",False)),
 "status":s.stats().get("return_status"),"solution":float(r["x"]),"casadi":c.__version__}))
'''


def validated_probe(output,returncode):
    import math
    for line in reversed(output.splitlines()):
        if line.startswith('FOCI_MA27_PROBE='):
            result=json.loads(line.split('=',1)[1]);value=result.get('solution',float('nan'))
            return bool(returncode==0 and result.get('success') and math.isfinite(value) and abs(value-1)<1e-5),result
    return False,dict(status='missing_probe_result')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--python',default='/data/external/navigation_benchmarks/foci-env/bin/python')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--timeout',type=float,default=90)
    args=p.parse_args();up=Path('/data/external/navigation_references/foci')
    solver=up/'foci/optim/solvers.py'
    if '"ipopt.linear_solver": "ma27"' not in solver.read_text():raise RuntimeError('unexpected official source')
    record=dict(upstream_commit=subprocess.check_output(['git','-C',str(up),'rev-parse','HEAD'],text=True).strip(),
        solver_source_sha256=hashlib.sha256(solver.read_bytes()).hexdigest(),python=args.python,
        required_solver='ma27',substitution_allowed=False,scope='CPU dependency gate only; not a full FOCI evaluation')
    try:
        r=subprocess.run([args.python,'-u','-c',PROBE],capture_output=True,text=True,timeout=args.timeout,
            env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES=''))
        ok,details=validated_probe(r.stdout,r.returncode)
        record.update(ready=ok,probe=details,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)
    except subprocess.TimeoutExpired:
        record.update(ready=False,probe=dict(status='dependency_probe_timeout'),timeout_s=args.timeout)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.out.exists():raise ValueError('refuse overwrite existing preflight artifact')
    args.out.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2));sys.exit(0 if record['ready'] else 2)


if __name__=='__main__':main()
