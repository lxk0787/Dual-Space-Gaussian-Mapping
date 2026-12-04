#!/usr/bin/env python3
"""Rerun both Splat arms; reuse FOCI only after relevant-code equivalence proof."""
import ast
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
from gmmapro.navigation.ompl_common import save,sha

ROOT=Path(__file__).resolve().parents[1]
OLD=Path('/runs/navigation-paper-dense-v2')
NEW=Path('/runs/navigation-paper-dense-v3')
PIN='3297e5a'


def old_text(path):return subprocess.check_output(['git','show',PIN+':'+path],cwd=ROOT,text=True)


def node(text,name):
    return ast.dump(next(x for x in ast.parse(text).body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name==name),include_attributes=False)


def main():
    NEW.mkdir(parents=True,exist_ok=True)
    functions={'scripts/run-ompl-native-method.py':['foci_planner','main'],
        'src/gmmapro/navigation/paper_task_contract.py':['adapt_foci_solver','adapt_foci_planner']}
    for path,names in functions.items():
        for name in names:assert node(old_text(path),name)==node((ROOT/path).read_text(),name),(path,name)
    exact=['src/gmmapro/navigation/free_support_bias.py','src/gmmapro/navigation/foci_solver_adapter.py','src/gmmapro/navigation/ompl_common.py']
    for path in exact:assert old_text(path)==(ROOT/path).read_text(),path
    script_hash=hashlib.sha256(old_text('scripts/run-ompl-native-method.py').encode()).hexdigest()
    cfg=json.loads((OLD/'matrix_config.json').read_text());cfg['workspace_correction']=True;cfg['foci_reuse_source']=str(OLD)
    sources={}
    for name in cfg['scenes']:
        for method in ['foci','foci_free']:
            src=OLD/'methods'/name/method/'results.json';d=json.loads(src.read_text())
            assert d['complete'] and len(d['rows'])==60 and d['manifest']['script_sha256']==script_hash
            for key,h in d['manifest']['input_hashes'].items():assert sha(OLD/'scenes'/name/key)==h
            out=NEW/'methods'/name/method;out.mkdir(parents=True,exist_ok=True)
            if not (out/'results.json').exists():(out/'results.json').symlink_to(src)
            sources[name+'/'+method]=dict(path=str(src),sha256=sha(src))
    for name in ['scenes','coverage_audit.json','map_contract_diagnostic.json']:
        if not (NEW/name).exists():(NEW/name).symlink_to(OLD/name)
    save(NEW/'matrix_config.json',cfg)
    save(NEW/'foci_reuse_receipt.json',dict(equivalent=True,pinned_source_commit=PIN,verified_functions=functions,unchanged_full_modules=exact,sources=sources,
        reason='Only Splat corridor workspace clipping changed. FOCI constructor, query driver, solver adaptations, free seed adapter, independent validator and exact map/task inputs verified unchanged.'))
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2')
    def run(name,method):
        out=NEW/'methods'/name/method;out.mkdir(parents=True,exist_ok=True)
        cmd=['/data/external/navigation_benchmarks/splatplan-env/bin/python',str(ROOT/'scripts/run-ompl-native-method.py'),'--scene',str(NEW/'scenes'/name),'--out',str(out),'--method',method,'--task-contract']
        with (out/'worker.log').open('w') as log:r=subprocess.run(cmd,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        row=dict(scene=name,method=method,returncode=r.returncode,command=cmd);save(out/'job_status.json',row);return row
    status=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for f in as_completed([pool.submit(run,s,m) for s in cfg['scenes'] for m in ['splat','splat_free']]):
            status.append(f.result());save(NEW/'matrix_status.json',status);print(status[-1],flush=True)


if __name__=='__main__':main()
