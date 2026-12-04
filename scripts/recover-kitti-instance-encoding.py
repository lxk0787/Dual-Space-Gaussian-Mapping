#!/usr/bin/env python3
"""Repair only contiguous mask serialization in a failed cached evaluation.

Keep the failed directory intact. No mapping, GT queries, kNN, masks, labels,
scores or semantic result are changed; raw instance IDs are an arbitrary
namespace and only their file-format encoding is compacted.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
from gmmapro.outdoor.findanything_gt_input import record

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    a=p.parse_args();old=a.run/'evaluation';out=a.run/'evaluation_repaired'
    if out.exists():raise FileExistsError(out)
    original=json.loads((old/'scene_metrics.json').read_text())
    if original['status']!='failed' or 'instance official evaluation failed' not in str(original['failures']):
        raise ValueError('only the recorded instance adapter failure can be recovered')
    command_record=json.loads((old/'instance_command.json').read_text())
    if 'Number of masks does not match' not in command_record['stdout']:raise ValueError('unexpected failure')
    source=old/'official_predictions/instance';target=out/'official_predictions/instance'
    target.mkdir(parents=True)
    files=sorted(source.glob('*.npy'))
    if len(files)!=44:raise ValueError('all 44 projected windows required')
    audited=[]
    for path in files:
        masks=np.load(path);positive=np.unique(masks[masks>0])
        labels=path.with_suffix('.txt').read_text()
        if len(positive)!=len(labels.splitlines()):raise ValueError('mask/label cardinality differs: cannot recover losslessly')
        lut=np.zeros(int(masks.max())+1,np.uint16)
        lut[positive]=np.arange(1,len(positive)+1,dtype=np.uint16)
        compact=lut[masks]
        # A one-to-one sorted relabel, preserving the background and every mask.
        assert np.array_equal(compact==0,masks==0)
        inverse=np.r_[np.uint16(0),positive]
        assert np.array_equal(inverse[compact],masks)
        np.save(target/path.name,compact)
        (target/path.with_suffix('.txt').name).write_text(labels)
        audited.append(dict(source=record(path),result=record(target/path.name),instances=len(positive),old_max=int(masks.max())))
    shutil.copyfile(source/'ground_truth_windows.txt',target/'ground_truth_windows.txt')
    command=[sys.executable,str(ROOT/'scripts/run-kitti360-official-instance-eval.py'),
        '--dataset-root','/data/datasets/kitti360','--predictions-root',str(target),
        '--ground-truth-list',str(target/'ground_truth_windows.txt'),'--export-dir',str(target/'eval'),'--quiet']
    done=subprocess.run(command,text=True,capture_output=True)
    (out/'instance_command.json').write_text(json.dumps(dict(command=command,returncode=done.returncode,stdout=done.stdout,stderr=done.stderr),indent=2)+'\n')
    if done.returncode:raise RuntimeError('repaired official evaluation failed')
    result=dict(original,status='complete',failures=[],recovered_failure=original['failures'],
        instance_eval=json.loads(done.stdout),instance_encoding_repair=audited)
    (out/'scene_metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    proof=dict(status='complete',source_manifest=record(a.run/'manifest.json'),
        original_failure=record(old/'scene_metrics.json'),repaired_evaluation=record(out/'scene_metrics.json'),
        metrics_root=str(out),scope='Bijective mask relabel only; all other predictions, GT, evaluation code and scores unchanged',source=record(__file__))
    (a.run/'evaluation_recovery.json').write_text(json.dumps(proof,indent=2)+'\n')


if __name__=='__main__':main()
