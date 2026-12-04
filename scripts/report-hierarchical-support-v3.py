#!/usr/bin/env python3
"""Report exact memory gains separately from a rejected semantic experiment."""
import argparse
import importlib.util
import platform
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gmmapro.outdoor.field_replay import atomic_json,digest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('hierarchy_report',ROOT/'scripts/report-hierarchical-support-development.py')
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
read=h.h.read
OLD=ROOT/'reports/latest/hierarchical_observed_support_v2_20261009'


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    benchmark=read(a.runs/'consensus_benchmark.json')
    if not benchmark['all_labels_and_audit_exact'] or digest(ROOT/'src/gmmapro/outdoor/view_split_language.py')!=benchmark['current_source_sha256']:
        raise ValueError('unvalidated query implementation')
    root=a.runs/'kitti360-consensus';manifest=read(root/'manifest.json');result=read(root/'result.json')
    if manifest['status']!='complete':raise ValueError('incomplete candidate')
    for path,sha in result['sources'].items():
        if digest(path)!=sha:raise ValueError('changed input '+path)
    for path,sha in manifest['code_sha256'].items():
        if digest(path)!=sha:
            if not (Path(path).name=='view_split_language.py' and sha==benchmark['reference_source_sha256']):raise ValueError('unverified code change')
    em=read(root/'evaluation/manifest.json');baseline=read(h.h.REF/'kitti360-0000/evaluation/manifest.json')
    if em['signature']['queries']!=baseline['signature']['queries']:raise ValueError('changed evaluation queries')
    for key in ('aggregate','ap','ap_availability'):
        if digest(em[key]['path'])!=em[key]['sha256']:raise ValueError('changed scores')
    indoor=read(a.runs/'office0-parity/result.json')
    if not indoor['all_local_arrays_exact'] or digest(ROOT/'src/gmmapro/core/observed_surface.py')!=indoor['code_sha256']:raise ValueError('indoor parity changed')
    for path,sha in indoor['source_sha256'].items():
        if digest(path)!=sha:raise ValueError('indoor source changed')
    rows=[r for r in read(OLD/'scene_wise.json') if r['method']!='v2-guard-only']
    rows.append(dict(scene='kitti360-0000',method='v3-consensus-experimental',metrics=h.normalize(result['metrics']),source=str(root)))
    full=read(Path(indoor['evaluation_source'])/'scene_metrics.json')
    rows.append(dict(scene='office0',method='v3-packed-keys',metrics=h.normalize(indoor['metrics'],full),score_reused=True,source=indoor['evaluation_source']))
    memory={}
    for scene in ('office0','kitti360'):
        memory[scene]={}
        for engine in ('tuple','bytes'):
            folder=a.runs/(scene+'-'+engine);m=read(folder/'manifest.json');r=read(folder/'result.json')
            if m['status']!='complete' or not r['logical_state_exact'] or not r['remove_reinsert_update_exact']:raise ValueError('memory parity failed')
            if m['code_sha256']!=digest(ROOT/'src/gmmapro/core/packed_receipts.py') or r['source_sha256']!=digest(r['source']):raise ValueError('memory source changed')
            r['accounted_store_bytes']=sum(r[k] for k in ('key_objects_bytes','dict_container_bytes','row_value_bytes','numeric_capacity_bytes'))
            memory[scene][engine]=r
        if memory[scene]['tuple']['source_sha256']!=memory[scene]['bytes']['source_sha256']:raise ValueError('memory workload mismatch')
    classes=read(OLD/'semantic_classes.json')
    from gmmapro.evaluation.outdoor_full import taxonomy
    tax,_,_=taxonomy('kitti360')
    scores=read(root/'evaluation/aggregate.json')['native-native-0.5m']['all']['semantic']['class_iou']
    classes['kitti360-0000']['v3']=dict(zip([tax[k] for k in sorted(tax)],scores))
    classes['office0']['v3']=dict(classes['office0']['v2'])
    audit=read(a.runs/'semantic_change_audit.json')
    if audit['frames']!=955 or audit['gt_used_by_method']:raise ValueError('diagnostic scope')
    for name,value in [('scene_wise.json',rows),('semantic_classes.json',classes),('memory.json',memory),
            ('semantic_change_audit.json',audit),('consensus_benchmark.json',benchmark),('indoor_parity.json',indoor),
            ('candidate_manifest.json',manifest),('resolved_config.json',read(root/'resolved_config.json'))]:atomic_json(a.output/name,value)
    tests={}
    for name,filename in [('python','tests-final.xml'),('gmmap_cpu','ctest.xml')]:
        path=a.runs/filename;xml=ET.parse(path).getroot();suites=[xml] if xml.tag=='testsuite' else list(xml.iter('testsuite'))
        counts={k:sum(int(s.get(k,0)) for s in suites) for k in ('tests','errors','failures','skipped')}
        if counts['errors'] or counts['failures']:raise ValueError('test failure')
        tests[name]=dict(counts=counts,source=str(path),sha256=digest(path))
    atomic_json(a.output/'validation.json',dict(tests=tests,python=sys.version,platform=platform.platform(),device='CPU; no GPU jobs',
        upstream=read(OLD/'validation_environment.json')['upstream']))
    atomic_json(a.output/'summary.json',dict(status='complete',accepted_engineering_option='receipt_storage=packed_keys',
        semantic_candidate_promoted=False,defaults_unchanged=True,failed_runs=[dict(path=str(p.parent),manifest=read(p)) for p in a.runs.glob('*/manifest.json') if read(p)['status']=='failed'],
        statistics={r['scene']+'/'+r['method']:{k:dict(mean=v,scene_std=0.,seed_std=None,scene_bootstrap_95ci=[v,v],
            n_scenes=1,n_seeds=1,ci_informative=False) for k,v in r['metrics'].items() if v is not None} for r in rows},
        scope='development only: indoor readout parity, outdoor full955 semantic evaluation; no end-to-end online rerun'))
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),layout='constrained')
    for ax,scene in zip(axes,('office0','kitti360')):
        names=['tuple','bytes'];ax.bar([0,1],[memory[scene][n]['accounted_store_bytes']/1e6 for n in names],label='Accounted store')
        ax.bar([2,3],[memory[scene][n]['steady_rss_after_load']/1e6 for n in names],color='#c08040',label='Isolated process RSS')
        ax.set_xticks(range(4),['tuple store','byte store','tuple RSS','byte RSS'],rotation=20)
        ax.set_ylabel('MB (decimal)');ax.set_title(scene);ax.legend()
    h.save(fig,a.output,'memory.png')
    fig,ax=plt.subplots(figsize=(12,4.5),layout='constrained');fields=['instance_miou','ap50','semantic_miou','semantic_fmiou','semantic_instance_ap50']
    selected=[r for r in rows if r['scene']=='kitti360-0000' and r['method'] in ('original','v2','v2-identity-only','v3-consensus-experimental')]
    for j,r in enumerate(selected):ax.bar(np.arange(len(fields))+(j-1.5)*.19,[r['metrics'][k] for k in fields],.18,label=r['method'])
    ax.set_xticks(range(len(fields)),['inst mIoU','AP50','sem mIoU','sem f-mIoU','SI AP50']);ax.legend(fontsize=8);ax.set_title('KITTI-360 0000: semantic consensus does not pass promotion')
    h.save(fig,a.output,'metrics.png')
    fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for ax,scene in zip(axes,('office0','kitti360-0000')):
        data=classes[scene];names=sorted(data['reference'],key=lambda c:abs(data['v3'][c]-data['reference'][c]),reverse=True)[:15]
        for j,key in enumerate(('reference','v2','v3')):ax.barh(np.arange(len(names))+(j-1)*.25,[data[key][c] for c in names],.24,label=key)
        ax.set_yticks(range(len(names)),names);ax.invert_yaxis();ax.set_xlim(0,1);ax.set_title(scene);ax.legend()
    h.save(fig,a.output,'semantic_classes.png')
    fig,ax=plt.subplots(figsize=(11,4.5),layout='constrained')
    names=['pole','traffic sign','sidewalk','terrain','building','road','vegetation']
    for j,key in enumerate(('reverted_v2_harm','reverted_v2_help')):ax.bar(np.arange(len(names))+(j-.5)*.35,[audit['per_class'][n][key] for n in names],.34,label=key)
    ax.set_xticks(range(len(names)),names,rotation=20);ax.legend();ax.set_ylabel('Cumulative valid query samples (not objects)')
    ax.set_title('Consensus veto removes harmful AND helpful semantic changes')
    h.save(fig,a.output,'semantic_veto_audit.png')
    copied={}
    for name in ('office0_ellipsoid_rows.png','kitti360-0000_ellipsoid_rows.png','office0_semantic_qualitative.png'):
        shutil.copy2(OLD/name,a.output/name);copied[name]=dict(source=str(OLD/name),sha256=digest(OLD/name),unchanged_geometry_or_indoor_prediction=True)
    plot_outdoor(root,a.output)
    atomic_json(a.output/'reused_visualizations.json',copied)
    atomic_json(a.output/'historical_baseline_context.json',read(OLD/'historical_baseline_context.json'))
    print(dict(report=str(a.output),semantic_candidate_promoted=False,memory=memory),flush=True)


def plot_outdoor(root,out):
    from gmmapro.evaluation.outdoor_full import taxonomy
    tax,_,mapper=taxonomy('kitti360');manifest=read(Path('/runs/outdoor-baselines-full-v4-20260922/queries/kitti360-0000/manifest.json'))
    index=len(manifest['frames'])//2;frame=manifest['frames'][index]
    with np.load(manifest['packets'][index]['path']) as z:
        xyz=z['query_xyz'];gt=mapper(z['gt_semantic_raw']);valid=z['observed_mask']&z['static_mask']&(z['ranges_m']<=80)&np.isin(gt,list(tax))
    values=[gt]
    for folder in (h.h.REF/'kitti360-0000',Path('/runs/hierarchical-observed-support-v2-20261009/kitti360-both'),root):
        with np.load(folder/f'evaluation/predictions/native/{frame:06d}-0.5m.npz') as z:values.append(z['semantic'])
    xyz=xyz[valid];values=[v[valid] for v in values];ids=np.unique(np.concatenate(values));palette=np.r_[plt.get_cmap('tab20').colors,plt.get_cmap('tab20b').colors]
    selected=np.linspace(0,len(xyz)-1,min(len(xyz),45000),dtype=int)
    fig,axes=plt.subplots(2,2,figsize=(12,10),layout='constrained')
    for ax,v,title in zip(axes.flat,values,('GT','Frozen original','v2 ownership guard','v3 consensus candidate (not promoted)')):
        ax.scatter(xyz[selected,0],xyz[selected,1],c=palette[np.searchsorted(ids,v[selected])],s=.6)
        ax.set_aspect('equal');ax.set_title(title);ax.set_xlabel('world X');ax.set_ylabel('world Y')
    fig.suptitle('KITTI-360 0000 fixed middle query; same coordinates and semantic palette')
    h.save(fig,out,'kitti360-0000_semantic_qualitative.png')


if __name__=='__main__':main()
