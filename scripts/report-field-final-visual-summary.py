#!/usr/bin/env python3
"""Render a hash-tracked visual supplement from a completed field audit.

This script never recomputes scores or reads full-map point clouds.  Its strict
qualitative panel reads only six fixed query packets.  It keeps native and CC26
identities separate and never pools runtime rows across execution families.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from gmmapro.outdoor.field_replay import atomic_json, digest
from gmmapro.evaluation.outdoor_full import taxonomy


SEEDS = (0, 1, 2)
METRICS = ('semantic_miou', 'ap50')
RANGES = ('0-10m', '10-20m', '20-40m', '40-80m')
METHOD_ORDER = ('selected', 'OVI', 'RayFronts', 'NACLIP-3D', 'Trident-3D', 'ConceptFusion')
IDENTITIES = ('native', 'cc26')
CORE_MAP_FILES = ('map.gmmap','instance_appearance.npz','object_language_bank.npz',
    'semantic_local_modes.npz','semantic_region_seeds.npz','semantic_regions.npz','semantic_table.npz')
CORE_SERIALIZED_KEYS = dict(zip(CORE_MAP_FILES,('native_map_serialized','instance_appearance_serialized',
    'object_language_bank_serialized','semantic_local_modes_serialized','semantic_region_seeds_serialized',
    'semantic_regions_serialized','semantic_table_serialized')))
FIELD_PACKAGE_FILES = ('field_geometry.npz','field_language_bank.npz','field_modes.npz',
    'field_query.npz','field_resume.json','field_statistics.json')


def read(path):
    return json.loads(Path(path).read_text())


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)


def source(path):
    path = Path(path)
    return dict(path=str(path.resolve()), sha256=digest(path))


def verified_read(receipt, sources):
    if not receipt:return None
    path = Path(receipt.get('path', ''))
    if not path.is_file() or receipt.get('sha256') != digest(path):
        raise ValueError('runtime source hash/path mismatch: ' + str(path))
    sources[str(path.resolve())] = source(path)
    return read(path)


def audit_inputs(audit, report):
    audit, report = Path(audit), Path(report)
    required = [audit/'completeness.json', audit/'full_cohort.json', report/'scene_wise.json']
    missing = [str(path) for path in required if not path.is_file()]
    if missing:raise ValueError('missing required audited inputs: ' + repr(missing))
    completeness = read(required[0])
    if completeness.get('status') != 'complete':
        raise ValueError('audit completeness is not complete')
    expected = completeness.get('report_scene_wise_sha256')
    if expected != digest(required[2]):raise ValueError('frozen scene_wise hash differs from audit')
    sources = {str(path.resolve()): source(path) for path in required}
    runtime_path = audit/'runtime.json'
    runtime = read(runtime_path) if runtime_path.is_file() else dict(rows=[])
    if runtime_path.is_file():sources[str(runtime_path.resolve())] = source(runtime_path)
    return completeness, read(required[1]), read(required[2]), runtime, sources


def full_cohort_rows(groups, ranges=('all',)):
    rows=[]
    for group in groups:
        if (group.get('vocabulary') != 'native' or group.get('radius_m') != .5
                or group.get('range') not in ranges):continue
        metrics={entry['metric']:entry.get('full_cohort') for entry in group.get('metrics',[])}
        row={key:group.get(key) for key in ('dataset','method','identity','range')}
        for metric in METRICS:
            value=metrics.get(metric)
            row[metric]=(value.get('mean') if isinstance(value,dict) and finite(value.get('mean')) else None)
            row[metric+'_ci95']=(value.get('ci95') if isinstance(value,dict) else None)
        rows.append(row)
    return rows


def scene_rows(rows):
    grouped=defaultdict(dict)
    for row in rows:
        if (row.get('vocabulary')!='native' or row.get('radius_m')!=.5
                or row.get('range')!='all' or row.get('identity') not in IDENTITIES
                or row.get('method') not in METHOD_ORDER):continue
        key=(row.get('dataset'),row.get('scene'),row.get('method'),row.get('identity'))
        grouped[key][row.get('seed')]=row.get('metrics',{})
    result=[]
    for key,seeds in sorted(grouped.items()):
        record=dict(zip(('dataset','scene','method','identity'),key),expected_seeds=list(SEEDS))
        for metric in METRICS:
            values=[seeds.get(seed,{}).get(metric) for seed in SEEDS]
            record[metric]=(float(np.mean(values)) if all(finite(value) for value in values) else None)
            record[metric+'_missing_seeds']=[seed for seed,value in zip(SEEDS,values) if not finite(value)]
        result.append(record)
    return result


def runtime_key(classification, scene, seed):
    pooling=(classification or {}).get('pooling_key')
    if pooling is None:return 'N/A-unpoolable:' + str(scene) + ':s' + str(seed)
    return '|'.join((f"support={pooling.get('support_engine')}",
        f"capture={pooling.get('capture_regions')}",f"replay={pooling.get('replay_capture')}",
        f"family={pooling.get('runtime_family')}",f"hash={pooling.get('runtime_family_sha256')}"))


def limited_file_stats(directory, names):
    """Stat an explicit allowlist only; never recurse into a run or cache tree."""
    directory=Path(directory);records={}
    for name in names:
        path=directory/name
        if path.is_file():
            value=path.stat();records[name]=dict(path=str(path.resolve()),bytes=value.st_size,
                mtime_ns=value.st_mtime_ns)
        else:records[name]=None
    return records


def bytes_for(records, name):
    record=records.get(name)
    return record.get('bytes') if isinstance(record,dict) else None


def sum_if_complete(records):
    values=[bytes_for(records,name) for name in records]
    return sum(values) if values and all(value is not None for value in values) else None


def runtime_rows(payload, sources):
    result=[]
    for row in payload.get('rows',[]):
        metrics=verified_read(row.get('scene_metrics.json'),sources)
        export=verified_read(row.get('field_export.json'),sources)
        metrics_receipt=row.get('scene_metrics.json') or {};metrics_path=Path(metrics_receipt.get('path',''))
        run=metrics_path.parent if metrics_path.is_file() else None
        gmmap=metrics.get('gmmap',{}) if isinstance(metrics,dict) else {}
        serialized=gmmap.get('serialized',{}) if isinstance(gmmap.get('serialized',{}),dict) else {}
        memory=gmmap.get('memory',{}) if isinstance(gmmap.get('memory',{}),dict) else {}
        statistics=gmmap.get('statistics',{}) if isinstance(gmmap.get('statistics',{}),dict) else {}
        files=export.get('files',{}) if isinstance(export,dict) else {}
        valid_files=(isinstance(files,dict) and set(files)==set(FIELD_PACKAGE_FILES)
                     and all(isinstance(value,int) and not isinstance(value,bool)
                     and value>=0 for value in files.values()))
        reported_field=sum(files.values()) if valid_files else None
        core_stats=limited_file_stats(run/'maps/gmmap',CORE_MAP_FILES) if run is not None else {}
        field_stats=limited_file_stats(run/'field_map',FIELD_PACKAGE_FILES) if run is not None else {}
        exact_core=sum_if_complete(core_stats);exact_field=sum_if_complete(field_stats)
        core_complete=(exact_core is not None if run is not None else None)
        field_complete=(exact_field is not None if run is not None else None)
        exact_combined=(exact_core+exact_field if exact_core is not None and exact_field is not None else None)
        declared=serialized.get('field_artifact_bytes')
        per_file_match={name:(bytes_for(field_stats,name)==files.get(name)
            if bytes_for(field_stats,name) is not None and valid_files else None) for name in FIELD_PACKAGE_FILES}
        core_declared=dict(map_gmmap=serialized.get('native_map_serialized'),
            total_without_object_language_bank=serialized.get('total_serialized'),
            total_with_object_language_bank=serialized.get('total_with_object_language_bank'))
        core_file_match={name:(bytes_for(core_stats,name)==serialized.get(key)
            if bytes_for(core_stats,name) is not None and finite(serialized.get(key)) else None)
            for name,key in CORE_SERIALIZED_KEYS.items()}
        core_without_bank=(exact_core-bytes_for(core_stats,'object_language_bank.npz')
            if exact_core is not None else None)
        record=dict(scene=row.get('scene'),seed=row.get('seed'),status=row.get('status'),
            runtime_classification=row.get('runtime_classification'),
            runtime_group=runtime_key(row.get('runtime_classification'),row.get('scene'),row.get('seed')),
            export_manifest_file_bytes=files if valid_files else None,
            field_export_manifest_scope_valid=(valid_files if export is not None else None),
            core_allowlist_complete=core_complete,field_allowlist_complete=field_complete,
            physical_scope=dict(
                core_map_language='only the seven allowlisted direct files under maps/gmmap',
                field_package='only the six field_export-declared files under field_map',
                excluded='publications, replay, predictions/raw_predictions, logs, evaluation and caches',
                combined_note=('core plus field package physical storage; overlapping capability is stored twice '
                               'and this is not a theoretical minimum map size')),
            physical_core_map_language_files=core_stats,
            physical_field_package_files=field_stats,
            physical_core_map_language_bytes=exact_core,
            physical_field_package_bytes=exact_field,
            physical_combined_core_and_field_bytes=exact_combined,
            physical_field_query_bytes=bytes_for(field_stats,'field_query.npz'),
            physical_field_resume_archive_bytes=bytes_for(field_stats,'field_resume.json'),
            reported_field_export_bytes=reported_field,
            exact_field_artifact_bytes=exact_field,
            declared_field_artifact_bytes=declared if finite(declared) else None,
            field_export_per_file_match=per_file_match,
            field_artifact_byte_match=(exact_field==declared==reported_field
                if exact_field is not None and finite(declared) and reported_field is not None else None),
            declared_core_map_language_bytes=core_declared,
            core_serialized_per_file_match=core_file_match,
            core_map_file_match=(bytes_for(core_stats,'map.gmmap')==core_declared['map_gmmap']
                if bytes_for(core_stats,'map.gmmap') is not None and finite(core_declared['map_gmmap']) else None),
            core_without_language_match=(core_without_bank==core_declared['total_without_object_language_bank']
                if core_without_bank is not None and finite(core_declared['total_without_object_language_bank']) else None),
            core_with_language_match=(exact_core==core_declared['total_with_object_language_bank']
                if exact_core is not None and finite(core_declared['total_with_object_language_bank']) else None),
            combined_physical_match=(exact_combined==serialized.get('total_with_field_artifacts')
                if exact_combined is not None and finite(serialized.get('total_with_field_artifacts')) else None),
            serialized_accounting={key:value for key,value in serialized.items() if finite(value)},
            logical_memory_accounting={key:value for key,value in memory.items() if finite(value)},
            measured_process_peak_rss_bytes=(row.get('measured_process_peak_rss_bytes')
                if finite(row.get('measured_process_peak_rss_bytes')) else None),
            measured_torch_peak_allocated_bytes=(row.get('measured_torch_peak_allocated_bytes')
                if finite(row.get('measured_torch_peak_allocated_bytes')) else None),
            full_process_gpu_peak_vram_bytes=None,end_to_end_fps=None,
            occupied_components=(statistics.get('occupied_components')
                if finite(statistics.get('occupied_components')) else None),
            free_components=(statistics.get('free_components')
                if finite(statistics.get('free_components')) else None))
        result.append(record)
    return result


def plot_or_na(ax, xs, ys, label, **kwargs):
    keep=[i for i,value in enumerate(ys) if finite(value)]
    missing=[i for i,value in enumerate(ys) if not finite(value)]
    if keep:ax.plot([xs[i] for i in keep],[ys[i] for i in keep],label=label,**kwargs)
    else:ax.plot([],[],label=label,**kwargs)
    if missing:ax.scatter([xs[i] for i in missing],[0]*len(missing),marker='x',s=16,color='.55')


def plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def dataset_figure(rows, path):
    plt=plotting();datasets=sorted({row['dataset'] for row in rows});fig,axes=plt.subplots(
        max(1,len(datasets)),4,figsize=(18,4*max(1,len(datasets))),squeeze=False)
    for r,dataset in enumerate(datasets):
        for c,(identity,metric) in enumerate((('native','semantic_miou'),('native','ap50'),
                                               ('cc26','semantic_miou'),('cc26','ap50'))):
            ax=axes[r,c];subset={(row['method']):row for row in rows
                if row['dataset']==dataset and row['identity']==identity and row['range']=='all'}
            methods=[method for method in METHOD_ORDER if method in subset]
            values=[subset[method].get(metric) for method in methods]
            ax.bar(np.arange(len(methods)),[value if finite(value) else 0 for value in values],color='#3973ac')
            for i,value in enumerate(values):
                if not finite(value):ax.text(i,.01,'N/A',ha='center',rotation=90)
            ax.set_xticks(np.arange(len(methods)),methods,rotation=35,ha='right');ax.set_ylim(0,1)
            ax.set_title(f'{dataset} / {identity} / {metric}');ax.grid(axis='y',alpha=.2)
    if not datasets:axes[0,0].text(.5,.5,'N/A: no complete full-cohort rows',ha='center')
    fig.suptitle('Full cohort only; native and CC26 are separate conditions')
    fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)


def scene_figure(rows, path):
    plt=plotting();datasets=sorted({row['dataset'] for row in rows});fig,axes=plt.subplots(
        max(1,len(datasets))*2,2,figsize=(16,5*max(1,len(datasets))),squeeze=False)
    for d,dataset in enumerate(datasets):
        for i,identity in enumerate(IDENTITIES):
            for c,metric in enumerate(METRICS):
                ax=axes[d*2+i,c];subset=[row for row in rows if row['dataset']==dataset and row['identity']==identity]
                scenes=sorted({row['scene'] for row in subset});index={scene:j for j,scene in enumerate(scenes)}
                for method in METHOD_ORDER:
                    values={row['scene']:row.get(metric) for row in subset if row['method']==method}
                    if values:plot_or_na(ax,list(range(len(scenes))),[values.get(scene) for scene in scenes],method,marker='o',ms=3)
                ax.set_xticks(range(len(scenes)),scenes,rotation=55,ha='right',fontsize=7);ax.set_ylim(0,1)
                ax.set_title(f'{dataset} / {identity} / {metric}');ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=2)
    if not datasets:axes[0,0].text(.5,.5,'N/A: no per-scene rows',ha='center')
    fig.suptitle('Per-scene three-seed mean; gray x marks N/A (no available-case substitution)')
    fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)


def distance_figure(rows, path):
    plt=plotting();datasets=sorted({row['dataset'] for row in rows});fig,axes=plt.subplots(
        max(1,len(datasets))*2,2,figsize=(14,4.5*max(1,len(datasets))),squeeze=False)
    for d,dataset in enumerate(datasets):
        for i,identity in enumerate(IDENTITIES):
            for c,metric in enumerate(METRICS):
                ax=axes[d*2+i,c];subset=[row for row in rows if row['dataset']==dataset and row['identity']==identity]
                for method in METHOD_ORDER:
                    values={(row['range']):row.get(metric) for row in subset if row['method']==method}
                    if values:plot_or_na(ax,list(range(len(RANGES))),
                        [values.get(scope) for scope in RANGES],method,marker='o')
                ax.set_xticks(range(len(RANGES)),RANGES);ax.set_ylim(0,1);ax.grid(alpha=.2)
                ax.set_title(f'{dataset} / {identity} / {metric}');ax.legend(fontsize=7,ncol=2)
    if not datasets:axes[0,0].text(.5,.5,'N/A: no distance-band rows',ha='center')
    fig.suptitle('Full-cohort distance bands; gray x marks N/A (no available-case substitution)')
    fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)


def runtime_figure(rows, path):
    plt=plotting();display=sorted(rows,key=lambda row:(row['runtime_group'],row['scene'],row['seed']))
    fig,axes=plt.subplots(3,1,figsize=(max(14,len(display)*.32),12),sharex=True);x=np.arange(len(display))
    byte_series=(('physical_core_map_language_bytes','core map + language'),
        ('physical_field_package_bytes','field-only package'),('physical_field_query_bytes','field query subset'),
        ('physical_field_resume_archive_bytes','field resume/archive subset'),
        ('physical_combined_core_and_field_bytes','physical combined (dual storage)'))
    width=.16
    for offset,(key,label) in enumerate(byte_series):
        values=[row.get(key) for row in display]
        axes[0].bar(x+(offset-2)*width,[value/(1<<20) if finite(value) else 0 for value in values],
            width=width,label=label)
        missing=[i for i,value in enumerate(values) if not finite(value)]
        if missing:axes[0].scatter(np.asarray(missing)+(offset-2)*width,[0]*len(missing),marker='x',color='.3')
    axes[0].set_ylabel('actual stat bytes (MiB)');axes[0].legend(fontsize=7,ncol=3)
    rss=[row['measured_process_peak_rss_bytes'] for row in display]
    accounted=[row['logical_memory_accounting'].get('total_accounted') for row in display]
    for values,label,marker in ((rss,'measured process peak RSS','o'),(accounted,'logical accounted memory','x')):
        keep=[i for i,value in enumerate(values) if finite(value)]
        axes[1].scatter(keep,[values[i]/(1<<30) for i in keep],label=label,marker=marker)
        missing=[i for i,value in enumerate(values) if not finite(value)]
        if missing:axes[1].scatter(missing,[0]*len(missing),marker='x',color='.55')
    axes[1].set_ylabel('GiB (not an RSS decomposition)')
    if axes[1].get_legend_handles_labels()[0]:axes[1].legend()
    axes[1].grid(alpha=.2)
    occupied=[row['occupied_components'] for row in display];free=[row['free_components'] for row in display]
    axes[2].bar(x,[value if finite(value) else 0 for value in occupied],label='occupied')
    axes[2].bar(x,[value if finite(value) else 0 for value in free],
        bottom=[value if finite(value) else 0 for value in occupied],label='free')
    missing_components=[i for i,(a,b) in enumerate(zip(occupied,free)) if not finite(a) or not finite(b)]
    if missing_components:axes[2].scatter(missing_components,[0]*len(missing_components),marker='x',color='.3')
    axes[2].set_ylabel('Gaussian components');axes[2].legend()
    labels=[f"{row['scene']}:s{row['seed']}\n{row['runtime_group']}" for row in display]
    axes[2].set_xticks(x,labels,rotation=90,fontsize=5)
    if not display:
        for ax in axes:ax.text(.5,.5,'N/A: measured runtime/map accounting unavailable',ha='center')
    fig.suptitle('Rows remain separate; runtime families and capture/transfer modes are never pooled')
    fig.savefig(path,dpi=160,bbox_inches='tight');plt.close(fig)


def balanced_indices(is_free, maximum=1200):
    is_free=np.asarray(is_free,dtype=bool);parts=[]
    for value in (False,True):
        found=np.flatnonzero(is_free==value);count=min(len(found),maximum//2)
        if count:parts.append(found[np.linspace(0,len(found)-1,count,dtype=int)])
    return np.sort(np.concatenate(parts)) if parts else np.empty(0,dtype=int)


def ellipsoid_sources(root, scenes, runtime, sources):
    result=[]
    runtime_lookup={(row.get('scene'),row.get('seed')):row for row in runtime}
    for dataset in sorted({row.get('dataset') for row in scenes if row.get('dataset')}):
        candidates=sorted({row['scene'] for row in scenes if row.get('dataset')==dataset})
        for scene in candidates:
            task_path=Path(root)/'tasks'/f'map-{scene}-s0.json'
            if not task_path.is_file():continue
            task=read(task_path)
            if task.get('status')!='complete' or not task.get('output'):continue
            ellipsoid=Path(task['output'])/'raw_predictions/gmmap_ellipsoids.npz'
            if ellipsoid.is_file():
                runtime_row=runtime_lookup.get((scene,0),{})
                sources[str(task_path.resolve())]=source(task_path);sources[str(ellipsoid.resolve())]=source(ellipsoid)
                result.append(dict(dataset=dataset,scene=scene,seed=0,path=str(ellipsoid),
                    runtime_group=runtime_row.get('runtime_group','N/A-unclassified'),
                    classification=runtime_row.get('runtime_classification'),sha256=digest(ellipsoid)));break
    return result


def ellipsoid_figure(receipts, path):
    plt=plotting();from matplotlib.patches import Ellipse
    fig,axes=plt.subplots(1,max(1,len(receipts)),figsize=(7*max(1,len(receipts)),6),squeeze=False)
    for col,receipt in enumerate(receipts):
        ax=axes[0,col]
        with np.load(receipt['path'],allow_pickle=False) as data:
            means=np.asarray(data['means']);covariances=np.asarray(data['covariances']);is_free=np.asarray(data['is_free'])
        indices=balanced_indices(is_free)
        for index in indices:
            covariance=covariances[index][np.ix_((0,1),(0,1))]
            values,vectors=np.linalg.eigh(covariance);values=np.maximum(values,0)
            angle=np.degrees(np.arctan2(vectors[1,1],vectors[0,1]))
            ax.add_patch(Ellipse(means[index,:2],4*np.sqrt(values[1]),4*np.sqrt(values[0]),
                angle=angle,fill=False,lw=.3,alpha=.55,color='#3b9ab2' if is_free[index] else '#e67e22'))
        if len(indices):
            selected=means[indices,:2];lo=selected.min(0);hi=selected.max(0);pad=np.maximum((hi-lo)*.03,.5)
            ax.set_xlim(lo[0]-pad[0],hi[0]+pad[0]);ax.set_ylim(lo[1]-pad[1],hi[1]+pad[1])
        ax.set_aspect('equal');ax.set_title(
            f"{receipt['dataset']} / {receipt['scene']} / seed 0\n{receipt['runtime_group']}",fontsize=8)
        ax.set_xlabel('world x (m)');ax.set_ylabel('world y (m)')
    if not receipts:axes[0,0].text(.5,.5,'N/A: no audited selected ellipsoid artifact',ha='center')
    fig.suptitle('Deterministic occupied (orange) / free (blue) 2σ subsample; geometry only')
    fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)


def strict_qualitative_mask(dataset, packet, prediction):
    """Apply the exact native-vocabulary taxonomy, support and range mask."""
    tax,_,remap=taxonomy(dataset)
    required=('query_xyz','gt_semantic_raw','observed_mask','static_mask','ranges_m')
    if any(key not in packet for key in required):raise ValueError('query packet lacks strict qualitative fields')
    count=len(packet['query_xyz']);prediction=np.asarray(prediction)
    if any(len(packet[key])!=count for key in required[1:]) or len(prediction)!=count:
        raise ValueError('query and prediction arrays do not align')
    gt=np.asarray(remap(packet['gt_semantic_raw']));pred=np.asarray(remap(prediction))
    ranges=np.asarray(packet['ranges_m'])
    keep=(np.asarray(packet['observed_mask'],bool)&np.asarray(packet['static_mask'],bool)
          &np.isin(gt,np.asarray(sorted(tax)))&np.isfinite(ranges)&(ranges>=0)&(ranges<=80))
    return np.asarray(packet['query_xyz']),gt,pred,keep,tax


def checked_record(record, expected, sources, label):
    expected=Path(expected)
    if (not isinstance(record,dict) or Path(record.get('path','')).resolve()!=expected.resolve()
            or not expected.is_file() or record.get('sha256')!=digest(expected)):
        raise ValueError(label+' path/hash mismatch: '+str(expected))
    sources[str(expected.resolve())]=source(expected)
    return expected


def evaluation_receipt(evaluation, job, query_manifest, all_frames, selected_frames,
                       scene, method, variant, sources):
    evaluation,job,query_manifest=map(Path,(evaluation,job,query_manifest))
    manifest_path=evaluation/'manifest.json';manifest=read(manifest_path);signature=manifest.get('signature',manifest)
    job_value=read(job)
    if (job_value.get('key')!=scene or job_value.get('seed')!=0 or job_value.get('method')!=method
            or job_value.get('query_frames')!=all_frames):
        raise ValueError(method+' qualitative job protocol mismatch')
    if manifest.get('status')!='complete' or manifest.get('evaluated_frames')!=len(all_frames):
        raise ValueError(method+' score manifest incomplete or wrong frame count')
    if signature.get('job_sha256')!=digest(job):raise ValueError(method+' job hash mismatch')
    checked_record(signature.get('queries'),query_manifest,sources,method+' query manifest')
    sources[str(manifest_path.resolve())]=source(manifest_path);sources[str(job.resolve())]=source(job)
    predictions=[]
    for frame in selected_frames:
        prediction=evaluation/'predictions'/variant/f'{frame:06d}-0.5m.npz'
        metric=evaluation/'frame_metrics'/f'{variant}-native-0.5m'/f'{frame:06d}.json'
        if not metric.is_file():raise ValueError(method+' missing frame metric: '+str(metric))
        checked_record(read(metric).get('prediction'),prediction,sources,method+' prediction')
        sources[str(metric.resolve())]=source(metric)
        predictions.append(dict(frame=frame,path=str(prediction),sha256=digest(prediction)))
    return dict(method=method,variant=variant,evaluation=str(evaluation),manifest=source(manifest_path),
                job=source(job),predictions=predictions)


def qualitative_receipts(root, baseline_root, sources):
    root,baseline_root=map(Path,(root,baseline_root));plan_path=root/'plan.json';plan=read(plan_path)
    development=plan.get('development',[])
    if len(development)!=2:raise ValueError('final strict qualitative requires exactly two registered DEV scenes')
    scene_specs={row['key']:row for row in plan.get('scenes',[])}
    sources[str(plan_path.resolve())]=source(plan_path);result=[]
    for scene in development:
        spec=scene_specs.get(scene)
        if spec is None:raise ValueError('development scene absent from plan: '+scene)
        query_manifest=baseline_root/'queries'/scene/'manifest.json';query=read(query_manifest)
        if (query.get('status')!='complete' or query.get('frames')!=spec.get('query_frames')
                or len(query.get('packets',[]))!=len(query.get('frames',[]))):
            raise ValueError('query manifest differs from registered scene: '+scene)
        if len(query['frames'])<3:raise ValueError('strict qualitative requires three distinct registered frames')
        sources[str(query_manifest.resolve())]=source(query_manifest)
        indices=(0,len(query['frames'])//2,len(query['frames'])-1)
        frames=[query['frames'][index] for index in indices]
        packets=[]
        for index,frame in zip(indices,frames):
            record=query['packets'][index];packet=checked_record(record,record.get('path',''),sources,'query packet')
            packets.append(dict(frame=frame,path=str(packet),sha256=digest(packet)))
        methods=[]
        for method,variant in (('OVI','native'),('RayFronts','cc26')):
            stem=f'{scene}-{method}-s0';methods.append(evaluation_receipt(
                baseline_root/'evaluation'/stem,baseline_root/'jobs'/(stem+'.json'),query_manifest,
                query['frames'],frames,scene,method,variant,sources))
        task_path=root/'tasks'/f'score-map-{scene}-s0.json';task=read(task_path)
        if task.get('status')!='complete' or not task.get('output'):
            raise ValueError('selected seed-0 score incomplete: '+scene)
        sources[str(task_path.resolve())]=source(task_path);score_root=Path(task['output'])
        methods.append(evaluation_receipt(score_root/'evaluation',score_root/'job.json',query_manifest,
            query['frames'],frames,scene,'selected','native',sources))
        result.append(dict(scene=scene,dataset=spec['dataset'],frames=frames,
            query_manifest=source(query_manifest),packets=packets,methods=methods,
            policy='fixed first/middle/last; taxonomy-remapped observed static canonical GT at finite 0-80m'))
    return result


def qualitative_figures(receipts, destination):
    plt=plotting();from matplotlib.patches import Patch
    outputs=[]
    for receipt in receipts:
        fig,axes=plt.subplots(5,3,figsize=(16,19),squeeze=False);tax,_,_=taxonomy(receipt['dataset'])
        ids=[0,*sorted(tax)];cmap=plt.get_cmap('tab20',len(ids));colors={value:cmap(i) for i,value in enumerate(ids)}
        mask_summary=[]
        for col,(packet_record,frame) in enumerate(zip(receipt['packets'],receipt['frames'])):
            with np.load(packet_record['path'],allow_pickle=False) as data:packet={key:data[key] for key in data.files}
            predictions={}
            for method in receipt['methods']:
                current=next(row for row in method['predictions'] if row['frame']==frame)
                with np.load(current['path'],allow_pickle=False) as data:predictions[method['method']]=data['semantic']
            xyz,gt,selected,keep,_=strict_qualitative_mask(receipt['dataset'],packet,predictions['selected'])
            mask_summary.append(dict(frame=frame,packet_points=len(keep),strict_kept_points=int(keep.sum())))
            available=np.flatnonzero(keep);sample=available[::max(1,len(available)//30000)];xy=xyz[sample,:2]
            labels=[gt[sample]]
            for method in receipt['methods']:
                _,_,pred,other_keep,_=strict_qualitative_mask(receipt['dataset'],packet,predictions[method['method']])
                if not np.array_equal(keep,other_keep):raise ValueError('method-dependent qualitative support')
                labels.append(pred[sample])
            for row,(name,values) in enumerate(zip(('GT canonical','OVI native','RayFronts cc26','selected native'),labels)):
                axes[row,col].scatter(xy[:,0],xy[:,1],s=.35,c=[colors.get(int(value),(.2,.2,.2,1)) for value in values])
                axes[row,col].set_title(f'{name} / frame {frame}')
            correct=labels[-1]==labels[0]
            axes[4,col].scatter(xy[:,0],xy[:,1],s=.35,c=np.where(correct[:,None],[.1,.65,.25],[.85,.15,.15]))
            axes[4,col].set_title(f'selected correctness / frame {frame}')
            for ax in axes[:,col]:ax.set_aspect('equal');ax.set_xlabel('world x (m)');ax.set_ylabel('world y (m)')
        legend=[Patch(color=colors[0],label='0 unknown prediction')]+[
            Patch(color=colors[key],label=f'{key} {tax[key]}') for key in sorted(tax)]
        fig.legend(handles=legend,loc='lower center',ncol=min(7,len(legend)),fontsize=7)
        fig.suptitle(receipt['scene']+' — strict evaluation support, fixed first/middle/last')
        fig.subplots_adjust(bottom=.10,top=.96,hspace=.3,wspace=.25)
        path=destination/f"06_strict_qualitative_{receipt['scene']}.png";fig.savefig(path,dpi=160);plt.close(fig)
        receipt['mask_summary']=mask_summary
        outputs.append(path)
    return outputs


def build(args):
    completeness,groups,scene_wise,runtime,sources=audit_inputs(args.audit,args.report)
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False);figures=output/'figures';figures.mkdir()
    dataset=full_cohort_rows(groups);per_scene=scene_rows(scene_wise)
    distance=full_cohort_rows(groups,RANGES);runtime_data=runtime_rows(runtime,sources)
    atomic_json(output/'dataset_summary.json',dataset);atomic_json(output/'scene_summary.json',per_scene)
    atomic_json(output/'distance_summary.json',distance);atomic_json(output/'runtime_summary.json',runtime_data)
    dataset_figure(dataset,figures/'01_full_cohort_dataset.png')
    scene_figure(per_scene,figures/'02_per_scene_three_seed.png')
    distance_figure(distance,figures/'03_distance_bands.png')
    runtime_figure(runtime_data,figures/'04_exact_bytes_and_measured_rss.png')
    ellipsoids=ellipsoid_sources(args.root,scene_wise,runtime_data,sources)
    ellipsoid_figure(ellipsoids,figures/'05_occupied_free_ellipsoids.png')
    qualitative=qualitative_receipts(args.root,args.baseline_root,sources)
    qualitative_figures(qualitative,figures)
    (output/'README.md').write_text(
        '# 室外责任场最终可视化补充\n\n'
        '图1为完整cohort数据集级结果，图2为逐序列三seed均值，图3为距离带，图4分开显示真实导出文件字节、'
        '逻辑内存记账和实测进程RSS，图5为固定规则抽样的occupied/free椭球；图6是两个登记DEV场景的'
        '严格评价口径定性图，固定first/middle/last且GT/预测均做taxonomy映射、observed/static/0–80m mask。\n\n'
        '所有缺失值显示为N/A；native与CC26不合并，runtime v1/v2及capture/transfer不池化。'
        '`maps/gmmap`核心+语言与`field_map`查询/恢复包分别按限定文件实际stat；二者含重复能力，'
        '物理合计不是理论最小地图。原frozen qualitative仅作原始坐标诊断，主定性图以新增严格mask图为准。'
        '没有推算端到端FPS、全进程GPU峰值或RSS分项，也不据此声称低内存。\n')
    files=sorted(path for path in output.rglob('*') if path.is_file())
    integrity=[]
    for row in runtime_data:
        for key in ('field_export_manifest_scope_valid','core_allowlist_complete','field_allowlist_complete',
                    'field_artifact_byte_match','core_map_file_match','core_without_language_match',
                    'core_with_language_match','combined_physical_match'):
            if row[key] is False:integrity.append(dict(scene=row['scene'],seed=row['seed'],reason=key))
        for name,value in row['core_serialized_per_file_match'].items():
            if value is False:integrity.append(dict(scene=row['scene'],seed=row['seed'],
                reason='core_serialized_file_mismatch',file=name))
        for name,value in row['field_export_per_file_match'].items():
            if value is False:integrity.append(dict(scene=row['scene'],seed=row['seed'],
                reason='field_export_file_mismatch',file=name))
    manifest=dict(schema='field_final_visual_summary_v1',status='invalid' if integrity else 'complete',
        audit_status=completeness['status'],
        sources=sorted(sources.values(),key=lambda row:row['path']),ellipsoid_receipts=ellipsoids,
        strict_qualitative_receipts=qualitative,
        integrity_issues=integrity,
        limitations=['N/A is retained; no available-case values are promoted.',
            'Native and CC26 identities are never combined.',
            'Runtime rows are not pooled across support/capture/replay/runtime-family classifications.',
            'Measured Torch allocator bytes are not total process GPU VRAM.',
            'Cached/instrumented wall timing is not converted to end-to-end FPS.',
            'Logical memory accounting is not an RSS decomposition.',
            'Strict qualitative reads exactly two DEV scenes times three fixed query packets; no full-map point cloud.'],
        outputs=[dict(path=str(path.relative_to(output)),sha256=digest(path)) for path in files])
    atomic_json(output/'manifest.json',manifest)
    return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--baseline-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    return build(parser.parse_args())


if __name__=='__main__':raise SystemExit(main())
