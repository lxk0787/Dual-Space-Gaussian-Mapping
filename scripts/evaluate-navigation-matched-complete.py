#!/usr/bin/env python3
"""Independent frozen physical evaluation + comprehensive same-campaign report."""
import argparse,hashlib,importlib.util,json,os,sys,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from gmmapro.navigation.ompl_common import save,sha

REPO=Path(__file__).resolve().parents[1]
METHODS=['splat_ground','splat_clearance_corridor','splat_clearance_conic','rrt_cpu','rrt_cuda']
LABELS=['Official Splat + ground','Ours free QP + clearance','Ours free SOCP + clearance','RRT-Connect CPU (uncapped)','RRT-Connect CUDA contacts (uncapped)']


def module(name,file):
    spec=importlib.util.spec_from_file_location(name,REPO/'scripts'/file);obj=importlib.util.module_from_spec(spec);sys.modules[name]=obj;spec.loader.exec_module(obj);return obj


def evaluate_scene(job):
    root,scene=map(Path,job);scene=scene.name;root=Path(root);manifest=json.loads((root/'manifest.json').read_text());contract=manifest['contract']
    inp=Path('/runs/navigation-ground-field-v1/inputs')/scene
    from gmmapro.navigation.ground_benchmark import domain_from_packet
    from gmmapro.navigation.se3_planner import SE3MeshValidator
    from gmmapro.navigation import se3_body,pose_spline_contract as spline
    from gmmapro.navigation.contact_native import load_contact
    from gmmapro.navigation.diagnostic_motion import motion_diagnostic,safe_prefix
    from gmmapro.navigation.trajectory_metrics import curve_metrics
    native=load_contact();se3_body.optimized_contact=native;spline.optimized_contact=native
    report=module('matched_quality','report-free-clearance-navigation.py')
    packet=json.loads((inp/'tasks.json').read_text());domain=domain_from_packet(packet);tasks={t['task']:t for t in packet['tasks']}
    triangles=np.load(inp/'mesh.npz')['triangles'];mesh=SE3MeshValidator(triangles,domain.body,domain.lo,domain.hi)
    empty=se3_body.SE3Collision(domain.body,np.empty((0,3)),np.empty((0,3,3)))
    occ=np.load(inp/'occupied_geometry.npz');model=se3_body.SE3Collision(domain.body,occ['means'],occ['covariances']*4)
    ray=report.old.ray_scene(triangles);mesh_sha=sha(inp/'mesh.npz');rows=[]
    evaluator_sources=['src/gmmapro/navigation/se3_planner.py','src/gmmapro/navigation/se3_body.py','src/gmmapro/navigation/pose_spline_contract.py',
        'src/gmmapro/navigation/diagnostic_motion.py','src/gmmapro/navigation/trajectory_metrics.py','src/gmmapro/navigation/contact_native.cpp',
        'scripts/evaluate-navigation-matched-complete.py','scripts/report-free-clearance-navigation.py','scripts/report-free-equations-navigation.py']
    evaluator_key=''.join(sha(REPO/n) for n in evaluator_sources)
    for method in contract['methods']:
        folder=root/'workers'/scene/method
        for seed in contract['seeds']:
            for task_id in sorted(tasks)[:contract['tasks']]:
                raw=folder/f'query-{seed}-{task_id:02d}.json';row=json.loads(raw.read_text());out=root/'evaluated'/scene/method/raw.name
                if out.exists():rows.append(json.loads(out.read_text()));continue
                row.update(success=False,physical_success=False,model_success=False,validation_s=0.,model_validation_s=0.,quality={})
                row.update(raw_json=str(raw),raw_json_sha256=sha(raw))
                if row['solver_success']:
                    pred=raw.with_suffix('.npz');assert sha(pred)==row['prediction_sha256'];arrays=np.load(pred);path=arrays['path'];spans=arrays['spans'];spans=spans if len(spans) else None
                    a,b=np.array(tasks[task_id]['start']),np.array(tasks[task_id]['goal']);h=hashlib.sha256((mesh_sha+evaluator_key+sha(inp/'tasks.json')).encode())
                    h.update(path.tobytes());h.update(spans.tobytes() if spans is not None else b'polyline');h.update(a.tobytes()+b.tobytes())
                    cache=root/'evaluation_cache'/scene/(h.hexdigest()+'.json');tick=time.perf_counter()
                    if cache.exists():
                        metrics=json.loads(cache.read_text());cache_hit=True
                    else:
                        ep=[float(np.linalg.norm(path[0,:3]-a[:3])),float(np.linalg.norm(path[-1,:3]-b[:3]))];start=time.perf_counter()
                        if spans is None:
                            val=mesh.validate(path,a,b);val['valid']=val['valid'] and all(domain.segment(x,y) for x,y in zip(path[:-1],path[1:]))
                        else:
                            val=spline.certify_spans(spans,empty,domain,mesh=mesh);val['valid']=val['valid'] and max(ep)<2e-5
                        validation_s=time.perf_counter()-start;start=time.perf_counter()
                        model_val=spline.certify_spans(spans,model,domain) if spans is not None else dict(valid=all(model(x,y) for x,y in zip(path[:-1],path[1:])))
                        model_s=time.perf_counter()-start
                        quality=report.old.enriched(dict(path=path.tolist(),spans=None if spans is None else spans.tolist()),scene,ray,mesh_sha)
                        quality.update(report.geometric_turning(spans,path));quality.update(motion_diagnostic(spans,path))
                        if val['valid']:
                            prefix=dict(safe_prefix_goal_distance_m=ep[1],safe_prefix_length_m=quality['arc_length_m'],safe_prefix_endpoint=path[-1,:3].tolist(),safe_prefix_reason='all_certified')
                        else:prefix=safe_prefix(spans,path,b,empty,domain,mesh)
                        metrics=dict(success=bool(val['valid']),physical_success=bool(val['valid']),model_success=bool(val['valid'] and model_val['valid']),
                            physical_validation=val,model_validation=model_val,validation_s=validation_s,model_validation_s=model_s,
                            quality=quality,endpoint_errors_m=ep,goal_error_m=ep[1],**prefix)
                        save(cache,metrics);cache_hit=False
                    row.update(metrics,evaluation_cache_hit=cache_hit,evaluation_service_s=time.perf_counter()-tick,
                        raw_json=str(raw),raw_json_sha256=sha(raw),prediction=str(pred))
                    row['failure']=None if row['success'] else 'physical_or_ground_domain_rejected'
                save(out,row);rows.append(row)
    save(root/'evaluated'/scene/'complete.json',dict(queries=len(rows),successes=sum(r['success'] for r in rows),scene=scene))
    print('evaluated',scene,len(rows),sum(r['success'] for r in rows),flush=True)
    return dict(scene=scene,queries=len(rows),successes=sum(r['success'] for r in rows))


def mean(values):
    a=[v for v in values if v is not None];return float(np.mean(a)) if a else None


def interval(values):
    a=np.array([v for v in values if v is not None],float)
    if not len(a):return dict(n=0,mean=None,std=None,ci95=None)
    b=a[np.random.default_rng(0).integers(len(a),size=(10000,len(a)))].mean(1)
    return dict(n=len(a),mean=float(a.mean()),std=float(a.std(ddof=1)) if len(a)>1 else 0.,ci95=np.percentile(b,[2.5,97.5]).tolist())


def statistics(rows):
    good=[r for r in rows if r['success']];q=[r['query_s'] for r in rows];returned=[r for r in rows if r['solver_success']]
    result=dict(requests=len(rows),successes=len(good),success_rate=len(good)/len(rows),solver_successes=len(returned),
        fallback_queries=sum(len(r.get('details',{}).get('attempts',[]))>1 for r in rows),
        query_mean_s=mean(q),query_p50_s=float(np.percentile(q,50)),query_p95_s=float(np.percentile(q,95)),query_max_s=max(q),query_sum_s=sum(q),
        service_mean_s=mean([r['service_wall_s'] for r in rows]),service_sum_s=sum(r['service_wall_s'] for r in rows),
        persistence_mean_s=mean([r['persistence_s'] for r in rows]),validation_compute_mean_s=mean([r['validation_s'] for r in returned]),
        evaluation_service_mean_s=mean([r['evaluation_service_s'] for r in returned]),evaluation_cache_hits=sum(r.get('evaluation_cache_hit',False) for r in rows),
        goal_error_m_mean=mean([r['goal_error_m'] for r in returned]),goal_error_m_max=max((r['goal_error_m'] for r in returned),default=None),
        safe_prefix_goal_distance_m_mean=mean([r['safe_prefix_goal_distance_m'] for r in returned]),
        safe_prefix_goal_distance_failed_m_mean=mean([r['safe_prefix_goal_distance_m'] for r in returned if not r['success']]),
        model_accepted_but_physical_failed=sum(r.get('model_validation',{}).get('valid',False) and not r['success'] for r in rows),
        detour_success_mean=mean([r['quality']['arc_length_m']/r['straight_distance_m'] for r in good]),
        success_weighted_directness=mean([r['straight_distance_m']/r['quality']['arc_length_m'] if r['success'] else 0. for r in rows]),
        success_under_budget={str(t):sum(r['success'] and r['query_s']<=t for r in rows)/len(rows) for t in [.1,.25,.5,1,2,5,15,60]},
        failure_reasons={v:sum(r.get('failure')==v for r in rows) for v in sorted({r.get('failure') for r in rows if not r['success']})},
        peak_worker_rss_bytes=max(r['peak_rss_bytes'] for r in rows),peak_torch_allocated_bytes=max(r['peak_torch_allocated_bytes'] for r in rows),
        peak_torch_reserved_bytes=max(r['peak_torch_reserved_bytes'] for r in rows))
    for key in ['arc_length_m','sampled_surface_clearance_min_m','sampled_surface_clearance_p05_m','arcweighted_surface_clearance_mean_m',
                'curvature_energy_per_m','total_turn_rad','normalized_jerk_energy','motion_time_s','retimed_jerk_energy','ascent_m']:
        result[key+'_mean']=mean([r['quality'].get(key) for r in good])
    for key in ['astar','collision_set','polytope','opt']:
        result[key+'_mean_s']=mean([r.get('details',{}).get('official',{}).get('times_'+key) for r in rows])
    for key in ['first_solution_s','shortcut_s','iterations','edge_checks','nodes']:
        result[key+'_mean']=mean([r.get('details',{}).get(key) for r in rows])
    for key in ['assembly_s','solve_s','matrix_bytes','matrix_nnz','variables','linear_rows','solver_iterations','soc_constraints',
                'metric_segments','conic_segments','free_cost','clearance_auxiliaries','clearance_cost','clearance_max_deficit_m']:
        result[key+'_mean']=mean([r.get('details',{}).get('equations',{}).get(key) for r in rows])
    for key in ['cone_residual_max','plane_residual_max','equality_residual_max']:
        values=[r.get('details',{}).get('equations',{}).get(key) for r in rows]
        values=[v for v in values if v is not None];result[key]=max(values) if values else None
    fractions=[]
    for r in rows:
        n=r.get('details',{}).get('official',{}).get('num_polytopes');k=r.get('details',{}).get('equations',{}).get('conic_segments')
        if n and k is not None:fractions.append(k/n)
    result['native_free_conic_segment_fraction_mean']=mean(fractions)
    for key in ['cuda_contact_s','cuda_calls','cuda_candidate_pairs','cpu_boundary_fallbacks']:
        result[key+'_mean']=mean([r.get('cuda_contacts',{}).get(key) for r in rows])
    for key in ['corridor_hits','collision_set_calls','seed_nodes_before','seed_nodes_after']:
        result[key+'_mean']=mean([r.get('free_query',{}).get(key) for r in rows])
    return result


def report(args):
    reporting_started=time.perf_counter()
    root=args.root;out=args.output;out.mkdir(parents=True,exist_ok=True);manifest=json.loads((root/'manifest.json').read_text());contract=manifest['contract']
    rows=[json.loads(p.read_text()) for p in (root/'evaluated').glob('*/*/query-*.json')]
    expected=len(contract['scenes'])*len(contract['methods'])*len(contract['seeds'])*contract['tasks'];assert len(rows)==expected
    keys=[(r['scene'],r['method'],r['seed'],r['task']) for r in rows];assert len(set(keys))==expected
    scenes=contract['scenes'];scene_rows=[];seed_rows=[]
    campaign_resources=json.loads((root/'campaign_resources.json').read_text())
    for s in scenes:
        for m in contract['methods']:
            rr=[r for r in rows if r['scene']==s and r['method']==m];x=statistics(rr)
            setup=json.loads((root/'workers'/s/m/'setup.json').read_text());resources=json.loads((root/'workers'/s/m/'resources.json').read_text())
            remote=campaign_resources['by_pid'][str(setup['pid'])]
            resources.update(observed_peak_uss_bytes=remote['uss_peak'],observed_peak_pss_bytes=remote['pss_peak'],
                parent_smaps_samples=remote['full_samples'],smaps_scope='external parent samples at1s on CPU cores excluding timed cores and their SMT siblings')
            ready=json.loads((root/'scenes'/s/(m+'-ready.json')).read_text());warm=json.loads((root/'workers'/s/m/'warmup.json').read_text())
            x.update(scene=s,method=m,difficulty=s.split('_')[0],setup_s=setup['setup_s'],cold_start_to_ready_s=ready['process_start_to_ready_s'],
                warmup_s=warm['query_s'],setup_vram_bytes=setup['setup_peak_torch_allocated_bytes'],
                setup_reserved_vram_bytes=setup['setup_peak_torch_reserved_bytes'],worker_resources={k:v for k,v in resources.items() if k!='trace'},
                active_service_plus_setup_s=x['service_sum_s']+ready['process_start_to_ready_s']+warm['service_wall_s'])
            for seed in contract['seeds']:
                seed_rows.append(dict(scene=s,method=m,seed=seed,**statistics([r for r in rr if r['seed']==seed])))
            scene_rows.append(x)
    aggregate=[];numeric=sorted({k for r in scene_rows for k,v in r.items() if isinstance(v,(int,float)) and not isinstance(v,bool)})
    for group in ['all','easy','medium','hard']:
        for m in contract['methods']:
            rr=[r for r in rows if r['method']==m and (group=='all' or r['scene'].startswith(group+'_'))]
            if not rr:continue
            sr=[r for r in scene_rows if r['method']==m and (group=='all' or r['scene'].startswith(group+'_'))];x=statistics(rr)
            x.update(group=group,method=m,scene_statistics={k:interval([r[k] for r in sr]) for k in numeric},
                measured_worker_peak_rss_bytes=max(r['worker_resources']['observed_peak_rss_bytes'] for r in sr),
                measured_worker_peak_uss_bytes=max(r['worker_resources']['observed_peak_uss_bytes'] for r in sr),
                measured_worker_peak_pss_bytes=max(r['worker_resources']['observed_peak_pss_bytes'] for r in sr),
                amortized_active_service_setup_s=sum(r['active_service_plus_setup_s'] for r in sr)/len(rr),
                total_active_service_setup_s=sum(r['active_service_plus_setup_s'] for r in sr))
            aggregate.append(x)
    # CPU/CUDA baseline must preserve the complete searched path, not merely success.
    by={(r['scene'],r['method'],r['seed'],r['task']):r for r in rows};agreements=[]
    for r in rows:
        if r['method']!='rrt_cpu':continue
        other=by[r['scene'],'rrt_cuda',r['seed'],r['task']]
        assert r['solver_success']==other['solver_success'],(r['scene'],r['seed'],r['task'],'solver disagreement')
        if not r['solver_success']:
            agreements.append(dict(scene=r['scene'],seed=r['seed'],task=r['task'],identical=False,both_solver_failed=True));continue
        a=np.load(r['prediction'])['path'];b=np.load(other['prediction'])['path'];assert np.array_equal(a,b),(r['scene'],r['seed'],r['task'])
        assert r['success']==other['success'];agreements.append(dict(scene=r['scene'],seed=r['seed'],task=r['task'],identical=True))
    byscene={(r['scene'],r['method']):r for r in scene_rows};paired={}
    for m in contract['methods'][1:]:
        paired[m]={key:interval([byscene[s,m][key]-byscene[s,'splat_ground'][key] for s in scenes]) for key in
                   ['success_rate','query_mean_s','arc_length_m_mean','sampled_surface_clearance_min_m_mean']}
    common=[]
    for s in scenes:
        for seed in contract['seeds']:
            for t in range(contract['tasks']):
                rr=[by[s,m,seed,t] for m in contract['methods']]
                if all(r['success'] for r in rr):common.extend(rr)
    common_scene=[]
    for s in scenes:
        for m in contract['methods']:
            rr=[r for r in common if r['scene']==s and r['method']==m]
            if rr:common_scene.append(dict(scene=s,method=m,**statistics(rr)))
    common_paired={}
    common_by={(r['scene'],r['method']):r for r in common_scene}
    for m in contract['methods'][1:]:
        eligible=[s for s in scenes if (s,m) in common_by and (s,'splat_ground') in common_by]
        common_paired[m]={key:interval([common_by[s,m][key]-common_by[s,'splat_ground'][key] for s in eligible]) for key in
            ['arc_length_m_mean','sampled_surface_clearance_min_m_mean','motion_time_s_mean','retimed_jerk_energy_mean']}
    failures=[{k:r.get(k) for k in ['scene','method','seed','task','failure','query_s','physical_validation','safe_prefix_goal_distance_m','raw_json']} for r in rows if not r['success']]
    accounting=[]
    for scene in scenes:
        inp=Path('/runs/navigation-ground-field-v1/inputs')/scene
        item=dict(scene=scene,files={},components={})
        for name in ['map.gmmap','occupied_geometry.npz','free_geometry.npz']:
            file=inp/name;item['files'][name]=dict(bytes=file.stat().st_size,sha256=sha(file))
        for name in ['occupied','free']:
            data=np.load(inp/(name+'_geometry.npz'));item['components'][name]=dict(count=len(data['means']),array_bytes=sum(data[k].nbytes for k in data.files))
        atlas=[]
        for method in ['splat_clearance_corridor','splat_clearance_conic']:
            example=next(r for r in rows if r['scene']==scene and r['method']==method)
            meta=example['details'].get('atlas_manifest',{});build=meta.get('build',meta)
            atlas.append(dict(method=method,cached_atlas_bytes=build.get('pickle_bytes'),original_cached_build_s=build.get('build_s'),
                provenance=meta,note='Historical atlas construction, NOT fresh setup or query; cached geometry index reused, not hidden as a real-time end-to-end claim'))
        item['atlases']=atlas;accounting.append(item)
    for name,obj in [('scene_wise.json',scene_rows),('aggregate.json',aggregate),('paired_scene_deltas.json',paired),('common_success_scene_wise.json',common_scene),
                     ('failures.json',failures),('rrt_cpu_cuda_agreement.json',agreements),('manifest.json',manifest),
                     ('campaign_resources.json',json.loads((root/'campaign_resources.json').read_text())),('campaign_complete.json',json.loads((root/'complete.json').read_text()))]:save(out/name,obj)
    save(out/'map_accounting.json',accounting)
    save(out/'config.resolved.json',contract)
    save(out/'seed_wise.json',seed_rows)
    import csv
    with (out/'scene_metrics.csv').open('w') as file:
        fields=['scene','difficulty','method']+numeric
        writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader()
        writer.writerows({k:r.get(k) for k in fields} for r in scene_rows)
    with (out/'timing_per_query.csv').open('w') as file:
        fields=['scene','method','seed','task','position','device_pair','cpu_core','solver_success','success',
            'query_s','service_wall_s','persistence_s','validation_s','evaluation_service_s','evaluation_cache_hit',
            'peak_rss_bytes','peak_torch_allocated_bytes','peak_torch_reserved_bytes']
        writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader()
        writer.writerows({k:r.get(k) for k in fields} for r in rows)
    save(out/'common_success_paired_deltas.json',common_paired)
    save(out/'evaluation_complete.json',json.loads((root/'evaluation_complete.json').read_text()))
    pilot=Path('/runs/navigation-matched-complete-20261106/EXCLUDED_INSTRUMENTATION_PILOT.json')
    if pilot.exists():save(out/'excluded_instrumentation_pilot.json',json.loads(pilot.read_text()))
    gate=Path('/runs/navigation-matched-gate-20261106/audit.json');assert sha(gate)==contract['gate_sha256'];save(out/'gpu_contact_audit.json',json.loads(gate.read_text()))
    save(out/'sources.json',[dict(path=r['raw_json'],sha256=r['raw_json_sha256'],prediction=r['prediction'],prediction_sha256=r['prediction_sha256']) for r in rows if r['solver_success']])
    # Save enriched scalars, raw paths remain under /runs.
    compact=[]
    for row in rows:
        r=dict(row);details=dict(r.get('details',{}))
        details['official']={k:v for k,v in details.get('official',{}).items() if k.startswith('times_') or k in ['num_polytopes','feasible']}
        r['details']=details;compact.append(r)
    save(out/'query_metrics.json',compact)
    build_visuals(out,rows,scene_rows,aggregate,contract,root)
    make_readme(out,aggregate,scene_rows,root)
    save(out/'reporting_complete.json',dict(wall_s=time.perf_counter()-reporting_started,
        note='Report/visualization generation wall time, separate from planning and GT validation.'))
    artifacts={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='validation.json'}
    save(out/'validation.json',dict(valid=True,expected=expected,records=len(rows),failures=len(failures),
        rrt_compared_requests=len(agreements),rrt_exact_agreements=sum(r['identical'] for r in agreements),
        rrt_both_solver_failed=sum(r.get('both_solver_failed',False) for r in agreements),
        producer_sha256=sha(__file__),artifacts=artifacts))


def make_readme(out,aggregate,scene_rows,root):
    fmt=lambda v:'—（不适用）' if v is None else f'{v:.4g}'
    lines=['# 五方法全30场景：新鲜匹配计时与完整指标','',
        '全部规划重新运行，固定相同完整原生GMMap occupied/free、任务和种子。每场景五个独立常驻进程，共用同一CPU核；GPU方法共用该场景指定4090，按任务轮换顺序，单卡同时仅一个查询。两个场景分片并行。',
        '','## 技术路线','',
        '计时自干扰pilot的1549条记录明确排除并完整保留：空闲worker中的smaps线程会占用计时CPU。正式批次使用无进程内监测线程、独立监测进程和每场景空闲CPU门控；算法、参数、地图和任务不变，排除不是按质量结果选择。',
        'RGB-D/位姿→完整原生GMMap occupied/free→官方GSplatVoxel/Dijkstra→膨胀occupied分离面与共同地面/楼梯域→原生free局部凸域→稀疏自由Mahalanobis积分＋净空hinge QP/SOCP→独立原实体连续验收。',
        '原冻结主候选仍为走廊QP；SOCP为此前观察到的综合候选，未逐场景混选。RRT CPU/GPU均为项目RRT-Connect，不是OMPL；GPU版仅批处理FP64碰撞窄相，树/最近邻/简化仍在CPU。无时限和迭代上限。',
        '','## 指标含义','',
        '- 成功率：返回＋端点＋原完整mesh连续碰撞验收＋共同地面/楼梯域。失败全部保留。',
        '- 弧长：实际Bezier高阶积分/RRT折线求和，主表先每景成功集合均值再宏平均；另存全方法共同成功子集。',
        '- 终点误差：返回路径末点至目标；失败路径也可能末点准确，不能替代成功率。',
        '- 安全前缀目标余距：离线按原mesh逐段保守验收，首次未认证处停止；失败叶空间范围≤1mm或深度20。不是实机最终位置，不参与规划/回退。',
        '- query：预热后同步请求，RRT包含搜索及简化、Splat包含初始化/走廊/优化；排除建图、冷启动、磁盘保存、IPC和GT验收。',
        '- cached setup：本轮加载冻结free atlas缓存，不含原构建时间。map_accounting.json另存真实地图/导出数组字节、组件数、atlas字节和其原历史构建时间；不能把本轮query或setup称从零建图端到端实时性。',
        '- service：父进程发请求至收到结果，包含保存和IPC；active＋setup为该方法服务时间＋冷启动＋独立预热，不冒充独占机器完整批次wall-clock。实际联合批次wall-clock另报。',
        '- RSS：每方法隔离进程由内核ru_maxrss记录高水位，无进程内采样线程；独立监测进程在隔离CPU核以100ms采RSS、1s采USS/PSS。联合批次RSS按真实同时存活进程求和，可能重复计算共享页；不能相加各历史最大值。',
        '- VRAM：PyTorch allocated/reserved，另含setup峰值；并非整卡nvidia-smi含其他任务的值。CPU RRT为0。CUDA库使用PyTorch拥有的缓冲区。',
        '- 净空：到原mesh采样表面距离减r=.23，诊断而非主连续证书。',
        '- 曲率/jerk：Bezier正常化导数与几何诊断；折线角点平方曲率未定义，不填零。另给原RRT路径C2拐点停车时间参数化后的有限jerk（速度/加速度≤1），不修改几何路径。',
        '- 统计：3seeds、逐场景mean/std、10000次场景bootstrap95%CI；不是900个独立场景。30景此前参与开发，只称冻结开发基准，不冒充未见测试。',
        '']
    names=dict(zip(METHODS,LABELS))
    for group,title in [('all','总体'),('easy','简单'),('medium','中等'),('hard','困难')]:
        lines+=['## '+title,'','|方法|成功/请求|宏弧长m|新query均值/P50/P95s|末端误差均值μm|安全前缀余距m|RSS GB|allocated/reserved VRAM GB|','|---|---:|---:|---|---:|---:|---:|---|']
        rr=[r for r in aggregate if r['group']==group]
        for r in rr:
            lines.append(f"|{names[r['method']]}|{r['successes']}/{r['requests']}|{fmt(r['scene_statistics']['arc_length_m_mean']['mean'])}|{fmt(r['query_mean_s'])}/{fmt(r['query_p50_s'])}/{fmt(r['query_p95_s'])}|{fmt(r['goal_error_m_mean']*1e6) if r['goal_error_m_mean'] is not None else '—'}|{fmt(r['safe_prefix_goal_distance_m_mean'])}|{r['measured_worker_peak_rss_bytes']/1e9:.3f}|{max(r['peak_torch_allocated_bytes'],max(s['setup_vram_bytes'] for s in scene_rows if s['method']==r['method'] and (group=='all' or s['difficulty']==group)))/1e9:.3f}/{max(r['peak_torch_reserved_bytes'],max(s['setup_reserved_vram_bytes'] for s in scene_rows if s['method']==r['method'] and (group=='all' or s['difficulty']==group)))/1e9:.3f}|")
        lines+=['','|方法|setup均值s|service均值s|含setup摊销s/query|最小净空宏均值m|运动学时长宏均值s|retimed jerk宏均值|','|---|---:|---:|---:|---:|---:|---:|']
        for r in rr:lines.append('|'+names[r['method']]+'|'+'|'.join(fmt(v) for v in [r['scene_statistics']['setup_s']['mean'],r['service_mean_s'],r['amortized_active_service_setup_s'],r['scene_statistics']['sampled_surface_clearance_min_m_mean']['mean'],r['scene_statistics']['motion_time_s_mean']['mean'],r['scene_statistics']['retimed_jerk_energy_mean']['mean']])+'|')
        lines+=['']
    campaign=json.loads((root/'complete.json').read_text());res=json.loads((root/'campaign_resources.json').read_text())
    lines+=['## 联合批次资源与完整产物','',f"真实规划批次wall-clock：{campaign['wall_s']:.3f}s；同时存活进程树峰值RSS/PSS/USS：{res['observed_peak_rss_bytes']/1e9:.3f}/{res['observed_peak_pss_bytes']/1e9:.3f}/{res['observed_peak_uss_bytes']/1e9:.3f}GB。含5个常驻worker/场景及2分片控制器；GT验收另阶段，不在规划worker内。",'',
        '[逐场景完整表](SCENE_METRICS.md) · [PDF](complete_metrics.pdf) · [图集](visual_gallery/index.html)',
        '','aggregate.json含全部20方法分组统计；scene_wise.json含150场景方法单元；query_metrics.json含4500条完整标量、分阶段、矩阵、RRT搜索及CUDA统计；failures.json逐个失败；manifest.json固定全部输入、源码、环境和硬件。',
        '','本轮30场景均为完整程序化实体资产，不是官方真实场景/RGB相机图；可视化明确标出完整资产渲染。半径.23m球、occupied2σ/free3σ、固定地面/楼梯支持代理，不是机器狗步态、动力学或闭环执行评估。',
        '','三种方法的成功路径集合不同，不能仅凭非配对弧长断言更短；common_success_scene_wise.json提供所有方法共同成功样本，paired_scene_deltas.json提供场景配对差。GPU版若更慢也如实保留，不宣称GPU必加速。',
        '',f'原始冻结运行：{root}。不修改历史报告，不增加新训练或下载。']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    lines=['# 逐场景完整对比','','|场景|方法|成功/30|弧长m|query mean/P50/P95s|首次解s|简化s|service均值s|setup s|最小净空m|','|---|---|---:|---:|---|---:|---:|---:|---:|---:|']
    for r in scene_rows:lines.append(f"|{r['scene']}|{names[r['method']]}|{r['successes']}/{r['requests']}|{fmt(r['arc_length_m_mean'])}|{fmt(r['query_mean_s'])}/{fmt(r['query_p50_s'])}/{fmt(r['query_p95_s'])}|{fmt(r['first_solution_s_mean'])}|{fmt(r['shortcut_s_mean'])}|{fmt(r['service_mean_s'])}|{fmt(r['setup_s'])}|{fmt(r['sampled_surface_clearance_min_m_mean'])}|")
    (out/'SCENE_METRICS.md').write_text('\n'.join(lines)+'\n')


def build_visuals(out,rows,scene_rows,aggregate,contract,root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    gallery=module('matched_gallery','report-free-clearance-navigation.py')
    gallery.SELECT=contract['methods'];gallery.LABELS=[LABELS[METHODS.index(m)] for m in contract['methods']]
    gallery.COLORS=['#6551a1','#13815d','#df4b45','#4578b9','#e29a29']
    visual=out/'visual_gallery';visual.mkdir(exist_ok=True)
    import plotly
    js=Path(plotly.__file__).parent/'package_data/plotly.min.js'
    import shutil
    shutil.copy2(js,visual/'plotly.min.js')
    with PdfPages(out/'complete_metrics.pdf') as pdf:
        for title,body in [
            ('Technical route and frozen protocol',
             'Full RGB-D / pose observations -> native GMMap occupied AND free geometry\n'
             '-> official GSplatVoxel / Dijkstra initialization -> occupied supporting planes\n'
             '-> common ground / stair domain -> native-free clipped local convex cells\n'
             '-> sparse Bezier QP or SOCP -> independent COMPLETE original mesh validation.\n\n'
             'Original official Splat pipeline is retained with the common ground adapter.\n'
             'All methods: sphere radius0.23m, occupied2-sigma; native-free proposals3-sigma.\n'
             'Our QP: original occupied/task hard constraints + integrated free Mahalanobis cost\n'
             'with lambda0.001, plus squared soft clearance hinge (delta0.023m, beta100).\n'
             'Our SOCP additionally constrains controls inside clipped free ellipsoids\n'
             'on atlas-supported segments (coverage / numerical residuals recorded).\n'
             'Free space NEVER removes an occupied hard constraint. No mesh GT enters planning.\n\n'
             'RRT: same deterministic CPU bidirectional tree, exact continuous swept-body checks;\n'
             'no deadline / iteration cap. CUDA variant batches only the FP64 narrow phase.\n'
             'Both use the same CPU search, random samples, recursion, margins and shortcutting.\n\n'
             '30 full procedural solid assets,10 easy +10 medium +10 hard, including3 stairs.\n'
             '10 fixed tasks x3 seeds x5 methods =4500 freshly planned requests.\n'
             'Two GPU scene shards; within a scene identical CPU core and GPU, equal warmup,\n'
             'cyclic five-method order. Cached maps/free atlases reused, not mapping reruns.\n\n'
             'This is a static known-map ground-proxy benchmark, not real gait / closed loop.\n'
             'These scenes were used in development; not a new unseen-test claim.'),
            ('Metric definitions and accounting',
             'PRIMARY SUCCESS: returned trajectory + requested endpoints + continuous full\n'
             'original-mesh avoidance + common ground / stair support. All failures retained.\n\n'
             'LENGTH: Bezier quadrature or RRT polyline length; success-conditioned scene macro.\n'
             'ENDPOINT ERROR: returned endpoint minus goal, NOT executed robot error.\n'
             'SAFE PREFIX GOAL DISTANCE: offline conservative GT-based first-stop diagnostic;\n'
             'first unresolved/colliding1mm leaf (or depth20). Never triggers replanning.\n\n'
             'QUERY: synchronized warm planning, excluding persistence, IPC, setup and GT.\n'
             'SERVICE: request-to-reply including persistence / IPC. Cold setup and warmup\n'
             'are separately recorded. Cached setup excludes historical free-atlas creation.\n'
             'RRT first-solution and shortcut time, Splat Astar / collision / polytope /\n'
             'optimization, and sparse assembly / solve metrics are recorded per request.\n\n'
             'RSS: isolated worker peak, NOT the sum of independent historical maxima.\n'
             'CAMPAIGN RSS / PSS / USS: simultaneous descendant-tree sampling; shared pages\n'
             'can be double-counted by RSS. GPU memory: torch allocated AND reserved,\n'
             'including setup; not total device usage by other server users.\n\n'
             'CLEARANCE: sampled unsigned full-mesh surface distance minus radius, diagnostic.\n'
             'POLYLINE CURVATURE SQUARED: undefined at corners, never entered as zero.\n'
             'MOTION TIME / JERK: conservative kinematic retiming at vmax=amax=1; RRT uses\n'
             'C2 quintic stops at corners on the SAME path. Not quadruped dynamics.\n\n'
             'Mean / std /10000 scene-bootstrap95%CI and paired/common-success results\n'
             'are in the JSON tables.900 queries/method are not900 independent scenes.')]:
            fig,ax=plt.subplots(figsize=(16,10));ax.axis('off');ax.set_title(title,fontsize=20,pad=20)
            ax.text(.03,.98,body,va='top',fontsize=12,linespacing=1.45,transform=ax.transAxes);pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(17,11));allrows=[r for r in aggregate if r['group']=='all']
        for ax,key,title in zip(axes.ravel(),['success_rate','query_mean_s','arc_length_m_mean','measured_worker_peak_rss_bytes'],
                ['Physical success /900 per method','Fresh matched query mean / seconds','Success-conditioned length / metres','Isolated worker peak RSS / bytes']):
            vals=[r[key] for r in allrows];ax.bar(range(len(vals)),vals,color=gallery.COLORS);ax.set_xticks(range(len(vals)));ax.set_xticklabels(gallery.LABELS,rotation=20,ha='right',fontsize=8);ax.set_title(title);ax.grid(axis='y',alpha=.2)
        fig.suptitle('Five frozen planners /30 full native GMMap scenes /three seeds\nCPU and CUDA RRT share exactly the same search and acceptance rule');fig.tight_layout();fig.savefig(out/'summary.png',dpi=150);pdf.savefig(fig);plt.close(fig)
        for group in ['all','easy','medium','hard']:
            fig,ax=plt.subplots(figsize=(18,7));ax.axis('off');rr=[r for r in aggregate if r['group']==group]
            if not rr:plt.close(fig);continue
            cells=[[gallery.LABELS[i],f"{r['successes']}/{r['requests']}",f"{r['query_mean_s']:.3f}",f"{r['query_p95_s']:.3f}",f"{r['arc_length_m_mean']:.3f}",f"{r['safe_prefix_goal_distance_m_mean']:.3f}",f"{r['measured_worker_peak_rss_bytes']/1e9:.3f}"] for i,r in enumerate(rr)]
            table=ax.table(cellText=cells,colLabels=['Method','Success','Query mean s','Query P95 s','Length m','Safe-prefix goal m','RSS GB'],loc='center',cellLoc='center');table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,2.7);ax.set_title(group+' | fresh matched queries; length success-conditioned; safety from independent complete mesh',fontsize=15);pdf.savefig(fig);plt.close(fig)
            fig,ax=plt.subplots(figsize=(19,8));ax.axis('off')
            number=lambda x:'not applicable' if x is None else f'{x:.4g}'
            cells=[[gallery.LABELS[i],number(r['query_p50_s']),number(r['service_mean_s']),number(r['amortized_active_service_setup_s']),
                number(r['first_solution_s_mean']),number(r['shortcut_s_mean']),number(r['sampled_surface_clearance_min_m_mean']),
                number(r['motion_time_s_mean']),number(r['peak_torch_allocated_bytes']/1e9),number(r['peak_torch_reserved_bytes']/1e9)] for i,r in enumerate(rr)]
            table=ax.table(cellText=cells,colLabels=['Method','Query P50','Service mean','Setup amort.','First solution','Shortcut','Clearance m','Motion time','Alloc.GB','ReservedGB'],loc='center',cellLoc='center');table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1,2.6)
            ax.set_title(group+' | supplemental accounting; times in seconds; GPU query peaks (setup peaks in JSON)',fontsize=15);pdf.savefig(fig);plt.close(fig)
        for offset in range(0,len(scene_rows),15):
            batch=scene_rows[offset:offset+15];fig,ax=plt.subplots(figsize=(19,10));ax.axis('off')
            cells=[[r['scene'],r['method'],str(r['successes'])+'/'+str(r['requests']),f"{r['arc_length_m_mean']:.3f}",f"{r['query_mean_s']:.3f}",f"{r['query_p95_s']:.3f}",f"{r['setup_s']:.3f}",f"{r['sampled_surface_clearance_min_m_mean']:.4f}"] for r in batch]
            table=ax.table(cellText=cells,colLabels=['Scene','Method','Success','Length m','Query mean s','Query P95 s','Cached setup s','Clearance m'],loc='center',cellLoc='center');table.auto_set_font_size(False);table.set_fontsize(8);table.scale(1,2.)
            ax.set_title('Scene-wise metrics '+str(offset+1)+'-'+str(offset+len(batch))+' /'+str(len(scene_rows)),fontsize=15);pdf.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(18,12))
        for ax,group in zip(axes.ravel(),['all','easy','medium','hard']):
            for method,label,color in zip(contract['methods'],gallery.LABELS,gallery.COLORS):
                rr=[r for r in rows if r['method']==method and (group=='all' or r['scene'].startswith(group+'_'))]
                if not rr:continue
                thresholds=np.geomspace(.03,max(r['query_s'] for r in rr)*1.05,180)
                ax.plot(thresholds,[sum(r['success'] and r['query_s']<=t for r in rr)/len(rr) for t in thresholds],c=color,label=label)
            ax.set_xscale('log');ax.set_ylim(0,1.02);ax.grid(alpha=.2);ax.set_title(group);ax.set_xlabel('Measured warm query budget / seconds');ax.set_ylabel('Physical success AND returned within budget');ax.legend(fontsize=7)
        fig.suptitle('Uncapped RRT retained: common post-hoc query-budget curves, no reruns or time censoring');fig.tight_layout();fig.savefig(out/'success_time_curves.png',dpi=150);pdf.savefig(fig);plt.close(fig)
        res=json.loads((root/'campaign_resources.json').read_text());trace=res['trace'];fig,ax=plt.subplots(figsize=(18,7))
        for key,label in [('rss_bytes','RSS (shared pages may count twice)'),('pss_bytes','PSS'),('uss_bytes','USS')]:
            tt=[r for r in trace if r[key] is not None];ax.plot([r['elapsed_s']/60 for r in tt],[r[key]/1e9 for r in tt],label=label)
        ax.set_xlabel('Actual campaign elapsed / minutes');ax.set_ylabel('Simultaneous descendant-tree sampled memory / GB');ax.set_title('Actual planning campaign memory: not the sum of independent historical maxima');ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(out/'campaign_memory.png',dpi=150);pdf.savefig(fig);plt.close(fig)
        ordered_scenes=sorted(contract['scenes'],key=lambda s:({'easy':0,'medium':1,'hard':2}[s.split('_')[0]],s))
        if ordered_scenes:
            fig,axes=plt.subplots(1,2,figsize=(18,14));scene_by={(r['scene'],r['method']):r for r in scene_rows}
            for ax,key,title in zip(axes,['success_rate','query_mean_s'],['Physical success rate','Fresh matched mean query / seconds']):
                matrix=np.array([[scene_by[s,m][key] for m in contract['methods']] for s in ordered_scenes]);im=ax.imshow(matrix,aspect='auto',cmap='viridis');fig.colorbar(im,ax=ax,shrink=.6)
                ax.set_yticks(range(len(ordered_scenes)));ax.set_yticklabels(ordered_scenes,fontsize=7);ax.set_xticks(range(len(contract['methods'])));ax.set_xticklabels(gallery.LABELS,rotation=30,ha='right',fontsize=8);ax.set_title(title)
                for i in range(len(ordered_scenes)):
                    for j in range(len(contract['methods'])):ax.text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',fontsize=7,c='white' if matrix[i,j]<matrix.max()*.55 else 'black')
            fig.tight_layout();fig.savefig(out/'scene_success_latency.png',dpi=150);pdf.savefig(fig);plt.close(fig)
        # Fixed order places our SOCP at index4 used by the reusable gallery for
        # the robot spheres / occupied-free panels. No success-based selection.
        color_by=dict(zip(contract['methods'],gallery.COLORS))
        gallery.SELECT=['splat_ground','rrt_cpu','rrt_cuda','splat_clearance_corridor','splat_clearance_conic']
        gallery.LABELS=[LABELS[METHODS.index(m)] for m in gallery.SELECT];gallery.COLORS=[color_by[m] for m in gallery.SELECT]
        for scene in contract['scenes']:
            chosen=[]
            for r in rows:
                if r['scene']!=scene:continue
                data=dict(r)
                if r['solver_success']:
                    arrays=np.load(r['prediction']);data['path']=arrays['path'].tolist();data['spans']=arrays['spans'].tolist() if len(arrays['spans']) else None
                chosen.append(data)
            gallery.gallery(scene,chosen,out,pdf)
            # Keep each report self-contained; replace only an asset URL.
            html=visual/(scene+'.html');html.write_text(html.read_text().replace('../../navigation_free_equations_20261105/visual_gallery/plotly.min.js','plotly.min.js'))
    links=['<h1>Fresh matched30-scene navigation</h1><p>Complete original synthetic solids, roof cutaway, native occupied/free, every method and all seed0 tasks. Not camera RGB.</p>']
    for s in contract['scenes']:links.append(f'<h2>{s}</h2><a href="{s}.html">Interactive3D</a><br><img width="95%" src="{s}-3d.jpg"><img width="95%" src="{s}-paths.jpg">')
    (visual/'index.html').write_text('<!doctype html><meta charset="utf-8">'+'\n'.join(links))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--mode',choices=['evaluate','report'],default='evaluate')
    p.add_argument('--workers',type=int,default=6);p.add_argument('--output',type=Path,default=Path('/runs/navigation-matched-report-20261106'));args=p.parse_args()
    if args.mode=='report':report(args);return
    start=time.perf_counter();manifest=json.loads((args.root/'manifest.json').read_text());scenes=manifest['contract']['scenes']
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(evaluate_scene,(str(args.root),s)) for s in scenes];status=[]
        for f in as_completed(jobs):status.append(f.result());save(args.root/'evaluation_status.json',status)
    save(args.root/'evaluation_complete.json',dict(scenes=len(status),wall_s=time.perf_counter()-start,workers=args.workers,queries=sum(r['queries'] for r in status)))

if __name__=='__main__':main()
