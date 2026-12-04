#!/usr/bin/env python3
"""Native depth integration of the pre-registered 10 x 3 benchmark."""
import argparse,json,os,sys,time,subprocess
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from gmmapro.navigation.narrow_benchmark import AXES,specs,construct,valid_centers,reference_tasks
from gmmapro.navigation.ompl_common import save,sha,ray_scene,distance
from gmmapro.navigation.se3_body import EllipsoidBody,SE3Collision
from gmmapro.navigation.se3_planner import SE3MeshValidator
from gmmapro.navigation.pose_spline_contract import WorkspacePoseDomain

REPO=Path(__file__).resolve().parents[1]


def prepare(root,spec,views):
    import open3d as o3d
    from gmmapro.backends.gmmap_instance import load_native_module,native_config_from_camera
    out=root/'inputs'/spec['scene'];out.mkdir(parents=True,exist_ok=True)
    hashes={str(p.relative_to(REPO)):sha(p) for p in [Path(__file__).resolve(),REPO/'src/gmmapro/navigation/narrow_benchmark.py',REPO/'src/gmmapro/navigation/stair_domain.py']}
    if (out/'manifest.json').exists():
        previous=json.loads((out/'manifest.json').read_text())
        assert previous['generator_hashes']==hashes and previous['spec']==spec and previous['views']==views
        return
    tri,lo,hi,meta=construct(spec);save(out/'geometry.json',meta);np.savez_compressed(out/'mesh.npz',triangles=tri)
    body=EllipsoidBody(AXES);validator=SE3MeshValidator(tri,body,lo,hi);domain=WorkspacePoseDomain(body,lo,hi)
    if meta.get('support_regions') is not None:
        from gmmapro.navigation.stair_domain import StairSupportDomain
        domain=StairSupportDomain(body,lo,hi,meta['support_regions'])
    tasks=reference_tasks(meta);audit=[]
    for t in tasks:
        witness=np.array(t.pop('reference_witness'));ok=all(domain.segment(a,b) and validator.segment(a,b) for a,b in zip(witness[:-1],witness[1:]))
        assert ok,(spec['scene'],t['task'],'constructive physical path invalid; benchmark not ready')
        t['reference_straight']=bool(validator.segment(np.array(t['start']),np.array(t['goal'])))
        audit.append(dict(task=t['task'],reference_witness=witness.tolist(),reference_feasible=True,
                          witness_length_m=float(np.linalg.norm(np.diff(witness[:,:3],axis=0),axis=1).sum())))
    rayscene=ray_scene(tri);rng=np.random.default_rng(2810)
    pool=rng.uniform(lo+.22,hi-.22,(20000,3));pool=pool[valid_centers(pool,meta)];pool=pool[distance(rayscene,pool)>.20]
    assert len(pool)>100
    native=load_native_module();h,w=96,128;K=np.array([[64,0,63.5],[0,64,47.5],[0,0,1.]])
    cfg=native_config_from_camera(h,w,K,20.,2,minimum_lines=2,minimum_pixels=20,min_gaussian_length=.08,native_module=native)
    mapper=native.InstanceMap(cfg);yy,xx=np.mgrid[:h,:w];camera=np.stack([(xx-cfg.cx)/cfg.fx,(yy-cfg.cy)/cfg.fy,np.ones_like(xx)],-1)
    depths=[];poses=[];cloud=[];times=[];tick=time.perf_counter()
    for i in range(views):
        origin_id=(i*251+19)%len(pool);target_id=(i*353+711)%len(pool)
        if target_id==origin_id:target_id=(target_id+1)%len(pool)
        origin=pool[origin_id];target=pool[target_id];f=target-origin;f/=np.linalg.norm(f)
        up=np.array([0.,0.,1.]) if abs(f[2])<.95 else np.array([0.,1.,0.]);right=np.cross(f,up);right/=np.linalg.norm(right);R=np.stack([right,np.cross(f,right),f],1)
        directions=camera@R.T;rays=np.concatenate([np.broadcast_to(origin,directions.shape),directions],-1).astype(np.float32)
        d=rayscene.cast_rays(o3d.core.Tensor(rays),nthreads=2)['t_hit'].numpy();d=np.where(np.isfinite(d)&(d>.02)&(d<20),d,0).astype(np.float32)
        T=np.eye(4,dtype=np.float32);T[:3,:3]=R;T[:3,3]=origin;t=time.perf_counter();mapper.integrate_depth(d,T);times.append(time.perf_counter()-t)
        depths.append(d);poses.append(T);cloud.append((origin+directions*d[:,:,None])[d>0][::4])
        if i%20==0:save(out/'progress.json',dict(frame=i,frames=views,elapsed_s=time.perf_counter()-tick))
    mapper.save(str(out/'map.gmmap'));counts={};excluded={}
    for occupied in [True,False]:
        allrows=mapper.query_components(np.full(3,-1e4,np.float32),np.full(3,1e4,np.float32),occupied)
        if not occupied:assert all(not x.get('instance_evidence') for x in allrows)
        rows=[x for x in allrows if x['covariance_factor_valid']];factor=np.asarray([x['covariance_factor'] for x in rows]).reshape(-1,3,3)
        name='occupied' if occupied else 'free';counts[name]=len(rows);excluded[name]=[x['component_id'] for x in allrows if not x['covariance_factor_valid']]
        np.savez_compressed(out/f'{name}_geometry.npz',means=np.asarray([x['mean'] for x in rows]).reshape(-1,3),covariances=factor@factor.transpose(0,2,1),component_ids=np.asarray([x['component_id'] for x in rows],np.uint64))
    np.savez_compressed(out/'observations.npz',depth=depths,poses=poses);np.savez_compressed(out/'observed_points.npz',points=np.vstack(cloud))
    occ=np.load(out/'occupied_geometry.npz');collision=SE3Collision(body,occ['means'],occ['covariances']*4)
    for t,row in zip(tasks,audit):
        a,b=np.array(t['start']),np.array(t['goal']);row['native_endpoints_valid']=bool(collision(a) and collision(b))
        witness=np.array(row['reference_witness']);row['native_witness_valid']=bool(all(collision(x,y) for x,y in zip(witness[:-1],witness[1:])))
        # This witness is diagnostic only. Failure does NOT prove map disconnection.
    save(out/'reference_audit.json',dict(rows=audit,planner_access=False,note='native witness rejection is NOT a proof of no native path; all tasks retained'))
    save(out/'tasks.json',dict(tasks=tasks,expected=10,bounds=dict(lo=lo.tolist(),hi=hi.tolist()),body_axes=AXES,
        cohort='graded_'+spec['difficulty'],difficulty=spec['difficulty'],family=spec['family'],units='metres',support_regions=meta.get('support_regions'),
        note='pre-registered physical-feasible pairs; no planner-success or native-path filtering'))
    save(out/'manifest.json',dict(scene=spec['scene'],spec=spec,source_kind=meta['source'],units='metres',generator_hashes=hashes,
        native_binding_sha256=sha(native.__file__),views=views,components=counts,invalid_covariance_excluded_ids=excluded,
        build_s=time.perf_counter()-tick,integration_s=times,native_config={k:getattr(cfg,k) for k in dir(cfg) if not k.startswith('_')},
        map_bytes=(out/'map.gmmap').stat().st_size,synthetic_depth_online_native_integration=True,free_has_no_instance_evidence=True,
        task_complete=True,reference_feasible_tasks=10,native_valid_endpoint_tasks=sum(x['native_endpoints_valid'] for x in audit),
        native_valid_witness_tasks=sum(x['native_witness_valid'] for x in audit)))
    print(spec['scene'],counts,'map seconds',time.perf_counter()-tick,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/navigation-graded-v1'));p.add_argument('--scene');p.add_argument('--workers',type=int,default=4);p.add_argument('--views',type=int,default=160);a=p.parse_args()
    catalog=specs()
    if a.scene:
        prepare(a.root,next(s for s in catalog if s['scene']==a.scene),a.views);return
    a.root.mkdir(parents=True,exist_ok=True);specfile=a.root/'scene_catalog.json'
    if specfile.exists():assert json.loads(specfile.read_text())==catalog
    else:save(specfile,catalog)
    def run(s):
        folder=a.root/'inputs'/s['scene'];folder.mkdir(parents=True,exist_ok=True)
        with (folder/'prepare.log').open('a') as log:
            r=subprocess.run([sys.executable,__file__,'--root',str(a.root),'--scene',s['scene'],'--views',str(a.views)],stdout=log,stderr=subprocess.STDOUT)
        return dict(scene=s['scene'],returncode=r.returncode)
    statuses=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for f in as_completed([pool.submit(run,s) for s in catalog]):
            statuses.append(f.result());save(a.root/'prepare_status.json',statuses);print(statuses[-1],flush=True)
    save(a.root/'prepare_complete.json',dict(scenes=30,failed=[s for s in statuses if s['returncode']]))
    assert all(s['returncode']==0 for s in statuses),'input construction failures retained'


if __name__=='__main__':main()
