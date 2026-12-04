#!/usr/bin/env python3
"""Pose optimization ablation on ALL frozen free-assisted SE3 initializers.

No geometry, VLM, GPU or RRT re-run. Reference validation cannot select which
path is optimized or trigger a fallback: decisions use native geometry only.
"""
import copy
import argparse
import json
from pathlib import Path
import resource
import time
import numpy as np
from gmmapro.navigation.ompl_common import save,sha
from gmmapro.navigation.ground_domain import GroundSupport
from gmmapro.navigation.se3_body import EllipsoidBody,SE3Collision,angular_distance
from gmmapro.navigation.se3_planner import GroundPoseDomain,SE3MeshValidator
from gmmapro.navigation.se3_refinement import refine_se3
from gmmapro.navigation.certified_free import CertifiedFreeAtlas

ROOT=Path('/root/gmmappro');RUN=Path('/runs/ground-se3-20261026')


def read(p):return json.loads(Path(p).read_text())


def main():
    global RUN
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=RUN)
    RUN=parser.parse_args().root.resolve()
    cfg=read(RUN/'config.resolved.json')
    for scene in cfg['scenes']:
        packet=read(Path(cfg['tasks_source'])/scene/'tasks.json');source=Path(packet['source'])
        meta=read(source/'manifest.json');s=meta['scale'];origin=np.array(meta['offset'])
        obs=np.load(source/'observed_points.npz')['points'][::8]/s+origin
        support=GroundSupport(obs,height=cfg['body_height_m'],support_radius=cfg['support_radius_m'])
        body=EllipsoidBody(cfg['body_axes_m']);occ=np.load(source/'occupied_geometry.npz');free=np.load(source/'free_geometry.npz')
        means=occ['means']/s+origin;Q=occ['covariances']/s**2*cfg['occupied_sigma']**2
        lo=np.array(packet['bounds']['lo']);hi=np.array(packet['bounds']['hi'])
        domain=GroundPoseDomain(support,body,lo,hi,cfg['max_tilt_degrees'])
        atlas=CertifiedFreeAtlas(means,Q,free['means']/s+origin,free['covariances']/s**2,lo,hi,radius=0,
            component_ids=free['component_ids'],max_cells=cfg['free_atlas_max_cells'],proposal_sigma=cfg['free_proposal_sigma'])
        collision=SE3Collision(body,means,Q,atlas=atlas);verify=SE3Collision(body,means,Q)
        validator=SE3MeshValidator(np.load(source/'mesh.npz')['triangles']/s+origin,body,lo,hi)
        for seed in cfg['seeds']:
            initial=RUN/scene/'rotating_body_free'/('seed-'+str(seed))/'results.json'
            result=read(initial);out=RUN/scene/'rotating_free_refined'/('seed-'+str(seed))/'results.json'
            contract=dict(initial_path=str(initial),initial_sha256=sha(initial),
                code={p:sha(ROOT/p) for p in ['scripts/refine-ground-se3-results.py','src/gmmapro/navigation/se3_refinement.py']},
                parameters=dict(translation_trust=.08,rotation_trust=.2,overlap_weight=.001,maxiter=20))
            if out.exists():assert read(out)['refinement_contract']==contract;continue
            result=copy.deepcopy(result);result['manifest']['method']='rotating_free_refined'
            result['refinement_contract']=contract
            for row,task in zip(result['rows'],packet['tasks']):
                tick=time.perf_counter()
                if row['poses'] is None or not row['native_model_clear'] or not row['ground_supported']:
                    row['refinement']=dict(accepted=False,reason='no_native_valid_initializer',fallback=True);continue
                path=np.array(row['poses'])
                try:new,details=refine_se3(path,collision,domain)
                except Exception as e:new,details=path,dict(accepted=False,reason=repr(e),fallback=True)
                row['query_s']+=time.perf_counter()-tick;row['refinement']=details
                row['poses']=new.tolist();tick=time.perf_counter()
                start=np.r_[task['start'],[0,0,0,1]];goal=np.r_[task['goal'],[0,0,0,1]]
                row['validation']=validator.validate(new,start,goal)
                row['native_model_clear']=all(verify(a,b) for a,b in zip(new[:-1],new[1:]))
                row['ground_supported']=all(domain.segment(a,b) for a,b in zip(new[:-1],new[1:]))
                row['validation_s']=time.perf_counter()-tick
                row['max_orientation_change_rad']=max(angular_distance(new[0],p) for p in new)
                row['success']=bool(row['solver_success'] and row['validation']['valid'] and row['native_model_clear'] and row['ground_supported'])
            result['peak_rss_bytes']=max(result['peak_rss_bytes'],resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
            save(out,result);print(scene,seed,'refined',sum(r['refinement']['accepted'] for r in result['rows']),'valid',sum(r['success'] for r in result['rows']),flush=True)


if __name__=='__main__':main()
