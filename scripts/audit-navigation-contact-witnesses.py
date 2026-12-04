#!/usr/bin/env python3
"""Read-only positive-contact / unresolved-certificate audit, no replanning.

Do not label a conservative verifier rejection as a proved collision. Search
valid points on each rejected RRT segment for original-triangle contact
witnesses. A found point is a positive witness; absence is NOT a free-space
proof. Completed safe-prefix certificates provide the separate positive free
proof. Frozen primary success flags are never overwritten.
"""
import argparse,json
from pathlib import Path
import numpy as np
from gmmapro.navigation.ompl_common import save,sha
from gmmapro.navigation.se3_planner import triangle_distance_to_origin


def witness(a,b,triangles,radius=.23):
    """A valid segment point + surface distance, or None (not a clearance claim)."""
    a,b=np.asarray(a,float)[:3],np.asarray(b,float)[:3];tri=np.asarray(triangles,float)
    r=radius*(1+1e-7)
    ids=np.flatnonzero(np.all(tri.max(1)>=np.minimum(a,b)-r,axis=1)&np.all(tri.min(1)<=np.maximum(a,b)+r,axis=1))
    if not len(ids):return None
    q=tri[ids];u=b-a;uu=float(u@u);best=None
    def consider(t,faces):
        nonlocal best
        t=np.clip(np.broadcast_to(t,(len(faces),)),0.,1.);p=a+t[:,None]*u
        dist=triangle_distance_to_origin(faces-p[:,None,:]);k=int(np.argmin(dist))
        if best is None or dist[k]<best['distance_m']:
            best=dict(center=p[k].tolist(),t=float(t[k]),distance_m=float(dist[k]),
                surface_clearance_m=float(dist[k]-radius))
    consider(0.,q);consider(1.,q)
    # Plane-foot candidates are actual points on the segment. Computing the
    # triangle distance afterwards avoids a fragile barycentric intersection
    # classifier. Even outside a triangle, any found contact is a valid witness.
    normal=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);den=normal@u
    foot=np.divide(np.einsum('ni,ni->n',q[:,0]-a,normal),den,out=np.full(len(q),.5),where=den!=0)
    consider(foot,q)
    # Interior stationary points of segment-edge squared distance. Clamping
    # always leaves a real point on the segment; never use absence as a proof.
    for edge in [(0,1),(1,2),(2,0)]:
        v=q[:,edge[1]]-q[:,edge[0]];w=a-q[:,edge[0]];vv=np.einsum('ni,ni->n',v,v)
        uv=v@u;uw=w@u;vw=np.einsum('ni,ni->n',v,w);det=uu*vv-uv*uv
        s=np.divide(uv*vw-vv*uw,det,out=np.full(len(q),.5),where=det>0)
        consider(s,q)
        if uu>0:
            consider(-uw/uu,q);consider((uv-uw)/uu,q)
    return best if best['distance_m']<=r else None


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    manifest=json.loads((args.root/'manifest.json').read_text());rows=[];meshes={}
    for scene in manifest['contract']['scenes']:
        for method in manifest['contract']['methods']:
            for path in sorted((args.root/'evaluated'/scene/method).glob('query-*.json')):
                r=json.loads(path.read_text())
                if r['success']:continue
                entry={k:r[k] for k in ['scene','method','seed','task','physical_validation','safe_prefix_reason','safe_prefix_goal_distance_m']}
                if r['safe_prefix_reason']=='all_certified' and max(r['endpoint_errors_m'])<2e-5:
                    entry['classification']='refinement_certified_entire_path_original_depth_rejection'
                elif r['physical_validation']['reason']=='reference_surface_intersection':
                    entry['classification']='positive_actual_curve_midpoint_contact_within_frozen_tolerance'
                elif method.startswith('rrt'):
                    if scene not in meshes:meshes[scene]=np.load(Path('/runs/navigation-ground-field-v1/inputs')/scene/'mesh.npz')['triangles']
                    route=np.load(r['prediction'])['path'];found=None
                    for segment,(a,b) in enumerate(zip(route[:-1],route[1:])):
                        found=witness(a,b,meshes[scene])
                        if found is not None:found['segment']=segment;break
                    entry['classification']='positive_segment_point_contact_within_frozen_tolerance' if found else 'unresolved_no_positive_witness_found'
                    entry['witness']=found
                else:entry['classification']='unresolved_no_positive_witness_found'
                rows.append(entry)
    summary=[]
    for method in manifest['contract']['methods']:
        rr=[r for r in rows if r['method']==method];recover=sum(r['classification'].startswith('refinement_certified') for r in rr)
        positive=sum(r['classification'].startswith('positive_') for r in rr)
        n=len(manifest['contract']['scenes'])*len(manifest['contract']['seeds'])*manifest['contract']['tasks']
        summary.append(dict(method=method,requests=n,original_acceptances=n-len(rr),original_rejections=len(rr),
            additionally_certified_by_subdivision=recover,certified_after_refinement=n-len(rr)+recover,
            positive_contact_rejections=positive,unresolved_rejections=len(rr)-recover-positive))
    save(args.output/'acceptance_audit.json',dict(summary=summary,rejections=rows,source_sha256=sha(__file__),
        semantics='Frozen primary flags unchanged. Positive witnesses use actual segment points and original triangles. No witness is not proof of clearance; only a completed continuous prefix certificate is credited as refinement.',
        sphere_radius_m=.23,contact_tolerance_m=.23e-7,common_prefix_leaf_extent_m=.001,
        note='CPU/CUDA duplicates have identical paths; a duplicated witness is not independent evidence. No algorithm/threshold tuning or replanning.'))
    lines=['# 独立验收拒绝不等于已证实碰撞','',
        '保留原冻结主指标，不覆盖任何 success。补充区分：真实轨迹点接触见证、连续分段细化后整条路径获认证、以及仍未确定的拒绝。',
        '','|方法|原验收通过/900|原拒绝|细分后新增整路认证|细分后认证/900|正接触见证|未确定|','|---|---:|---:|---:|---:|---:|---:|']
    for r in summary:lines.append('|'+r['method']+'|'+'|'.join(str(r[k]) for k in ['original_acceptances','original_rejections','additionally_certified_by_subdivision','certified_after_refinement','positive_contact_rejections','unresolved_rejections'])+'|')
    lines+=['','正接触采用原球半径及冻结相对1e-7容差，非新的避障半径。witness.surface_clearance_m可区分穿入与容差内接触。未找到见证不冒充安全证明。',
        '','细分认证只是离线验证器深度不足的补充诊断，不把GT反馈给规划器，不据此调参，不修改主表。所有拒绝逐条保存在 acceptance_audit.json。']
    (args.output/'ACCEPTANCE_AUDIT.md').write_text('\n'.join(lines)+'\n')
    print(summary)

if __name__=='__main__':main()
