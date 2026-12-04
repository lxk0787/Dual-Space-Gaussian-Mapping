#!/usr/bin/env python3
"""Make lightweight, geometry-only adapters for OMPL.app Collada scenes.

This does not copy or claim OMPL ground-truth meshes.  It extracts static
surface vertices, writes a planner PLY, and creates an explicit task packet.
The resulting occupied NPZ is a deterministic sparse geometry adapter; a
native GMMap depth run is a separate step.
"""
import argparse, hashlib, json, re
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from plyfile import PlyData, PlyElement


def parse_cfg(path):
    text=path.read_text()
    def val(k):
        m=re.search(r'^\s*'+re.escape(k)+r'\s*=\s*(.*?)\s*$',text,re.M); return m.group(1) if m else None
    def vec(prefix):
        z=[val(prefix+'.'+x) for x in ('x','y','z')]
        return [float(x) for x in z] if all(x is not None for x in z) else None
    return dict(name=val('name') or path.stem,start=vec('start'),goal=vec('goal'),
                lo=vec('volume.min'),hi=vec('volume.max'),world=val('world'),robot=val('robot'))


def collada_vertices(path):
    root=ET.parse(path).getroot(); ns={'c':'http://www.collada.org/2005/11/COLLADASchema'}; out=[]
    for mesh in root.findall('.//c:geometry/c:mesh',ns):
        sources={}
        for src in mesh.findall('c:source',ns):
            arr=src.find('c:float_array',ns)
            if arr is None: continue
            vals=np.fromstring(arr.text or '',sep=' ',dtype=float)
            acc=src.find('c:technique_common/c:accessor',ns); stride=int(acc.get('stride','3')) if acc is not None else 3
            sources[src.get('id')]=(vals.reshape(-1,stride)[:,:3],stride)
        vertices={}
        for vv in mesh.findall('c:vertices',ns):
            inp=vv.find("c:input[@semantic='POSITION']",ns)
            if inp is not None: vertices[vv.get('id')]=sources[inp.get('source').lstrip('#')][0]
        for prim in list(mesh.findall('c:triangles',ns))+list(mesh.findall('c:polylist',ns)):
            inp=prim.findall('c:input',ns); vertex_in=next((x for x in inp if x.get('semantic')=='VERTEX'),None)
            if vertex_in is None: continue
            pos=vertices[vertex_in.get('source').lstrip('#')]; maxoff=max(int(x.get('offset','0')) for x in inp)+1
            p=np.fromstring((prim.findtext('c:p',default='',namespaces=ns)),sep=' ',dtype=int)
            if prim.tag.endswith('triangles'):
                ids=p.reshape(-1,maxoff)[:,int(vertex_in.get('offset','0'))]; out.append(pos[ids])
            else:
                counts=[int(x) for x in prim.findtext('c:vcount',default='',namespaces=ns).split()]
                off=0; rows=[]
                for count in counts:
                    ids=p[off:off+count*maxoff].reshape(count,maxoff)[:,int(vertex_in.get('offset','0'))]
                    rows.append(pos[ids]); off+=count*maxoff
                out.extend(rows)
    if not out: raise ValueError('no Collada POSITION/TRIANGLES geometry in '+str(path))
    return np.unique(np.concatenate(out),axis=0)


def write_ply(points,path,scale):
    arr=np.empty(len(points),dtype=[('x','f4'),('y','f4'),('z','f4'),('scale_0','f4'),('scale_1','f4'),('scale_2','f4'),('rot_0','f4'),('rot_1','f4'),('rot_2','f4'),('rot_3','f4'),('f_dc_0','f4'),('f_dc_1','f4'),('f_dc_2','f4'),('opacity','f4')])
    for k,x in zip(('x','y','z'),points.T):arr[k]=x
    for k in ('scale_0','scale_1','scale_2'):arr[k]=np.log(scale)
    arr['rot_0']=1.;arr['opacity']=4.
    PlyData([PlyElement.describe(arr,'vertex')],text=False).write(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/data/external/navigation_benchmarks/omplapp/resources/3D'));p.add_argument('--out',type=Path,required=True);p.add_argument('--scenes',default='Easy,Twistycool,Apartment');p.add_argument('--max-points',type=int,default=16000);a=p.parse_args()
    for name in a.scenes.split(','):
        cfg=a.root/(name+'.cfg'); c=parse_cfg(cfg); pts=collada_vertices(a.root/c['world'])
        if len(pts)>a.max_points: pts=pts[np.linspace(0,len(pts)-1,a.max_points,dtype=int)]
        scale=float(np.clip(np.median(np.linalg.norm(pts[1:]-pts[:-1],axis=1))*1.5,.05,2.0))
        d=a.out/name;(d/'geometry').mkdir(parents=True,exist_ok=True);write_ply(pts,d/'scene.ply',scale)
        means=pts;cov=np.tile(np.eye(3)[None]*scale**2,(len(pts),1,1))
        np.savez_compressed(d/'geometry/occupied_geometry.npz',means=means,covariances=cov,component_ids=np.arange(len(pts),dtype=np.uint64))
        np.savez_compressed(d/'geometry/free_geometry.npz',means=np.empty((0,3)),covariances=np.empty((0,3,3)),component_ids=np.empty((0,),dtype=np.uint64))
        task=dict(id=0,start=c['start']+[0.],goal=c['goal']+[0.])
        tasks=dict(asset=str(cfg),bounds={'lo':c['lo'],'hi':c['hi']},robot={'semi_axes':[.35,.25,.25]},seeds={str(i):[dict(task) for _ in [0]] for i in range(3)},protocol='OMPL.app cfg start/goal; adapter geometry, not native GMMap')
        (d/'tasks.json').write_text(json.dumps(tasks,indent=2)+'\n')
        (d/'manifest.json').write_text(json.dumps(dict(scene=name,config=str(cfg),world=str(a.root/c['world']),robot=c['robot'],source_sha256=hashlib.sha256((a.root/c['world']).read_bytes()).hexdigest(),points=len(pts),initial_sigma=scale,geometry_kind='sparse Collada surface adapter; GMMap native run pending'),indent=2)+'\n')


if __name__=='__main__':main()
