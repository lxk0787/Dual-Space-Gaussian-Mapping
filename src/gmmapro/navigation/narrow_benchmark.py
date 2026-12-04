"""Pre-registered metric narrow-passage fixtures, never score-selected.

Geometry and a constructive reference witness belong to input construction /
independent audit only. Neither the witness nor original mesh is given to a
planner. These are synthetic benchmark families, NOT official HRM scenes.
"""
import numpy as np
from scipy.spatial.transform import Rotation

AXES = [.28, .12, .10]
FAMILIES = ['single_door', 'offset_rooms', 'alternating_rooms', 'serpentine',
            'ascending_windows', 'alternating_windows', 'rolled_windows',
            'warehouse', 'pillar_rooms', 'cluttered_rooms']
LEVELS = {
    'easy': dict(length=6., width=1.2, height=1., gates=2, offset=.22, roll=0., clutter=2, yaw=0.),
    'medium': dict(length=8., width=.72, height=.60, gates=3, offset=.55, roll=15., clutter=5, yaw=25.),
    'hard': dict(length=10., width=.36, height=.32, gates=4, offset=.85, roll=35., clutter=9, yaw=60.),
}


def specs():
    rows=[dict(scene=f'{level}_{i+1:02d}_{family}', difficulty=level,
                 family=family, family_id=i, seed=28100+i, **params)
            for level, params in LEVELS.items() for i, family in enumerate(FAMILIES)]
    for row,kind in zip(rows[-3:],['single','switchback','dual']):
        row.update(scene=f'hard_{row["family_id"]+1:02d}_two_storey_{kind}',length=12.,stair_kind=kind)
    return rows


def box_triangles(center, size, rotation=None):
    c=np.asarray(center,float);s=np.asarray(size,float)/2
    assert np.all(s>0)
    v=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],float)*s
    if rotation is not None:v=v@np.asarray(rotation).T
    v+=c
    f=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
    return v[f]


def construct(spec):
    if spec['difficulty']=='hard' and spec['family_id']>=7:
        return construct_stairs(spec)
    L=spec['length'];lo=np.zeros(3);hi=np.array([L,4.,3.]);parts=[];gates=[]
    family=spec['family'];i=spec['family_id'];n=1 if family=='single_door' else spec['gates']
    xs=np.linspace(1.6,L-1.6,n) if n>1 else np.array([L/2])
    off=spec['offset'];width=spec['width'];height=spec['height']
    def box(c,size,R=None,role='obstacle'):
        parts.append(dict(center=np.asarray(c).tolist(),size=np.asarray(size).tolist(),
                          rotation=(np.eye(3) if R is None else R).tolist(),role=role))
    for j,x in enumerate(xs):
        sign=1 if j%2==0 else -1
        y=2.;z=1.5;roll=0.
        if family in ['offset_rooms','alternating_rooms','warehouse','pillar_rooms','cluttered_rooms']:y+=off*sign
        if family=='offset_rooms':y=2.+off*(j/max(1,n-1)-.5)
        if family=='serpentine':y+=off*np.sin((j+1)*np.pi/2+.4)
        if family=='ascending_windows':z+=off*.60*(2*j/max(1,n-1)-1)
        if family=='alternating_windows':z+=off*.60*sign;y+=off*.4*sign
        if family=='rolled_windows':roll=spec['roll']*sign;y+=off*.5*sign
        if family=='single_door':y+=off
        R=Rotation.from_euler('x',roll,degrees=True).as_matrix();c=np.array([x,y,z])
        h=3. if family in ['single_door','offset_rooms','alternating_rooms','serpentine','warehouse','pillar_rooms','cluttered_rooms'] else height
        # Four oversized frame blocks close the entire chamber cross-section,
        # including after rolling; boundary box prevents going around the wall.
        for side in [-1,1]:
            q=np.array([0,side*(width/2+3),0]);box(c+R@q,[.16,6.,12.],R,'wall')
            if h<3.:
                q=np.array([0,0,side*(h/2+3)]);box(c+R@q,[.16,width,6.],R,'wall')
        gates.append(dict(center=c.tolist(),rotation=R.tolist(),width_m=width,height_m=h,roll_deg=roll))
    # Clutter is generated without planner outcomes and is kept away from the
    # constructive route. Closed frame walls remain the bottlenecks.
    route=[np.array([.65,2,1.5])]
    for gate in gates:
        c=np.array(gate['center']);route.extend([c+[-.48,0,0],c+[.48,0,0]])
    route.append(np.array([L-.65,2,1.5]));route=np.array(route)
    rng=np.random.default_rng(spec['seed']);extra=spec['clutter'] if family in ['warehouse','pillar_rooms','cluttered_rooms'] else 0
    for _ in range(2000):
        if sum(p['role']=='furniture' for p in parts)>=extra:break
        size=np.array([.30,.30,1.4]) if family=='pillar_rooms' else np.array([.45,.55,1.2])
        c=rng.uniform([1.,.5,.8],[L-1.,3.5,2.2])
        a,b=route[:-1],route[1:];d=b-a;t=np.clip(np.einsum('ij,ij->i',c-a,d)/np.einsum('ij,ij->i',d,d),0,1)
        if np.min(np.linalg.norm(a+t[:,None]*d-c,axis=1))<np.linalg.norm(size)/2+.55:continue
        if min(abs(c[0]-x) for x in xs)<.5:continue
        box(c,size,role='furniture')
    tri=[box_triangles(hi/2,hi)]
    tri.extend(box_triangles(p['center'],p['size'],p['rotation']) for p in parts)
    return np.concatenate(tri),lo,hi,dict(spec=spec,parts=parts,gates=gates,route_centers=route.tolist(),
        units='metres',source='constructed parametric benchmark; not official HRM / real RGB',
        design_clearance_lateral_m=(width-2*AXES[1])/2)


def valid_centers(points,meta):
    points=np.asarray(points);hi=np.array(meta.get('bounds_upper',[meta['spec']['length'],4.,3.]))
    valid=np.all((points>0)&(points<hi),axis=1)
    for p in meta['parts']:
        local=(points-np.array(p['center']))@np.array(p['rotation'])
        valid&=~np.all(abs(local)<np.array(p['size'])/2,axis=1)
    return valid


def reference_tasks(meta,number=10):
    """Exact same endpoint offsets across difficulty for each family.

    Constructive piecewise-pose path establishes physical feasibility without
    selecting tasks that a tested planner can solve. Native map may still block
    it: that is separately recorded, not repaired or filtered by result.
    """
    if meta.get('support_regions') is not None:return stair_tasks(meta,number)
    spec=meta['spec'];rng=np.random.default_rng(9920+spec['family_id']);tasks=[]
    for k in range(number):
        offsets=rng.uniform(-.12,.12,(2,2));a=np.r_[.65,2+offsets[0,0],1.5+offsets[0,1],Rotation.from_euler('z',spec['yaw'],degrees=True).as_quat()]
        b=np.r_[spec['length']-.65,2+offsets[1,0],1.5+offsets[1,1],Rotation.from_euler('z',-spec['yaw'],degrees=True).as_quat()]
        points=[a,np.r_[a[:3],[0,0,0,1]]]
        for gate in meta['gates']:
            c=np.array(gate['center']);q=Rotation.from_matrix(gate['rotation']).as_quat()
            points.extend([np.r_[c+[-.48,0,0],q],np.r_[c+[.48,0,0],q]])
        points.extend([np.r_[b[:3],[0,0,0,1]],b])
        tasks.append(dict(task=k,start=a.tolist(),goal=b.tolist(),reference_witness=np.asarray(points).tolist(),
                          kind='pre_registered_cross_chamber',reference_straight=None))
    return tasks


def construct_stairs(spec):
    """Two metric floors, physical risers/treads and two-layer support domain."""
    kind=['single_stair','switchback_stair','dual_stair'][spec['family_id']-7]
    hi=np.array([12.,8.,5.4]);lo=np.zeros(3);parts=[];regions=[];step=.4;rise=.16;upper=2.56
    def add(c,size,role):
        parts.append(dict(center=list(c),size=list(size),rotation=np.eye(3).tolist(),role=role))
    def support(x0,x1,y0,y1,z):
        regions.append(dict(lower=[x0,y0,z+.42],upper=[x1,y1,z+.70],surface_z=z))
    if kind=='switchback_stair':holes=[(3.,6.8,1.2,4.8)]
    elif kind=='dual_stair':holes=[(3.,9.4,1.2,2.8),(3.,9.4,5.2,6.8)]
    else:holes=[(3.,9.4,1.2,2.8)]
    xs=sorted(set([0.,12.]+[v for h in holes for v in h[:2]]));ys=sorted(set([0.,8.]+[v for h in holes for v in h[2:]]))
    for x0,x1 in zip(xs[:-1],xs[1:]):
        for y0,y1 in zip(ys[:-1],ys[1:]):
            x=(x0+x1)/2;y=(y0+y1)/2
            hole=any(a<x<b and c<y<d for a,b,c,d in holes)
            if not hole:
                add([x,y,upper-.06],[x1-x0,y1-y0,.12],'upper_floor')
                support(x0,x1,y0,y1,0.);support(x0,x1,y0,y1,upper)
    def flight(x0,y,n,z0=0.,reverse=False):
        centers=[]
        for j in range(n):
            x=x0+(-1 if reverse else 1)*(j+.5)*step;top=z0+(j+1)*rise
            add([x,y,top/2],[step,1.6,top],'stair_tread')
            support(x-step/2,x+step/2,y-.8,y+.8,top)
            centers.append([x,y,top+.56])
        return centers
    if kind=='switchback_stair':
        first=flight(3.,2.,8);second=flight(6.2,4.,8,1.28,True)
        add([6.5,3.,.64],[.6,3.6,1.28],'landing');support(6.2,6.8,1.2,4.8,1.28)
        centerline=[[.8,6.,.56],[2.6,2.,.56]]+first+[[6.5,2.,1.84],[6.5,4.,1.84]]+second+[[2.6,4.,3.12],[.8,6.,3.12]]
    else:
        first=flight(3.,2.,16)
        if kind=='dual_stair':flight(3.,6.,16)
        centerline=[[.8,6.,.56],[2.6,2.,.56]]+first+[[9.8,2.,3.12],[9.8,7.3,3.12],[.8,7.3,3.12],[.8,6.,3.12]]
    # Upper/lower floor furniture, away from the certified construction route.
    for z in [.65,upper+.65]:
        for x,y in [(1.4,.5),(10.8,4.)]:add([x,y,z],[.5,.7,1.3],'furniture')
    tri=[box_triangles(hi/2,hi)]+[box_triangles(p['center'],p['size']) for p in parts]
    return np.concatenate(tri),lo,hi,dict(spec=spec,parts=parts,gates=[],route_centers=centerline,units='metres',
        source='constructed two-storey stair benchmark; nominal support envelope, not articulated gait',
        stair_kind=kind,stair_rise_m=rise,stair_tread_m=step,stair_width_m=1.6,floor_height_m=upper,
        support_regions=regions,bounds_upper=hi.tolist(),design_clearance_lateral_m=None)


def stair_tasks(meta,number):
    rng=np.random.default_rng(9920+meta['spec']['family_id']);tasks=[]
    for k in range(number):
        line=np.array(meta['route_centers']);delta=rng.uniform(-.10,.10,(2,2));line[0,:2]+=delta[0];line[-1,:2]+=delta[1]
        path=np.c_[line,np.tile([0,0,0,1.],(len(line),1))]
        a=path[0].copy();b=path[-1].copy();a[3:]=Rotation.from_euler('z',60,degrees=True).as_quat();b[3:]=Rotation.from_euler('z',-60,degrees=True).as_quat()
        path=np.vstack([a,path,b])
        tasks.append(dict(task=k,start=a.tolist(),goal=b.tolist(),reference_witness=path.tolist(),
                          kind='lower_to_upper_floor_supported',reference_straight=False))
    return tasks
