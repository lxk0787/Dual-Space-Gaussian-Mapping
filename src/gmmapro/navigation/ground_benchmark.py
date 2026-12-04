"""Metric ground-navigation assets; physical reference graph is input audit only.

Complete solids, no elevated apertures. References never enter map planners.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from .narrow_benchmark import box_triangles,construct_stairs
from .se3_body import EllipsoidBody
from .pose_spline_contract import WorkspacePoseDomain
from .stair_domain import StairSupportDomain

RADIUS=.23
HEIGHT=.55
FAMILIES=['offset_doors','serpentine_baffles','pillar_gates','mixed_gates','warehouse',
          'u_courtyard','island_forks','staggered_crates','double_courtyard','pillar_labyrinth']

class FlatGroundDomain(WorkspacePoseDomain):
    def __init__(self,body,lo,hi,height=HEIGHT):
        super().__init__(body,lo,hi);self.height=float(height)
    def __call__(self,p):return super().__call__(p) and abs(p[2]-self.height)<=2e-6
    def segment(self,a,b):return self(a) and self(b)
    def sample(self,rng,rotate=False):return np.r_[rng.uniform(self.lo[:2]+self.body.reach,self.hi[:2]-self.body.reach),self.height,[0,0,0,1]]
    def control_hull_supported(self,cp):return bool(np.max(abs(np.asarray(cp)[:,2]-self.height))<=2e-6)
    def region_for(self,a,b):return np.vstack([np.eye(3),-np.eye(3)]),np.r_[self.hi[:2]-RADIUS,self.height,-self.lo[:2]-RADIUS,-self.height]

class GroundStairDomain(StairSupportDomain):
    """Shared 2 micrometre solver tolerance at exact support-region seams."""
    def __call__(self,p):
        return WorkspacePoseDomain.__call__(self,p) and bool(np.any(np.all(p[:3]>=self.region_lower-2e-6,axis=1)&np.all(p[:3]<=self.region_upper+2e-6,axis=1)))
    def control_hull_supported(self,cp):
        return bool(np.any(np.all(cp[:,:3].min(0)>=self.region_lower-2e-6,axis=1)&np.all(cp[:,:3].max(0)<=self.region_upper+2e-6,axis=1)))

def domain_from_packet(packet):
    body=EllipsoidBody([RADIUS]*3)
    if packet.get('support_regions'):
        return GroundStairDomain(body,packet['bounds']['lo'],packet['bounds']['hi'],packet['support_regions'])
    return FlatGroundDomain(body,packet['bounds']['lo'],packet['bounds']['hi'],packet['ground_height_m'])

def catalog():
    rows=[]
    for difficulty,L,W,gates,gap in [('easy',16.,10.,3,1.8),('medium',24.,14.,4,1.4),('hard',32.,18.,5,1.0)]:
        for i,family in enumerate(FAMILIES):
            s=dict(scene=f'{difficulty}_{i+1:02d}_{family}',difficulty=difficulty,family=family,
                   family_id=i,length=L,width=W,height=3.,gates=gates,gap=gap,seed=7100+i)
            if difficulty=='hard' and i>=7:
                kind=['single','switchback','dual'][i-7];s.update(scene=f'hard_{i+1:02d}_two_storey_{kind}',stair_kind=kind)
            rows.append(s)
    return rows

def cylinder_triangles(center,radius,height,segments=32):
    x,y,z=center;angle=np.arange(segments)*2*np.pi/segments
    lower=np.c_[x+radius*np.cos(angle),y+radius*np.sin(angle),np.full(segments,z-height/2)]
    upper=lower+[0,0,height];tri=[]
    for i in range(segments):
        j=(i+1)%segments
        tri.extend([[lower[i],lower[j],upper[j]],[lower[i],upper[j],upper[i]],
                    [[x,y,z-height/2],lower[j],lower[i]],[[x,y,z+height/2],upper[i],upper[j]]])
    return np.array(tri)

def construct(spec):
    if spec.get('stair_kind'):
        old=dict(spec,family_id=spec['family_id'],difficulty='hard')
        tri,lo,hi,meta=construct_stairs(old);tri[:,:,:2]*=2;hi[:2]*=2
        for p in meta['parts']:
            p['center'][:2]=(np.array(p['center'][:2])*2).tolist();p['size'][:2]=(np.array(p['size'][:2])*2).tolist()
        for r in meta['support_regions']:
            r['lower'][:2]=(np.array(r['lower'][:2])*2).tolist();r['upper'][:2]=(np.array(r['upper'][:2])*2).tolist()
        route=np.array(meta['route_centers']);route[:,:2]*=2;meta['route_centers']=route.tolist()
        meta.update(bounds_upper=hi.tolist(),spec=dict(spec,length=float(hi[0])),source='complete scaled two-storey solids; nominal ground support, no gait dynamics')
        return tri,lo,hi,meta
    L,W,H=spec['length'],spec['width'],spec['height'];lo=np.zeros(3);hi=np.array([L,W,H]);parts=[];family=spec['family']
    def box(c,size,role='obstacle'):
        parts.append(dict(center=list(c),size=list(size),rotation=np.eye(3).tolist(),role=role,shape='box'))
    def cylinder(x,y,r=.42):
        parts.append(dict(center=[x,y,1.25],size=[2*r,2*r,2.5],rotation=np.eye(3).tolist(),role='pillar',shape='cylinder',radius=r))
    xs=np.linspace(L*.23,L*.77,spec['gates']);ys=[W*(.22 if j%2==0 else .78) for j in range(len(xs))]
    if family in ['offset_doors','mixed_gates','pillar_gates','pillar_labyrinth','double_courtyard']:
        if family=='double_courtyard':xs=np.linspace(L*.25,L*.75,3);ys=[W*.18,W*.82,W*.18]
        for j,(x,y) in enumerate(zip(xs,ys)):
            gap=spec['gap']
            if family in ['pillar_gates','pillar_labyrinth'] or (family=='mixed_gates' and j%2):
                radius=.42;pitch=.98
                for cy in np.arange(.35,W+.35,pitch):
                    if abs(cy-y)>radius+gap/2:cylinder(x,cy,radius)
            else:
                left=y-gap/2;right=y+gap/2
                box([x,left/2,1.4],[.30,left,2.8],'partition')
                box([x,(right+W)/2,1.4],[.30,W-right,2.8],'partition')
    elif family in ['serpentine_baffles','warehouse','staggered_crates']:
        for j,x in enumerate(xs):
            top=j%2==0;extent=W*.78
            y=extent/2 if top else W-extent/2
            role='shelf' if family=='warehouse' else 'crate' if family=='staggered_crates' else 'baffle'
            box([x,y,.9],[.65 if role!='baffle' else .25,extent,1.8],role)
            cylinder(x+1.2,W*(.62 if top else .38),.42)
    elif family=='u_courtyard':
        x0,x1=L*.24,L*.72;y0,y1=W*.30,W*.70
        box([(x0+x1)/2,y0,1.0],[x1-x0,.4,2.],'u_arm');box([(x0+x1)/2,y1,1.],[x1-x0,.4,2.],'u_arm')
        box([x1,W/2,1.],[.4,y1-y0+.4,2.],'u_back')
        for x in np.linspace(L*.15,L*.85,5):cylinder(x,W*.90,.35)
    elif family=='island_forks':
        box([L*.50,W*.5,.9],[L*.42,W*.74,1.8],'island')
        for x in np.linspace(L*.25,L*.75,5):
            cylinder(x,W*.10,.20);cylinder(x,W*.90,.20)
    else:raise ValueError(family)
    if family in ['mixed_gates','warehouse','double_courtyard','pillar_labyrinth']:
        # Static small obstacles at chamber centers, not selected from planner output.
        for j,x in enumerate((np.r_[1.,xs]+np.r_[xs,L-1.])/2):
            y=W*(.48 if j%2==0 else .52)
            if family=='warehouse':box([x,y,.6],[1.5,1.2,1.2],'crate')
            else:cylinder(x,y,.45)
    tri=[box_triangles(hi/2,hi)]
    for p in parts:
        tri.append(cylinder_triangles(p['center'],p['radius'],p['size'][2]) if p['shape']=='cylinder' else box_triangles(p['center'],p['size']))
    return np.concatenate(tri),lo,hi,dict(spec=spec,parts=parts,bounds_upper=hi.tolist(),camera_height_m=.95,
        source='complete metric ground-navigation solids; procedural, not official benchmark assets',units='metres')

def point_clear(points,meta,radius=RADIUS+.08):
    p=np.asarray(points)[:,:2];hi=np.array(meta['bounds_upper'])[:2]
    good=np.all((p>=radius)&(p<=hi-radius),axis=1)
    for obj in meta['parts']:
        if obj['center'][2]+obj['size'][2]/2<HEIGHT-radius:continue
        c=np.array(obj['center'][:2]);d=abs(p-c)
        if obj.get('shape')=='cylinder':good&=np.sum((p-c)**2,axis=1)>(obj['radius']+radius)**2
        else:good&=~np.all(d<=np.array(obj['size'][:2])/2+radius,axis=1)
    return good

def segment_clear(a,b,meta,radius=RADIUS+.02):
    a,b=np.asarray(a)[:2],np.asarray(b)[:2];v=b-a;vv=v@v
    if not point_clear(np.array([a,b]),meta,radius).all():return False
    for obj in meta['parts']:
        if obj['center'][2]+obj['size'][2]/2<HEIGHT-radius:continue
        c=np.array(obj['center'][:2])
        if obj.get('shape')=='cylinder':
            t=np.clip((c-a)@v/max(vv,1e-20),0,1)
            if np.linalg.norm(a+t*v-c)<=obj['radius']+radius:return False
        else:
            half=np.array(obj['size'][:2])/2+radius;low,high=0.,1.
            for k in range(2):
                if abs(v[k])<1e-12:
                    if abs(a[k]-c[k])>half[k]:high=-1;break
                else:
                    t=(c[k]+np.array([-half[k],half[k]])-a[k])/v[k];low=max(low,float(t.min()));high=min(high,float(t.max()))
            if high>=low:return False
    return True

def physical_reference_graph(meta,spacing=.1):
    L,W=meta['bounds_upper'][:2];nx,ny=int(round(L/spacing)),int(round(W/spacing))
    xx,yy=np.meshgrid((np.arange(nx)+.5)*spacing,(np.arange(ny)+.5)*spacing,indexing='ij');points=np.c_[xx.ravel(),yy.ravel()]
    clear=point_clear(points,meta).reshape(nx,ny);indices=np.arange(nx*ny).reshape(nx,ny);ii=[];jj=[];weights=[]
    for dx,dy in [(1,0),(0,1),(1,1),(1,-1)]:
        xa=slice(0,nx-dx);xb=slice(dx,nx);ya=slice(max(0,-dy),min(ny,ny-dy));yb=slice(max(0,dy),min(ny,ny+dy))
        good=clear[xa,ya]&clear[xb,yb]
        # Extra obstacle inflation exceeds an edge length / 2, so neighboring
        # clear centers cannot cross a physical r=.23 obstacle between samples.
        i,j=indices[xa,ya][good],indices[xb,yb][good];ii.extend(i);jj.extend(j);weights.extend([spacing*np.hypot(dx,dy)]*len(i))
    graph=coo_matrix((weights,(ii,jj)),shape=(nx*ny,nx*ny)).tocsr();graph=graph+graph.T
    return points,clear,graph,(nx,ny)
