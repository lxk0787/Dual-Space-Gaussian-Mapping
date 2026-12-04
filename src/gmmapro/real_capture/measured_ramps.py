"""Multi-layer, held-out-checked local ramp ENVELOPES over measured treads.

No native occupied/free geometry is refitted or erased. The ramp is a nominal
ground-robot body support model, not a claim that stairs are physically flat.
"""
from dataclasses import dataclass,asdict
from itertools import combinations,product
import numpy as np
from scipy.spatial import cKDTree
from .measured_stairs import MeasuredStepDomain,MeasuredStepRoadmap


def doorway_ramp_roi(profile):
    """Doorway-specific annotation, NOT a fitted successful navigation route."""
    from .odometry import camera_extrinsic
    inverse=np.linalg.inv(camera_extrinsic(profile['source']))
    points=np.asarray([(np.asarray(r['world_from_camera'])@inverse)[:3,3] for d in profile['profiles'].values() for r in d['frames']
        if 173<=r['elapsed_s']<=180 or 785<=r['elapsed_s']<=790])
    if not len(points):raise ValueError('No annotated doorway observations')
    return np.array([points.min(0)-[1.,1.,.6],points.max(0)+[1.,1.,.6]])


@dataclass(frozen=True)
class RampPolicy:
    minimum_views: int=3
    cells_long: int=4
    cells_wide: int=3
    stride_cells: int=2
    minimum_slope_deg: float=2.
    maximum_slope_deg: float=35.
    maximum_residual_m: float=.06
    maximum_modes_per_cell: int=3
    weight_cap: float=5.
    boundary_extension_cells: float=.3

    def __post_init__(self):
        if not (self.minimum_views>=2 and self.cells_long>=3 and self.cells_wide>=3 and self.stride_cells>=1
            and 0<=self.minimum_slope_deg<self.maximum_slope_deg<90 and 0<self.maximum_residual_m<.12
            and self.maximum_modes_per_cell>=1 and self.weight_cap>0 and 0<=self.boundary_extension_cells<=.5):
            raise ValueError('Bounded measured ramp policy required')
        if not np.isfinite([self.minimum_slope_deg,self.maximum_slope_deg,self.maximum_residual_m,self.weight_cap,self.boundary_extension_cells]).all():
            raise ValueError('Finite measured ramp policy required')


def fit_ramp_tiles(centers,view_counts,spacing=.2,*,policy=None,roi=None):
    """Deterministic finite plane hypotheses, NOT an average of height modes.

    Every footprint cell needs measured support. Three TRAINING-cell anchors
    enumerate separate height modes; nearest-mode assignment/weighted fitting
    uses training cells only. Checkerboard held-out cells must also agree.
    """
    p=policy or RampPolicy();centers=np.asarray(centers,float);views=np.asarray(view_counts,int)
    if centers.ndim!=2 or centers.shape[1]!=3 or views.shape!=(len(centers),) or not np.isfinite(centers).all() or spacing<=0:
        raise ValueError('Finite measured centers and view counts required')
    eligible=views>=p.minimum_views
    if roi is not None:
        roi=np.asarray(roi,float)
        if roi.shape!=(2,3) or not np.isfinite(roi).all() or np.any(roi[0]>roi[1]):raise ValueError('Ordered ramp ROI required')
        eligible&=np.all(centers>=roi[0],axis=1)&np.all(centers<=roi[1],axis=1)
    cells={}
    for i in np.flatnonzero(eligible):cells.setdefault(tuple(np.floor(centers[i,:2]/spacing).astype(int)),[]).append(int(i))
    for key,ids in cells.items():cells[key]=sorted(ids,key=lambda i:(-views[i],centers[i,2],i))[:p.maximum_modes_per_cell]
    models=[];seen=set();examined=0
    for turn in [False,True]:
        offsets=np.array([(i,j) if not turn else (j,i) for i in range(p.cells_long) for j in range(p.cells_wide)],int)
        train=np.array([(i+j)%3!=0 for i,j in offsets]);held=~train
        xx=np.c_[(offsets+.5)*spacing,np.ones(len(offsets))]
        triples=list(combinations(np.flatnonzero(train),3))
        anchors=max(triples,key=lambda tri:(abs(np.linalg.det(xx[list(tri)])),tuple(-int(v) for v in tri)))
        inverse=np.linalg.inv(xx[list(anchors)])
        origins=sorted(k for k in cells if k[0]%p.stride_cells==0 and k[1]%p.stride_cells==0)
        for key in origins:
            keys=[tuple(np.asarray(key)+v) for v in offsets]
            if not all(k in cells for k in keys):continue
            examined+=1;options=[np.asarray(cells[k],int) for k in keys]
            for anchor_ids in product(*(options[j] for j in anchors)):
                coef=inverse@centers[list(anchor_ids),2];selected=None
                for _ in range(4):
                    prediction=xx@coef
                    selected=np.array([ids[np.argmin(abs(centers[ids,2]-z))] for ids,z in zip(options,prediction)])
                    weights=np.minimum(views[selected[train]],p.weight_cap)**.5
                    coef=np.linalg.lstsq(xx[train]*weights[:,None],centers[selected[train],2]*weights,rcond=None)[0]
                slope=float(np.rad2deg(np.arctan(np.linalg.norm(coef[:2]))))
                residual=abs(xx@coef-centers[selected,2])
                if not p.minimum_slope_deg<=slope<=p.maximum_slope_deg or residual.max()>p.maximum_residual_m:continue
                signature=(turn,key,tuple(selected.tolist()))
                if signature in seen:continue
                seen.add(signature);origin=np.asarray(key)*spacing
                # Convert local coefficients to world height equation.
                world=coef.copy();world[2]-=coef[:2]@origin
                lo=origin+offsets.min(0)*spacing-p.boundary_extension_cells*spacing
                hi=origin+offsets.max(0)*spacing+p.boundary_extension_cells*spacing
                models.append(dict(xy_lower=lo.tolist(),xy_upper=hi.tolist(),plane=world.tolist(),slope_deg=slope,
                    support_indices=selected.tolist(),training_indices=selected[train].tolist(),heldout_indices=selected[held].tolist(),
                    residual_max_m=float(residual.max()),heldout_residual_max_m=float(residual[held].max()),
                    minimum_views=int(views[selected].min()),source='measured body-center tread cells; nominal ramp, NOT flattened obstacle geometry'))
    # Several anchor hypotheses can converge to nearly the same height mode.
    # Suppress those duplicates, never average the distinct plane coefficients.
    groups={}
    for model in models:groups.setdefault((tuple(model['xy_lower']),tuple(model['xy_upper'])),[]).append(model)
    models=[]
    for key,group in sorted(groups.items()):
        xy=np.array([[x,y,1.] for x in [key[0][0],key[1][0]] for y in [key[0][1],key[1][1]]]);accepted=[]
        for m in sorted(group,key=lambda r:(r['heldout_residual_max_m'],r['residual_max_m'],r['plane'])):
            if any(np.max(abs(xy@(np.asarray(m['plane'])-r['plane'])))<=2*p.maximum_residual_m for r in accepted):continue
            accepted.append(m)
        models.extend(accepted)
    models.sort(key=lambda r:(r['xy_lower'],r['xy_upper'],r['plane'],r['support_indices']))
    return models,dict(schema='multi_layer_measured_ramp_fit_v1',policy=asdict(p),examined_complete_tiles=examined,
        ramps=len(models),eligible_measured_cells=int(eligible.sum()),missing_footprint_cells_filled=0,
        deterministic=True,height_layers_averaged=False,native_geometry_changed=False,independent_physical_holdout=False)


class MeasuredRampDomain(MeasuredStepDomain):
    def __init__(self,*args,ramp_policy=None,ramp_roi=None,**kwargs):
        super().__init__(*args,**kwargs)
        counts=kwargs.get('view_counts')
        if counts is None:counts=np.zeros(len(self.centers),int)
        fitting_roi=kwargs.get('roi') if ramp_roi is None else ramp_roi
        self.ramp_models,self.ramp_fit=fit_ramp_tiles(self.centers,counts,self.spacing,policy=ramp_policy,roi=fitting_roi)
        self.ramp_fit['roi']=None if fitting_roi is None else np.asarray(fitting_roi).tolist()
        self.ramp_region_start=len(self.region_A);AA=[];bb=[];lower=[];upper=[];nodes=[]
        for model in self.ramp_models:
            x0,y0=model['xy_lower'];x1,y1=model['xy_upper'];a,b,c=model['plane'];n=np.array([-a,-b,1.])
            A=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],n,-n],float)
            rhs=np.array([x1,-x0,y1,-y0,c+self.half[2],-c+self.half[2]])
            corners=np.array([[x,y,a*x+b*y+c+h] for x in [x0,x1] for y in [y0,y1] for h in [-self.half[2],self.half[2]]])
            AA.append(A);bb.append(rhs);lower.append(corners.min(0));upper.append(corners.max(0))
            x,y=(x0+x1)/2,(y0+y1)/2;nodes.append([x,y,a*x+b*y+c])
        if AA:
            self.region_A=np.concatenate([self.region_A,AA]);self.region_b=np.concatenate([self.region_b,bb])
            self.region_lower=np.concatenate([self.region_lower,lower]);self.region_upper=np.concatenate([self.region_upper,upper])
        self.ramp_nodes=np.asarray(nodes).reshape(-1,3)
        self.region_centers=(self.region_lower+self.region_upper)/2;self.region_tree=cKDTree(self.region_centers)
        self.region_radius=float(np.linalg.norm((self.region_upper-self.region_lower)/2,axis=1).max())
        self.manifest.update(schema='measured_step_and_ramp_support_v1',ramp_fit=self.ramp_fit,
            scope='multi-layer measured-tread piecewise ramp BODY-support envelope; not actual surface flattening or quadruped contact/dynamics certification')


class MeasuredRampRoadmap(MeasuredStepRoadmap):
    def __init__(self,domain,collision,**kwargs):
        super().__init__(domain,collision,**kwargs)
        candidates=np.concatenate([domain.ramp_nodes+[0,0,h] for h in self.height_offsets])
        if len(candidates):
            _,ids=np.unique(np.floor(candidates/[.05,.05,.04]).astype(np.int64),axis=0,return_index=True)
            candidates=candidates[np.sort(ids)]
        combined=np.concatenate([self.points,candidates]);_,ids=np.unique(np.round(combined,9),axis=0,return_index=True)
        self.points=combined[np.sort(ids)];self.tree=cKDTree(self.points)
        self.grid={}
        for i,point in enumerate(self.points):self.grid.setdefault(tuple(np.floor(point[:2]/domain.spacing).astype(int)),[]).append(i)
