"""Validated, publication-oriented real-capture atlas (never a GT benchmark).

Only derived figures/metrics are published. Original images remain private;
detected people in every raster RGB panel are blurred before composition.
"""
import html,json,shutil,textwrap,subprocess
from pathlib import Path
import cv2,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib.collections import LineCollection
from matplotlib.backends.backend_pdf import PdfPages
from .io import atomic_json,sha256
from .odometry import camera_extrinsic
from .report import mapping_metrics,sample,sphere_grid

COLORS=dict(occupied='#d95d39',free='#247bbb',plan='#cc1c43',route='#76838c',start='#234fab',goal='#12a875')


def checked_curve(task):
    if task['status']!='certified_estimated_map':return None
    p=Path(task['path'])
    if not p.exists():raise FileNotFoundError(p)
    z=np.load(p)
    if not np.isfinite(z['xyz']).all():raise ValueError('Non-finite published path')
    attempt=next(a for a in task['attempts'] if a['status']=='certified_estimated_map')
    if not attempt['certificate']['valid']:raise ValueError('Uncertified path cannot be rendered as a plan')
    return z['xyz']


class PublicRGB:
    def __init__(self):self.cache={};self.receipts=[];self.model=None
    def __call__(self,path):
        path=str(path)
        if path not in self.cache:
            if self.model is None:
                import torch
                torch.set_num_threads(2)
                from ultralytics import YOLO
                self.model=YOLO('/checkpoints/real_capture/yolo11n-seg.pt')
            im=cv2.cvtColor(cv2.imread(path),cv2.COLOR_BGR2RGB)
            pred=self.model.predict(cv2.cvtColor(im,cv2.COLOR_RGB2BGR),device='cpu',imgsz=640,conf=.15,verbose=False)[0]
            boxes=[]
            for box,cls in zip(pred.boxes.xyxy.cpu().numpy(),pred.boxes.cls.cpu().numpy()):
                if int(cls)!=0:continue
                x0,y0,x1,y1=map(int,box);pad=8;x0=max(0,x0-pad);y0=max(0,y0-pad);x1=min(im.shape[1],x1+pad);y1=min(im.shape[0],y1+pad)
                if x1>x0 and y1>y0:im[y0:y1,x0:x1]=cv2.GaussianBlur(im[y0:y1,x0:x1],(51,51),20);boxes.append([x0,y0,x1,y1])
            self.cache[path]=im;self.receipts.append(dict(source_sha256=sha256(path),person_boxes=boxes,
                policy='CPU YOLO11n person boxes, conf .15, 8px expansion, Gaussian blur; automatic redaction is not guaranteed exhaustive'))
        return self.cache[path].copy()


def wire(ax,means,cov,*,color,sigma,maximum=1200,alpha=.25,topdown=False):
    if not len(means):return
    ids=sample(np.arange(len(means)),maximum);unit=sphere_grid();lines=[]
    for i in ids:
        val,vec=np.linalg.eigh(cov[i])
        if val.min()<=0:continue
        p=(vec@np.diag(sigma*np.sqrt(val))@unit.reshape(3,-1)+means[i,:,None]).T.reshape(*unit.shape[1:],3)
        lines.extend(p[::3]);lines.extend(p.transpose(1,0,2)[::3])
    if not lines:return
    if topdown:ax.add_collection(LineCollection([r[:,:2] for r in lines],colors=color,lw=.38,alpha=alpha))
    else:ax.add_collection3d(Line3DCollection(lines,colors=color,lw=.35,alpha=alpha))


def axes3(ax,lo,hi,*,elev=48,azim=-64):
    ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),zlim=(lo[2],hi[2]),xlabel='world x [m]',ylabel='world y [m]',zlabel='world z up [m]')
    ax.set_box_aspect(np.maximum(hi-lo,.2));ax.view_init(elev=elev,azim=azim)
    ax.grid(alpha=.15)


def projection(im,means,cov,pose,K,maximum=180):
    inv=np.linalg.inv(pose);unit=sphere_grid()
    for i in sample(np.arange(len(means)),maximum):
        val,vec=np.linalg.eigh(cov[i])
        if val.min()<=0:continue
        xyz=(vec@np.diag(2*np.sqrt(val))@unit.reshape(3,-1)+means[i,:,None]).T
        pc=xyz@inv[:3,:3].T+inv[:3,3];p=pc@K.T;uv=p[:,:2]/np.maximum(p[:,2:],1e-8)
        for line,depth in zip(uv.reshape(*unit.shape[1:],2)[::3],pc[:,2].reshape(unit.shape[1:])[::3]):
            if np.all(depth>.2) and np.max(abs(line))<5000:cv2.polylines(im,[np.rint(line).astype(np.int32)],False,(255,182,35),1,cv2.LINE_AA)
    return im


def body_trajectory(path,E,reference=None):
    z=np.load(Path(path)/'trajectory.npz');poses=z['world_from_camera']
    if reference is not None:
        # One rigid gauge alignment using the SAME source image, never align
        # indoor/outdoor separately or fit away a trajectory shape difference.
        other=np.load(Path(reference)/'trajectory.npz');common=np.intersect1d(z['frame_ids'],other['frame_ids'])
        if not len(common):raise ValueError('No common source image for trajectory gauge')
        fid=int(common[0]);i=int(np.flatnonzero(z['frame_ids']==fid)[0]);j=int(np.flatnonzero(other['frame_ids']==fid)[0])
        poses=(other['world_from_camera'][j]@np.linalg.inv(poses[i]))@poses
    return z['timestamps_s'],(poses@np.linalg.inv(E))[:,:3,3]


def task_rows(nav):
    out=[]
    for task in nav['tasks']:
        success=next((a for a in task['attempts'] if a['status']=='certified_estimated_map'),{})
        out.append(dict(query_id=task['query_id'],arrival_policy=task['arrival_policy'],status=task['status'],
            attempts=len(task['attempts']),all_attempts_s=sum(a['elapsed_s'] for a in task['attempts']),
            path_length_m=success.get('path_length_m'),endpoint_error_m=success.get('endpoint_error_m'),
            object_center_distance_m=success.get('final_object_center_distance_m'),
            free_corridor_hits=success.get('free_corridor_hits'),soc_constraints=success.get('equations',{}).get('soc_constraints'),
            solve_s=success.get('equations',{}).get('solve_s'),
            failure_reasons=sorted(set(a['error'] for a in task['attempts'] if 'error' in a))))
    return out


def render(root):
    root=Path(root);base=root/'capture3';task_map=base/'task-map';folder=task_map/'report';folder.mkdir(exist_ok=True)
    manifest=json.loads((task_map/'manifest.json').read_text());profiles=json.loads(Path(manifest['profiles']).read_text())
    graph=json.loads((base/'graph-parallel-v2/pose_manifest.json').read_text());floor=json.loads((base/'graph-rgbd-floor-v2/pose_manifest.json').read_text())
    measurements=json.loads((base/'graph-parallel-v2/measurements.json').read_text())
    retrieval=json.loads((task_map/'retrieval/results.json').read_text());archive=json.loads((task_map/'retrieval_archive/results.json').read_text())
    nav=json.loads((task_map/'navigation_full_socp_r019/results.json').read_text());rows=task_rows(nav)
    component_nodes=max((a.get('search',{}).get('cached_component_nodes',0) for task in nav['tasks'] for a in task['attempts']),default=0)
    consistency=json.loads((base/'estimated-ground-audit/results.json').read_text())
    if consistency['map_sha256']!=sha256(task_map/'native_geometry.npz'):raise ValueError('Consistency audit used a different geometry')
    native=np.load(task_map/'native_geometry.npz');surface=np.load(task_map/'observed_surface.npz');xyz,rgb=surface['xyz'],surface['rgb']
    means,cov,free=native['means'],native['covariances'],native['is_free'];frames=sorted([r for p in profiles['profiles'].values() for r in p['frames']],key=lambda r:r['elapsed_s'])
    E=camera_extrinsic(profiles['source']);t,body=body_trajectory(profiles['trajectory'],E);redacted=PublicRGB();figures=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
    def save(fig,name,caption):
        fig.tight_layout(rect=(0,.025,1,.96));fig.text(.02,.008,caption,fontsize=8,color='#485562');fig.savefig(folder/(name+'.png'),dpi=210)
        plt.close(fig);figures.append(dict(file=name+'.png',caption=caption))
    def context(ax,lower,upper,three=True,limit=65000,alpha=.5):
        ids=sample(np.flatnonzero(np.all((xyz>=lower)&(xyz<=upper),axis=1)),limit)
        if three:ax.scatter(*xyz[ids].T,c=rgb[ids]/255.,s=.35,alpha=alpha,rasterized=True)
        else:ax.scatter(*xyz[ids,:2].T,c=rgb[ids]/255.,s=.35,alpha=alpha,rasterized=True)
    from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
    fig,ax=plt.subplots(figsize=(16,8));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    def box(x,y,w,h,title,text,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.008',facecolor=color,edgecolor='#576b7b',linewidth=1.2))
        ax.text(x+w/2,y+h-.023,title,ha='center',va='top',weight='bold',fontsize=11)
        ax.text(x+w/2,y+h*.42,text,ha='center',va='center',fontsize=9.5)
    def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=13,linewidth=1.3,color='#536c7e',connectionstyle='arc3'))
    box(.02,.82,.22,.13,'Clean third RGB-D','9523 source frames\nquality / dynamics exclusion','#eef2f5')
    box(.31,.82,.30,.13,'Independent RGB-D poses','verified loops + measured floor\nexplicit user parallel soft prior','#e7f1f6')
    box(.69,.82,.28,.13,'Frozen sensor inputs','registered depth + exact TF\nonly 2D caches reused by hash','#eef2f5')
    arrow((.245,.885),(.3,.885));arrow((.62,.885),(.68,.885))
    box(.02,.51,.27,.21,'3D ellipsoid geometry','Native occupied / free GMMap\nALL stored components\nstable IDs + deterministic lineage','#e2eff9')
    box(.36,.51,.27,.21,'2D mask generation','CropFormer / FastSAM\ncategory-agnostic entity regions\ndepth/quality constraints','#f7ecd8')
    box(.70,.51,.27,.21,'3D-2D tracking / fusion','OVI online identity + view coverage\nincremental instance GMM\nobject-level SigLIP / NACLIP','#e5f1e4')
    arrow((.75,.81),(.155,.73));arrow((.80,.81),(.495,.73));arrow((.85,.81),(.835,.73))
    arrow((.64,.61),(.69,.61))
    box(.03,.24,.52,.16,'Lightweight deployment readout','Pure geometric occupied/free + separate object GMM / bank\nobject-level language; no semantic labels on free\nshared poses; geometry and semantic ID namespaces are distinct','#eef2f5')
    arrow((.835,.50),(.5,.41));arrow((.155,.50),(.155,.41))
    box(.67,.24,.30,.16,'Open-vocabulary retrieval','text / object cosine ranking\ncurrent geometry required\nactual RGB witnesses + 3D support','#fcf2d9');arrow((.56,.32),(.66,.32))
    box(.03,.025,.52,.13,'Measured multilevel ground + full native geometry','real floor/tread samples; no gap interpolation\nglobal ground search, not only recorded trajectory edges','#e6f2ed');arrow((.285,.23),(.285,.165))
    box(.67,.025,.30,.13,'Full native-free SOCP planning','free SOC + anisotropic metric + clearance\noccupied / endpoints / ground remain hard\nactual-curve continuous CPU certificate','#f7e7eb');arrow((.56,.09),(.66,.09))
    fig.suptitle('Three-branch real-capture system and complete free-ellipsoid planning contract',fontsize=16)
    save(fig,'00_technical_route','Offline pose refinement + frozen best mapping modules. Sphere radius 0.19m. No GT trajectory, no motor command and no physical-safety claim.')
    # Readable RGB first: the same physical site, not an anonymous ellipse cloud.
    picks=[min(frames,key=lambda r:abs(r['elapsed_s']-v)) for v in [12,70,112,145,178,230,295,390,480,600,745,940]]
    fig,axes=plt.subplots(3,4,figsize=(16,9.6))
    for ax,r in zip(axes.flat,picks):
        ax.imshow(redacted(r['rgb']));ax.axis('off');ax.set_title(f"{r['category']} | {r['elapsed_s']:.1f}s | source {r['source_frame_id']}",fontsize=9)
    fig.suptitle('Third capture: real laboratory / corridor / outdoor road / courtyard / full return')
    save(fig,'01_original_scene','Registered source RGB; detected people blurred only for publication. No inpainting or scene synthesis.')
    # Comparable endpoint-direction diagnostic windows; no independent outdoor rotation.
    fig=plt.figure(figsize=(16,9));ax=fig.add_subplot(221)
    old='/runs/go2w_full_pipeline_20261106/capture3/profiles-final/profiles.json';oldprof=json.loads(Path(old).read_text())
    ot,ob=body_trajectory(oldprof['trajectory'],E,profiles['trajectory'])
    ax.plot(ob[:,0],ob[:,1],c='#a1a8ad',lw=.7,label='previous estimate (earlier cutoff)')
    for directory,color,label in [('graph-rgbd-floor-v2','#367eae','independent RGB-D + measured floor'),('poses-selected-v1','#c94936','+ explicit parallel prior + recovered prefix')]:
        tt,bb=body_trajectory(base/directory,E,profiles['trajectory']);ax.plot(bb[:,0],bb[:,1],c=color,lw=.7,label=label)
    ax.set_aspect('equal');ax.set(xlabel='x [m]',ylabel='y [m]',title='One common world gauge; no separate outdoor plot rotation');ax.legend(fontsize=7)
    ax=fig.add_subplot(222)
    for name,a,b,color in [('corridor',125,167,'#dc7a2f'),('outgoing straight road',225,259,'#3a986c'),('incoming straight road',715,746,'#357eb0')]:
        sel=(t>=a)&(t<=b);ax.plot(*body[sel,:2].T,c=color,lw=2,label=name)
    ax.set_aspect('equal');ax.legend(fontsize=8);ax.set(xlabel='x [m]',ylabel='y [m]',title='User-reported parallel segments (explicit soft prior)')
    ax=fig.add_subplot(223);ax.plot(ot,ob[:,2],c='#a1a8ad',lw=.7,label='previous estimate')
    for directory,color,label in [('graph-rgbd-floor-v2','#367eae','RGB-D + floor'),('poses-selected-v1','#c94936','selected')]:
        tt,bb=body_trajectory(base/directory,E,profiles['trajectory']);ax.plot(tt,bb[:,2],c=color,lw=.7,label=label)
    ax.set(xlabel='capture time [s]',ylabel='estimated body z [m]',title='No constant-height factor');ax.legend(fontsize=7);ax.grid(alpha=.2)
    ax=fig.add_subplot(224);x=np.arange(2);width=.36
    ax.bar(x-width/2,floor['parallel_angle_after_deg'],width,label='RGB-D + floor only',color='#367eae')
    ax.bar(x+width/2,graph['parallel_angle_after_deg'],width,label='+ explicit parallel prior',color='#c94936')
    ax.set_xticks(x);ax.set_xticklabels(['outgoing vs corridor','incoming vs corridor']);ax.set(ylabel='estimated direction difference [deg]',title='Same fixed endpoint windows and measurements');ax.legend(fontsize=8)
    save(fig,'02_pose_reconstruction','9523/9523 frames have estimated poses; coverage is not accuracy. Old/new cutoffs differ. No GT trajectory exists.')
    # Loop verification / provenance diagnostics.
    z=np.load(base/'graph-parallel-v2/trajectory.npz');lookup={int(f)+1:p for f,p in zip(z['frame_ids'],(z['world_from_camera']@np.linalg.inv(E))[:,:3,3])}
    fig,axes=plt.subplots(1,2,figsize=(15,7))
    for ax,accepted in zip(axes,[True,False]):
        ax.plot(*body[:,:2].T,c='#888',lw=.6);links=[]
        for v in measurements['verified_loop_links']:
            if v['accepted']==accepted and v['a'] in lookup and v['b'] in lookup:links.append(np.array([lookup[v['a']][:2],lookup[v['b']][:2]]))
        ax.add_collection(LineCollection(links,colors='#2b9271' if accepted else '#be5965',lw=.7,alpha=.6))
        ax.set_aspect('equal');ax.set(xlabel='x [m]',ylabel='y [m]',title=('Accepted' if accepted else 'Rejected')+f' independent loop checks: {len(links)}')
    save(fig,'03_verified_loop_graph','103 non-neighbor candidates: SIFT/PnP, target-depth agreement and native-link consistency. Rejections are retained in raw receipts.')
    picks2=[min(frames,key=lambda r:abs(r['elapsed_s']-v)) for v in [70,150,400,740,850,930]]
    fig,axes=plt.subplots(len(picks2),3,figsize=(13,15))
    for axesrow,r in zip(axes,picks2):
        axesrow[0].imshow(redacted(r['rgb']));axesrow[0].set_title(f"Source RGB | {r['elapsed_s']:.1f}s")
        axesrow[1].imshow(cv2.imread(r['quality_mask'],0),cmap='gray',vmin=0,vmax=255);axesrow[1].set_title('Excluded dynamics / invalid regions')
        axesrow[2].imshow(cv2.imread(r['depth'],-1)*.001,cmap='turbo',vmin=0,vmax=8);axesrow[2].set_title('Mapping depth [m], excluded = 0')
        for ax in axesrow:ax.axis('off')
    save(fig,'04_quality_and_recovered_return','Complete third-session return is independently localized and retained; automatic dynamic removal can miss objects.')
    support_folder=Path(nav['support_path']);support=np.load(support_folder/'ground_support.npz')['centers']
    before=np.load(base/'ground-support/ground_support.npz')['centers'];completion=json.loads((support_folder/'manifest.json').read_text())
    fig=plt.figure(figsize=(16,9));transition=[min(frames,key=lambda r:abs(r['elapsed_s']-v)) for v in [174,180,185]]
    for col,r in enumerate(transition):
        ax=fig.add_subplot(2,3,col+1);ax.imshow(redacted(r['rgb']));ax.axis('off');ax.set_title(f"Real building transition | {r['elapsed_s']:.1f}s")
    for col,points,title in [(0,before,'Dominant-plane / selected-frame support'),(1,support,'Full RGB-D + measured small-tread support')]:
        ax=fig.add_subplot(2,3,4+col);sel=(points[:,0]>6)&(points[:,0]<12)&(points[:,1]>-71)&(points[:,1]<-63)
        ax.scatter(*points[sel,:2].T,c=points[sel,2],cmap='viridis',s=9);ax.set_aspect('equal');ax.set(xlabel='x [m]',ylabel='y [m]',title=title)
    ax=fig.add_subplot(236);ax.axis('off');topology=json.loads((support_folder/'topology.json').read_text())
    ax.text(.02,.95,'Measured support, before occupied checks\n\n'+
        f"Complete source: 9523 RGB-D frames\nNew small-tread cells: {completion['added_cells']}\nAt least 3 views / >=0.5s frame span\nNo gap interpolation\n\nStart-connected cells: {topology['start_component_cells']}\nSphere radius: 0.19m\n\nOccupied constraints remain hard.\nConnectivity is NOT physical execution success.",va='top',fontsize=11)
    save(fig,'04b_measured_ground_connectivity','The entry gap is resolved by observed horizontal depth derivatives, not by trusting a route or assuming unseen floor. All source points remain unchanged.')
    fig=plt.figure(figsize=(16,11));grid=fig.add_gridspec(3,3);audit_rows=consistency['rows']
    ctime=np.asarray([r['elapsed_s'] for r in audit_rows]);centers=np.asarray([r['center'] for r in audit_rows]);conflict=np.asarray([not r['occupied_clear'] for r in audit_rows])
    ax=fig.add_subplot(grid[0,:]);ax.plot(ctime,centers[:,2],c='#72899c',lw=.8,label='estimated body z')
    ax.scatter(ctime[conflict],centers[conflict,2],c='#cc485a',s=9,label='conflict with estimated occupied support')
    ax.set(xlabel='capture time [s]',ylabel='estimated body z [m]',title='Estimated body / reconstructed map consistency (not actual robot collisions)');ax.legend(fontsize=9);ax.grid(alpha=.2)
    ax=fig.add_subplot(grid[1,0]);ax.plot(*centers[:,:2].T,c='#7f98a9',lw=.6);ax.scatter(*centers[conflict,:2].T,c='#cc485a',s=8)
    ax.set_aspect('equal');ax.set(xlabel='x [m]',ylabel='y [m]',title='Conflicting estimated body samples')
    ax=fig.add_subplot(grid[1,1]);labels=list(consistency['categories']);values=[consistency['categories'][k] for k in labels]
    ax.bar(np.arange(len(labels)),[v['occupied_conflicts']/v['samples'] for v in values],color='#cc485a');ax.set_xticks(np.arange(len(labels)));ax.set_xticklabels(labels,rotation=20,ha='right',fontsize=8)
    ax.set(ylabel='fraction of sampled estimated poses',title='NOT a GT collision rate')
    ax=fig.add_subplot(grid[1,2]);ax.axis('off');ax.text(0,.98,
        f"Frozen sphere r=0.19m / occupied 2 sigma\n{consistency['occupied_conflicts']}/{consistency['samples']} poses conflict\n{consistency['unsupported']}/{consistency['samples']} lack nominal support\n\nThe finite start component was exhausted.\nThis does not prove continuous infeasibility.\n\nResidual pose / depth / TF errors,\nmoving doors, and support conservatism\nremain hypotheses, not proven causes.\nNo occupied obstacles were deleted.",va='top',fontsize=10)
    for col,when in enumerate([110,174,785]):
        candidates=[r for r in audit_rows if not r['occupied_clear']];v=min(candidates,key=lambda r:abs(r['elapsed_s']-when)) if candidates else min(audit_rows,key=lambda r:abs(r['elapsed_s']-when))
        ax=fig.add_subplot(grid[2,col]);ax.imshow(redacted(v['rgb']));ax.axis('off');ax.set_title(f"Nearby real RGB witness | {v['rgb_elapsed_s']:.1f}s",fontsize=10)
    save(fig,'04c_estimated_map_consistency','One-second estimated-body samples against the SAME frozen map / r=0.19 / support. The physical robot traversed the site, so reconstructed-map conflicts must NOT be reported as real collisions.')
    lo=np.percentile(xyz,.2,axis=0)-.5;hi=np.percentile(xyz,99.8,axis=0)+.5
    fig=plt.figure(figsize=(16,10))
    for slot in [1,2]:
        ax=fig.add_subplot(2,2,slot,projection='3d') if slot==1 else fig.add_subplot(2,2,slot)
        context(ax,lo,hi,three=slot==1,limit=130000)
        if slot==1:ax.plot(*body.T,c=COLORS['route'],lw=.8);axes3(ax,lo,hi);ax.set_title('Observed RGB-D surface, world z up')
        else:ax.plot(*body[:,:2].T,c=COLORS['route'],lw=.8);ax.scatter(*body[0,:2],c=COLORS['start'],s=45);ax.set_aspect('equal');ax.set_title('Top-down context and exact source-frame-zero start')
    for slot,flag in [(3,False),(4,True)]:
        ax=fig.add_subplot(2,2,slot,projection='3d');context(ax,lo,hi,limit=15000,alpha=.08);sel=free==flag
        ax.scatter(*means[sel].T,c=COLORS['free' if flag else 'occupied'],s=.12,alpha=.2,rasterized=True)
        wire(ax,means[sel],cov[sel],color=COLORS['free' if flag else 'occupied'],sigma=3 if flag else 2,maximum=1600,alpha=.15)
        axes3(ax,lo,hi);ax.set_title(f"Native {'free 3' if flag else 'occupied 2'} sigma | {sel.sum():,} components / up to 1600 drawn")
    save(fig,'05_full_native_ellipsoid_map','ALL stored native components are exported, not an object-center re-fit. Drawing subsampling does not change mapping or planning.')
    # Detailed separate occupied/free rows and local original RGB.
    for label,when in [('laboratory',65),('corridor',145),('road',235),('courtyard',470),('returned_laboratory',935)]:
        r=min(frames,key=lambda r:abs(r['elapsed_s']-when));B=np.asarray(r['world_from_camera'])@np.linalg.inv(E);center=B[:3,3]
        lower=center-[5,5,1.3];upper=center+[5,5,2.1];sel=np.all((means>=lower)&(means<=upper),axis=1)
        fig=plt.figure(figsize=(15,12));ax=fig.add_subplot(331);ax.imshow(redacted(r['rgb']));ax.axis('off');ax.set_title(f"Actual source RGB | {r['elapsed_s']:.1f}s")
        ax=fig.add_subplot(332,projection='3d');context(ax,lower,upper);axes3(ax,lower,upper);ax.set_title('Local RGB-D, full height')
        ax=fig.add_subplot(333);context(ax,lower,upper,three=False);ax.set_aspect('equal');ax.set_title('Original surface / top-down')
        for row,flag in [(1,False),(2,True)]:
            ids=sel&(free==flag);color=COLORS['free' if flag else 'occupied'];sigma=3 if flag else 2
            for col,elev,azim in [(0,40,-55),(1,14,35)]:
                ax=fig.add_subplot(3,3,row*3+col+1,projection='3d');context(ax,lower,upper,limit=9000,alpha=.10)
                wire(ax,means[ids],cov[ids],color=color,sigma=sigma,maximum=1800,alpha=.35);axes3(ax,lower,upper,elev=elev,azim=azim)
                ax.set_title(f"{'FREE' if flag else 'OCCUPIED'} | {ids.sum():,} local / <=1800 drawn")
            ax=fig.add_subplot(3,3,row*3+3);context(ax,lower,upper,three=False,limit=6000,alpha=.1)
            wire(ax,means[ids],cov[ids],color=color,sigma=sigma,maximum=1800,alpha=.35,topdown=True)
            ax.set(xlim=(lower[0],upper[0]),ylim=(lower[1],upper[1]));ax.set_aspect('equal');ax.set_title('Same ellipsoids / top-down')
        fig.suptitle(label.replace('_',' ').title()+' | real source / occupied ellipsoids / free ellipsoids')
        save(fig,'06_detail_'+label,'Each row uses the same world ROI; ellipsoid scale is metric, not enlarged to improve appearance. Free carries no object/semantic labels.')
    # Three open-vocabulary tasks: actual selected observations and object support.
    for q in retrieval['queries']:
        K=np.asarray(profiles['profiles'][q['domain']]['intrinsics']);fig=plt.figure(figsize=(16,11))
        for col,obj in enumerate(q['candidates']):
            geo=np.load(obj['geometry']);views=obj['observations']
            for row in [0,1]:
                ax=fig.add_subplot(3,3,row*3+col+1)
                if views:
                    v=views[0];im=redacted(v['rgb'])
                    if row==1:im=projection(im,geo['means'],geo['covariances'],np.asarray(v['world_from_camera']),K)
                    elif 'bounding_box' in v:
                        x0,y0,x1,y1=v['bounding_box'];cv2.rectangle(im,(x0,y0),(x1,y1),(255,182,35),2)
                    ax.imshow(im)
                else:ax.text(.05,.5,'No depth-consistent observation\nNo context photo passed off as a witness',fontsize=9)
                ax.axis('off');ax.set_title(f"rank {obj['rank']} / object {obj['object_id']} / cosine {obj['cosine']:.3f}" if row==0 else f"2-sigma support projection: {len(geo['means'])} components",fontsize=9)
            ax=fig.add_subplot(3,3,7+col,projection='3d');c=np.asarray(obj['center']);lower=c-[2.5,2.5,1.5];upper=c+[2.5,2.5,2]
            context(ax,lower,upper,limit=30000,alpha=.3);wire(ax,geo['means'],geo['covariances'],color='#f0a33a',sigma=2,maximum=900,alpha=.7);axes3(ax,lower,upper)
            ax.set_title('Object GMM' if q['domain']=='indoor' else 'Shared parents + sparse responsibility',fontsize=9)
        fig.suptitle('Text query: '+q['text']+' | actual RGB / 2D projected ellipsoids / 3D local support')
        save(fig,'07_retrieval_'+q['query_id'],'Cosine is not a probability or GT identity. Main ranking requires current geometric support; unfiltered historical-centroid ranking is also archived.')
        # Multiple independent RGB witnesses make ambiguous shared-parent
        # support inspectable; a single favorable context photo is insufficient.
        fig,axes=plt.subplots(3,3,figsize=(16,10))
        for col in range(3):
            obj=q['candidates'][col] if col<len(q['candidates']) else None
            for row in range(3):
                ax=axes[row,col];ax.axis('off')
                if obj is None or row>=len(obj['observations']):
                    ax.text(.05,.5,'No additional saved object witness');continue
                v=obj['observations'][row];im=redacted(v['rgb'])
                if 'bounding_box' in v:
                    x0,y0,x1,y1=v['bounding_box'];cv2.rectangle(im,(x0,y0),(x1,y1),(255,182,35),2)
                else:
                    for x,y in v.get('pixels',[]):cv2.circle(im,(int(x),int(y)),3,(255,182,35),-1,cv2.LINE_AA)
                ax.imshow(im);ax.set_title(f"rank {obj['rank']} / ID {obj['object_id']} / {v['elapsed_s']:.1f}s",fontsize=10)
        fig.suptitle('Cross-view qualitative audit: '+q['text'])
        save(fig,'07b_witnesses_'+q['query_id'],'Yellow: OVI observational box or depth-consistent shared-parent center projections, NOT a GT object mask. Visible context does not establish a correct semantic identity.')
    # Actual ground paths, never connect a failed task with the observed route.
    for task in nav['tasks']:
        path=checked_curve(task);q=next(q for q in retrieval['queries'] if q['query_id']==task['query_id'])
        chosen_id=task.get('object_id',task['attempts'][-1]['object_id'] if task['attempts'] else None)
        obj=next((o for o in q['candidates'] if o['object_id']==chosen_id),None)
        focus=path if path is not None else np.array([task['start'],obj['center'] if obj else task['start']]);lower=focus.min(0)-[2,2,1];upper=focus.max(0)+[2,2,1.7]
        fig=plt.figure(figsize=(18,11))
        ax=fig.add_subplot(231);r=min(frames,key=lambda v:v['elapsed_s']);ax.imshow(redacted(r['rgb']));ax.axis('off')
        ax.set_title('Actual capture-start RGB | sphere radius 0.19m',fontsize=10)
        ax=fig.add_subplot(232);ax.axis('off')
        if obj and obj['observations']:
            v=obj['observations'][0];im=redacted(v['rgb'])
            if 'bounding_box' in v:
                x0,y0,x1,y1=v['bounding_box'];cv2.rectangle(im,(x0,y0),(x1,y1),(255,182,35),2)
            ax.imshow(im);ax.set_title(f"Saved target witness | rank {obj['rank']} / {v['elapsed_s']:.1f}s",fontsize=10)
        else:ax.text(.05,.5,'No saved target RGB witness')
        ax=fig.add_subplot(234,projection='3d');context(ax,lower,upper,limit=100000,alpha=.3)
        if path is not None:ax.plot(*path.T,c=COLORS['plan'],lw=2.8)
        axes3(ax,lower,upper);ax.set_title('Full-height original scene + actual certified curve')
        ax=fig.add_subplot(233);cut=(xyz[:,2]<=max(np.asarray(task['start'])[2],focus[:,2].max())+1.)
        ids=sample(np.flatnonzero(cut&np.all((xyz>=lower)&(xyz<=upper),axis=1)),90000);ax.scatter(*xyz[ids,:2].T,c=rgb[ids]/255.,s=.5,alpha=.45)
        ss=sample(np.flatnonzero(np.all((support>=lower)&(support<=upper),axis=1)),25000);ax.scatter(*support[ss,:2].T,c='#43b293',s=.1,alpha=.12)
        if path is not None:ax.plot(*path[:,:2].T,c=COLORS['plan'],lw=2.8,label='continuous certified offline plan')
        else:ax.text(.02,.95,'NO CERTIFIED PATH (failure retained)',transform=ax.transAxes,color='#bb3344')
        ax.scatter(*np.asarray(task['start'])[:2],c=COLORS['start'],s=70,label='exact capture start')
        goal=task.get('goal',task['attempts'][-1]['goal'] if task['attempts'] else task['start']);ax.scatter(*np.asarray(goal)[:2],c=COLORS['goal'],s=65,marker='x',label='ground approach / observation goal')
        if obj:ax.scatter(*np.asarray(obj['center'])[:2],c='#e6aa23',marker='*',s=140,label='queried object center')
        ax.set_aspect('equal');ax.legend(fontsize=7);ax.set(xlabel='x [m]',ylabel='y [m]',title='Roof-cut top-down: measured ground, not flying')
        ax=fig.add_subplot(235,projection='3d');context(ax,lower,upper,limit=12000,alpha=.08)
        for flag in [False,True]:
            ids=np.all((means>=lower)&(means<=upper),axis=1)&(free==flag)
            wire(ax,means[ids],cov[ids],color=COLORS['free' if flag else 'occupied'],sigma=3 if flag else 2,maximum=650,alpha=.14)
        if path is not None:
            ax.plot(*path.T,c=COLORS['plan'],lw=2.8)
            positions=sample(path,9)
            wire(ax,positions,np.tile(np.eye(3)*.19**2,(len(positions),1,1)),color='#742ca0',sigma=1,maximum=9,alpha=.7)
        axes3(ax,lower,upper,elev=25);ax.set_title('Native occupied / free support and ground path')
        ax=fig.add_subplot(236);ax.axis('off');row=next(r for r in rows if r['query_id']==task['query_id'] and r['arrival_policy']==task['arrival_policy'])
        text=json.dumps(row,indent=2,ensure_ascii=True);ax.text(0,1,text,va='top',fontsize=8,family='monospace',clip_on=True)
        fig.suptitle(q['text']+' | '+task['arrival_policy']+' | '+task['status'])
        save(fig,'08_plan_'+task['query_id']+'_'+task['arrival_policy'],'Real start/target RGB, roof-cut context and metric body spheres. Full free SOC + exact anisotropic metric + clearance; occupied and measured ground remain hard. A visible candidate is not semantic GT.')
    # Resources and equation use from measured artifacts, not theoretical estimates.
    resources=mapping_metrics(manifest);fig,axes=plt.subplots(1,3,figsize=(16,5));master=manifest.get('planning_geometry')
    labels=['indoor','outdoor'];geo_labels=labels+(['3D-only'] if master else []);geo_bytes=[manifest['native'][d]['native_bytes']/2**20 for d in labels]+([master['native_bytes']/2**20] if master else [])
    axes[0].bar(geo_labels,geo_bytes,color=['#cb7958','#428ba0','#647cb5'][:len(geo_labels)]);axes[0].set(ylabel='MiB',title='Domain native maps / pure 3D planner map')
    totals=[resources[d]['published_map_and_field_bytes']/2**20 for d in labels];axes[1].bar(labels,totals,color=['#cb7958','#428ba0']);axes[1].set(ylabel='MiB',title='ALL saved map / field auxiliary files')
    axes[2].bar(labels,[resources[d]['latency_p50_s'] for d in labels],label='P50',color='#51959e');axes[2].bar(labels,[resources[d]['latency_p95_s'] for d in labels],alpha=.4,label='P95',color='#cb7958');axes[2].set(ylabel='seconds / selected frame',title='Measured concurrent processing scopes');axes[2].legend()
    save(fig,'09_resources','Geometry-only bytes are not total system bytes. Indoor TSDF remains in runtime RSS. These different pipelines/timing scopes are not a controlled performance comparison.')
    fig,ax=plt.subplots(figsize=(17,7));ax.axis('off');table_rows=[]
    for row in rows:
        fmt=lambda v,n=3:'--' if v is None else f'{v:.{n}f}'
        table_rows.append([row['query_id'],row['arrival_policy'],'certified' if row['status']=='certified_estimated_map' else 'failed',
            fmt(row['path_length_m']),fmt(row['endpoint_error_m'],6),fmt(row['object_center_distance_m']),str(row['attempts']),
            fmt(row['all_attempts_s']),str(row['soc_constraints']),str(row['free_corridor_hits'])])
    table=ax.table(cellText=table_rows,colLabels=['query','arrival','estimated-map\ncondition','path [m]','endpoint\nerror [m]','object-center\ndistance [m]','attempts','ALL attempt\ntime [s]','SOC\nconstraints','free corridor\nhits'],loc='center',cellLoc='center')
    table.auto_set_font_size(False);table.set_fontsize(8.2);table.scale(1,2.7)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor('#d5dfe5');cell.set_facecolor('#e2edf2' if r==0 else '#f4f7f9' if r%2 else 'white')
    fig.suptitle('All six real-capture conditions: measured geometry, failures and total attempt time',fontsize=15)
    save(fig,'10_complete_task_table','Not a physical success rate or semantic-GT benchmark. Exact goal errors are separate from distance to the retrieved object center; setup is reported separately in JSON.')
    successful=sum(r['status']=='certified_estimated_map' for r in rows)
    summary=dict(schema='go2w_refined_public_atlas_v1',generator_sha256=sha256(__file__),primary_capture=3,
        source_rgbd_frames=9523,estimated_pose_frames=len(t),recorded_odometry_used=False,
        pose_coverage_is_not_accuracy=True,indoor_map_frames=len(profiles['profiles']['indoor']['frames']),outdoor_map_frames=len(profiles['profiles']['outdoor']['frames']),
        verified_loop_candidates=len(measurements['verified_loop_links']),accepted_loop_links=sum(v['accepted'] for v in measurements['verified_loop_links']),
        parallel_angle_floor_only_deg=floor['parallel_angle_after_deg'],parallel_angle_with_explicit_prior_deg=graph['parallel_angle_after_deg'],
        native=manifest['native'],planning_geometry=master,mapping_resources=resources,retrieval= dict(queries=retrieval['queries'],object_availability=retrieval['object_availability'],archive_queries=archive['queries']),
        estimated_map_consistency={k:v for k,v in consistency.items() if k!='rows'},
        ground_support=dict(path=str(support_folder),manifest_sha256=sha256(support_folder/'manifest.json'),
            cells=len(support),topology=json.loads((support_folder/'topology.json').read_text())),
        navigation=nav,task_metrics=rows,certified_estimated_map_conditions=successful,total_conditions=len(rows),
        figures=figures,ground_truth_available=False,physical_robot_commands_sent=False,
        qualitative_retrieval_audit=dict(
            blue_door='A blue-glazed doorway is visible in rank-1 RGB; qualitative observation, not GT identification.',
            courtyard_bench='A courtyard bench is visible; shared Gaussian parents may also support neighboring vegetation or ground.',
            laundry='Hanging clothes are NOT confirmed in the inspected rank-1 RGB, which contains motorcycles and a person. Treat the query as unresolved, regardless of cosine or geometric route success.'),
        limitations=['No GT pose/semantic/instance labels; no ATE, mIoU, AP or physical success rate.',
            'Offline RGB-D loop optimization and deployment processing are not a realtime SLAM claim.',
            'Ground support is nominal multi-view geometry, not quadruped footstep/contact/dynamics certification.',
            'Navigation certificates are relative to estimated bounded geometry, not a physical safety guarantee.',
            'Return corridor/stair-region height remains an estimate; added local-plane/loop candidates did not independently establish a more accurate solution. No flat-height candidate was silently substituted.',
            'Indoor OVI runtime retains TSDF identity and memory; published readout is not the full resumable mapper.',
            'Third capture is primary; unverified other-session maps are not fused. All old artifacts remain intact.'])
    atomic_json(folder/'summary.json',summary);atomic_json(folder/'task_metrics.json',rows);atomic_json(folder/'publication_redaction.json',dict(model_sha256=sha256('/checkpoints/real_capture/yolo11n-seg.pt'),images=redacted.receipts))
    # Lightweight interactive atlas includes native ellipsoid wireframes, not just centers.
    from .report import interactive
    interactive(folder,xyz,rgb,native,body,nav,ellipsoid_maximum=800)
    repo=Path(__file__).resolve().parents[3]
    def git(path,*args):return subprocess.check_output(['git','-C',str(path),*args],text=True).strip()
    provenance=dict(integration_commit=git(repo,'rev-parse','HEAD'),upstreams={name:dict(commit=git(repo/'third_party'/name,'rev-parse','HEAD'),branch=git(repo/'third_party'/name,'branch','--show-current')) for name in ['GMMap','OVI-MAP']},
        source_files={str(p.relative_to(repo)):sha256(p) for p in sorted((repo/'src/gmmapro/real_capture').glob('*.py'))},
        resolved_config=json.loads((repo/'configs/real_capture/go2w_refined_20261107.json').read_text()),
        gpu_snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total','--format=csv'],text=True),
        inputs=dict(profiles_sha256=sha256(manifest['profiles']),native_geometry_sha256=sha256(task_map/'native_geometry.npz'),
            indoor_launcher_sha256=sha256(Path(manifest['indoor']).parent/'launcher.resolved.json')),
        large_reproduction_artifacts_under=str(root))
    atomic_json(folder/'reproduction.json',provenance)
    text_pages=[('Technical route and evidence contract',[
        'Clean third capture -> dynamic/invalid depth exclusion -> independent RTAB-Map RGB-D F2M -> independently checked loop graph -> measured floor normals -> explicit user parallel soft factors -> full 9523-frame reconstruction.',
        'Indoor: frozen three-branch indoor pipeline, CropFormer + OVI online identity/view coverage/SigLIP + incremental per-instance GMM. Outdoor: frozen open-vocabulary object bank/field pipeline. A separate pure native .08m geometry stream integrates ALL selected domain frames chronologically for planning, with no instance/language inputs. Only exact-hash 2D caches reused.',
        'Geometric publication exports EVERY stored native occupied/free Gaussian, with domain namespaces. Language remains object-level. Free has no instance or semantic label. Objects with zero current support are archived, not silently used as mapped navigation targets.',
        'Nominal ground graph is built from observed multi-view floor/tread cells, not trajectory edges. Its three height samples stay INSIDE the original support-volume band, never add floor/flight space, and do not certify leg/contact dynamics. Official Splat collision/corridor/spline core uses this explicit initializer. SparseFreeSplineEquations adds full free SOC domains, exact anisotropic integral and clearance. Sphere r=0.19m.',
        'For free E_j={x: ||L_j(x-mu_j)||<=1}, each Bezier control obeys the SOC constraint. Its convex hull is inside E_j. Occupied separation planes, endpoint/C3 constraints, and measured ground certificates remain hard. Lambda_metric=.001; clearance preference=.1*r=.019m, beta=100.',
        'Every saved actual Bezier curve undergoes independent continuous occupied/ground verification. A failure stays a failure; context photos and the observed recording route are never plotted as successful plans.'
    ]),('Scope, measured outcomes and limitations',[
        f'RGB-D pose coverage: {len(t)}/9523. Accepted independent loop links: {summary["accepted_loop_links"]}/{summary["verified_loop_candidates"]}. Estimated angle diagnostics are not GT accuracy. Explicit human parallel prior is labeled separately from the no-parallel result.',
        f'Selected mapping frames: indoor {summary["indoor_map_frames"]}, outdoor {summary["outdoor_map_frames"]}. Native occupied/free are counted in summary.json. Native geometry and all auxiliary/ledger storage are reported separately.',
        f'Offline task conditions certified against estimated geometry: {successful}/{len(rows)}. This is not an empirical autonomous robot success rate; no motor commands were sent.',
        *summary['limitations'],
        'Reproduction: scripts/run-go2w-refined-missions.py --root /runs/go2w_refined_20261107 --gpu 6. Large raw data/maps stay under /data and /runs. Publication figures and PDF are validated copies; original RGB-D remains unchanged.'
    ])]
    with PdfPages(folder/'real_capture_refined.pdf') as pdf:
        for title,paragraphs in text_pages:
            fig,ax=plt.subplots(figsize=(11.7,8.3));ax.axis('off');ax.text(.02,.97,title,va='top',fontsize=18,color='#234859');y=.88
            for paragraph in paragraphs:
                wrapped=textwrap.fill(paragraph,width=122);ax.text(.025,y,wrapped,va='top',fontsize=9.2);y-=.023*(wrapped.count('\n')+1)+.025
            pdf.savefig(fig);plt.close(fig)
        for row in figures:
            im=plt.imread(folder/row['file']);fig,ax=plt.subplots(figsize=(16.5,11.7));ax.imshow(im);ax.axis('off');fig.tight_layout();pdf.savefig(fig,dpi=170);plt.close(fig)
    blocks=''.join('<section><h2>'+html.escape(v['file'])+'</h2><img loading="lazy" src="'+v['file']+'"><p>'+html.escape(v['caption'])+'</p></section>' for v in figures)
    page='<!doctype html><meta charset="utf-8"><title>第三次实采：完整RGB-D与自由椭球规划</title><style>body{font:16px sans-serif;max-width:1700px;margin:30px auto;color:#234}img{width:100%}section{margin:35px 0}pre{white-space:pre-wrap}</style><h1>第三次实采：完整 RGB-D、原生 occupied/free 椭球、开放检索与地面 SOCP</h1><p><a href="real_capture_refined.pdf">完整 PDF</a> · <a href="interactive_map.html">交互三维图</a> · <a href="task_metrics.json">逐条件指标</a></p><p>所有位姿是估计，无真值精度或实机执行成功率；半径 0.19m；失败保留。照片中检测到的人仅作发布模糊处理。</p>'+blocks
    (folder/'index.html').write_text(page)
    def number(v,digits=3):return '—' if v is None else f'{v:.{digits}f}'
    readme=['# 第三次清洁 RGB-D：回环重建、完整 occupied/free、开放检索与地面规划',
        '', '[完整图册 PDF](real_capture_refined.pdf) · [可视化总览](index.html) · [交互三维图](interactive_map.html) · [逐任务 JSON](task_metrics.json) · [完整指标/限制](summary.json)',
        '', '## 当前完成内容', '',
        f'- 以第三次采集为主：9523/9523 帧有 RGB-D 估计位姿；独立主里程计9373帧，另150帧前导逐帧几何验证恢复。录制实时 odom 不作为测量。位姿覆盖率不是定位精度。',
        f'- 原生图保留1666邻近约束；103条回环候选独立检验后保留65条，1653条实测水平结构法向。保留完整返程。第一、二次旧地图不直接拼到新坐标。',
        f'- 固定同一测量的无平行先验方向差为 {floor["parallel_angle_after_deg"][0]:.2f}°/{floor["parallel_angle_after_deg"][1]:.2f}°；加入用户明确提供的平行软先验后为 {graph["parallel_angle_after_deg"][0]:.2f}°/{graph["parallel_angle_after_deg"][1]:.2f}°。没有分别旋转室外点云或压平高度。',
        f'- 冻结最优建图：室内1009帧、室外1797帧。只复用逐文件哈希一致的2D分割，不复用旧身份、旧地图或旧语义聚合历史。',
        f'- 主地面支持共 {len(support):,} 格；增加 {completion["added_cells"]} 个真实小踏面格后，起点连通分量 {topology["start_component_cells"]:,} 格。这个数是障碍检查前的拓扑量，不是导航成功率。',
        f'- 3类文本检索 × 2种到达策略；通过估计地图连续几何验收 {successful}/{len(rows)} 条件。**语义检索是否正确仍需看照片定性判断；几何证书不是实机成功率。**',
        f'- **室外导航仍未成功。** 对同一地图的独立一致性诊断：每秒取样的估计本体位姿中，{consistency["occupied_conflicts"]}/{consistency["samples"]} 与估计occupied支撑冲突，{consistency["unsupported"]}/{consistency["samples"]} 缺少名义地面支撑。起点有限搜索图的{component_nodes}节点分量已穷尽，但不等于证明连续空间无路。物理机器狗实际走过这些区域，不能把地图/位姿不一致叫真实碰撞；剩余姿态/深度/外参误差、活动门和支撑保守性尚不能区分归因。',
        '- 定性复核：蓝色门、庭院长椅在候选原图中可见；“晾晒衣服”在当前第一候选照片中尚未确认（有电动车及人物），明确记为未解决，不能因余弦分数或路径可达就宣布任务成功。07b提供所有保存的跨视角证据。',
        '', '## 完整技术路线', '',
        '1. 原始包只读、完整性审计、RGB-D匹配、硬件D2C内参与静态TF；排除已检测动态/失效深度。没有将反光、模糊或无效深度补成虚构表面。',
        '2. 独立 RTAB-Map F2M → 跨视角回环独立SIFT/PnP/深度复核 → GTSAM实际原生信息矩阵、实测水平法向、明示平行软先验 → 经验证前导恢复。没有使用旧实时位姿重置或外推失效odom。返程楼梯/侧廊高度仍是估计；额外局部平面/回环候选未证明更准确，全部保留为诊断而未偷换主输入。',
        '3. 室内沿用冻结 three_branch_indoor_v1：CropFormer/深度前端、OVI在线身份/视角覆盖/SigLIP语义、持续增量实例GMM。室外沿用冻结R/three-branch coherent流水线：类别无关区域、几何身份融合与对象级开放词汇语言库。两域共享世界坐标，ID加命名空间；不同语言空间不直接相加。',
        '4. 规划使用独立完整3D分支：按时间顺序将全部2806个固定关键帧，用实际室内冻结配置的0.08m原生参数直接 integrate_depth；不是末帧拟合或统一缩小旧椭球。导出所有occupied/free均值、协方差、稳定ID和权重，语言/实例均不输入该分支。原有两个域的实例/语义原生地图仍保留，不将其并集当作唯一的全场景几何；原室外resolved几何起始0.60m/最大簇长2.40m，读出器默认0.50m日志不代表运行配置。对象GMM/语言库和主几何共享位姿，但ID命名空间不同。室内身份运行时仍有OVI TSDF，不能声称整套TSDF-free/完全可恢复。',
        '5. 开放检索在对应冻结文本编码器中做对象级余弦排序；主目标必须仍有当前非零几何支持。历史质心排名单独归档；相机观测须有官方OVI选定视图或深度一致投影，普通上下文照片不冒充目标证据。',
        '6. 规划使用半径0.19m球体，起点为第0帧恢复的真实本体位置。全局地面图来自实测多视图水平面/踏面；在原有±0.12m名义球心支撑带内取0/±0.119m三层搜索，未增加任何支撑空间。free快速边证书校验地图指纹、半径和margin；只有完全穷尽的静态图分量可缓存不可达，超时不作为不可达证据。没有插值地面、用采集路线代替计划或证明机器狗足端动力学。',
        '7. 官方Splat碰撞/走廊/样条核心 + 明示地面初始化适配 + 已有最佳稀疏自由椭球SOCP。自由椭球对实际Bezier控制点施加二阶锥约束，加入精确各向异性积分(λ=.001)与净空偏好(0.019m，β=100)。occupied硬分离、地面支撑、端点与C3约束不被free抵消。实际保存的连续Bezier曲线另行独立验收，不只验收离散采样点。',
        '', '## 实测任务指标', '',
        '| 查询 | 到达策略 | 状态 | 路径 m | 端点误差 m | 距对象中心 m | 全尝试 s | 成功尝试SOC数 | free走廊命中 |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:readme.append('| '+' | '.join([r['query_id'],r['arrival_policy'],r['status'],number(r['path_length_m']),number(r['endpoint_error_m'],6),number(r['object_center_distance_m']),number(r['all_attempts_s']),str(r['soc_constraints']),str(r['free_corridor_hits'])])+' |')
    readme+=['', 'observed_viewpoint 为保存的目标观测位姿；object_approach 为目标附近有实测地面支持的安全候选。不同候选不冒充同一任务的严格算法消融；0.19m/新位姿/新支持图与旧0.23m报告也不能直接当受控方法增益。所有失败与累计尝试时间均在 JSON 中。',
        '', '## 地图与处理资源（如实分口径）', '',
        '| 域 | 帧 | occupied/free | 原生几何 MiB | 全部发布地图/辅助场 MiB | P50/P95 s | 峰值RSS GiB | Torch峰值VRAM GiB |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for domain in ['indoor','outdoor']:
        v=resources[domain];n=manifest['native'][domain]
        readme.append(f'| {domain} | {v["completed_frames"]} | {n["occupied"]:,}/{n["free"]:,} | {n["native_bytes"]/2**20:.2f} | {v["published_map_and_field_bytes"]/2**20:.2f} | {v["latency_p50_s"]:.3f}/{v["latency_p95_s"]:.3f} | {v["peak_rss_bytes"]/2**30:.2f} | {v["peak_vram_bytes"]/2**30:.2f} |')
    if master:
        readme+=['',f'独立纯3D分支：{master["frames"]}帧，{master["elapsed_s"]:.2f}s（{master["frames"]/master["elapsed_s"]:.2f} selected FPS），occupied/free {master["occupied"]:,}/{master["free"]:,}，原生文件 {master["native_bytes"]/2**20:.2f} MiB，CPU峰值RSS {master["peak_rss_bytes"]/2**30:.2f} GiB。**使用固定离线回环位姿的几何增量重放速度，不是端到端在线SLAM/开放词汇系统速度。** 此地图字节另外加到上述语义域存储；原始重放谱系日志是研究产物，不冒充原生地图文件。']
    readme+=['', '原生几何文件小不代表整个系统内存同样小；对象表、累积证据、辅助场全部单列。室内TSDF仍计入RSS。Torch max_memory_allocated不含原生CUDA分配和其他进程。并发运行、两个不同前端/计时边界，不作受控速度比较，也不宣称本次离线全局重建实时。',
        '', '## 图册与复现', '',
        '- 01–04c：原始场景、位姿、回环、质量、真实踏面补全、估计地图一致性和失败证据。',
        '- 05–06：全场景及五个局部ROI；逐行显示原RGB/彩色表面、occupied椭球、free椭球。绘图抽样数明示，建图/规划使用完整数据。',
        '- 07：每查询top-3真实观测、二维椭球重投影和局部三维对象支持。余弦值不是概率或真值。',
        '- 08：六个条件的真实路径或明确失败；含去顶俯视、原场景和occupied/free叠加，避免屋顶遮挡。',
        '- 09：存储与计时；完整逐文件SHA/源码提交/设备见 reproduction.json、manifest.json。',
        '', '```bash',
        'PYTHONPATH=src python scripts/run-go2w-refined-missions.py --root /runs/go2w_refined_20261107 --gpu 6',
        'PYTHONPATH=src:third_party/OVI-MAP:third_party/OVI-MAP/scripts pytest -q tests third_party/OVI-MAP/scripts/tests',
        'ctest --test-dir third_party/GMMap/build-cpu --output-on-failure',
        '```', '', '大数据、完整地图、原始证据和运行日志保存在 /data、/runs；这里仅发布经校验的派生图册/指标。检测到的人在发布RGB中模糊处理，原图不修改。**没有GT位姿/实例/语义，不捏造ATE/mIoU/AP；没有向机器狗发送运动命令，也没有物理安全保证。**', '']
    (folder/'README.md').write_text('\n'.join(readme))
    # Only the validated, small, derived publication is copied to Git.
    expected=[v['file'] for v in figures]+['README.md','summary.json','task_metrics.json','publication_redaction.json','reproduction.json','real_capture_refined.pdf','interactive_map.html','index.html']
    for name in expected:
        p=folder/name
        if not p.is_file() or p.stat().st_size==0:raise ValueError('Incomplete report: '+name)
        if p.stat().st_size>=90*2**20:raise ValueError('Publication file too large for repository: '+name)
    if nav['map_sha256']!=sha256(task_map/'native_geometry.npz'):raise ValueError('Navigation map changed')
    if nav['support_sha256']!=sha256(support_folder/'ground_support.npz'):raise ValueError('Navigation support changed')
    if len(rows)!=6 or len({(r['query_id'],r['arrival_policy']) for r in rows})!=6:raise ValueError('Incomplete mission conditions')
    if abs(nav['radius_m']-.19)>1e-12:raise ValueError('Wrong robot radius')
    info=subprocess.check_output(['pdfinfo',str(folder/'real_capture_refined.pdf')],text=True)
    pages=int(next(line.split(':',1)[1] for line in info.splitlines() if line.startswith('Pages:')))
    if pages!=len(figures)+2:raise ValueError('Incomplete PDF page count')
    for row in figures:
        im=cv2.imread(str(folder/row['file']))
        if im is None or min(im.shape[:2])<900:raise ValueError('Unreadable/low-resolution figure')
    publication=Path(__file__).resolve().parents[3]/'reports/latest/real_capture_refined_20261107';publication.mkdir(exist_ok=True)
    for name in expected:shutil.copy2(folder/name,publication/name)
    atomic_json(publication/'manifest.json',dict(schema='derived_publication_v1',raw_run_root=str(root),
        files=[dict(file=n,sha256=sha256(publication/n),bytes=(publication/n).stat().st_size) for n in expected],
        no_raw_bags_maps_or_weights=True,derived_report_explicitly_authorized=True))
    validation=dict(valid=True,complete_conditions=len(rows),certified_conditions=successful,
        rgbd_frames=9523,pose_frames=len(t),pdf_pages=pages,figures=len(figures),all_expected_files_checked=True,
        map_and_support_sha256_match=True,public_image_redaction_receipts=True,
        no_gt_metrics_fabricated=True,no_physical_robot_control=True)
    atomic_json(publication/'validation.json',validation);atomic_json(folder/'validation.json',validation)
    return summary
