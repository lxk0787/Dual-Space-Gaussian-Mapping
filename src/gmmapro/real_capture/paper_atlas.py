"""Multi-scale real-capture atlas: actual RGB, colored ellipsoids and timings.

Display-only; never updates labels, features, geometry, targets or path proofs.
"""
import csv
import html
import json
import shutil
import textwrap
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, to_hex, to_rgba
from matplotlib.patches import ConnectionPatch, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection

from .io import atomic_json, sha256
from .navigation import planning_geometry
from .outdoor_navigation_report import checked_profile, validation_cache, REVIEWS
from .paper_metrics import capture_inventory, scalar_query_field, summary
from .refined_report import PublicRGB, axes3, projection, wire
from .report import mapping_metrics
from .tasks import load_objects

LABELS = dict(blue_door='Blue door', courtyard_bench='Courtyard bench', parked_car='White parked car',
              parked_bicycles='Parked bicycles', tree_trunk='Tree trunk', flower_planter='Concrete planter',
              pavilion_column='Pavilion column (?)', building_entrance='Building entrance', laundry='Laundry (?)')
PALETTE = ['#167d8d', '#d65b48', '#3d6ec2', '#b88815', '#7f50a4', '#2d965f', '#ba4d86', '#925e35', '#737d8a']


def sample_ids(length, maximum):
    return np.unique(np.linspace(0, length-1, min(maximum, length)).astype(int)) if length else np.empty(0, int)


def unit_mesh(nu=13, nv=8):
    u = np.linspace(0, 2*np.pi, nu); v = np.linspace(0, np.pi, nv)
    xyz = np.stack([np.outer(np.cos(u), np.sin(v)), np.outer(np.sin(u), np.sin(v)),
                    np.outer(np.ones_like(u), np.cos(v))], axis=-1).reshape(-1, 3)
    faces = []
    for i in range(nu-1):
        for j in range(nv-1):
            a = i*nv+j; b = (i+1)*nv+j
            faces.extend([[a, b, a+1], [b, b+1, a+1]])
    return xyz, np.asarray(faces, int)


def ellipsoid_vertices(mean, covariance, sigma=2.):
    value, vectors = np.linalg.eigh(covariance)
    if not np.isfinite(value).all() or value.min() <= 0:
        raise ValueError('Cannot display invalid covariance as an ellipsoid')
    unit, faces = unit_mesh()
    return mean + (unit*np.sqrt(value)*sigma) @ vectors.T, faces


def filled_ellipsoids(ax, means, covariances, colors, *, maximum=650, alpha=.55, sigma=2.):
    ids = sample_ids(len(means), maximum)
    if not len(ids): return 0
    if isinstance(colors, str): colors = np.tile(to_rgba(colors), (len(means), 1))
    colors = np.asarray(colors)
    polygons, facecolors = [], []
    for i in ids:
        vertices, faces = ellipsoid_vertices(means[i], covariances[i], sigma)
        polygons.extend(vertices[faces]); facecolors.extend([colors[i]]*len(faces))
    mesh = Poly3DCollection(polygons, facecolors=facecolors, edgecolors='none', alpha=alpha, zsort='average')
    mesh.set_rasterized(True); ax.add_collection3d(mesh)
    return len(ids)


def rgb_for_means(means, surface, rgb, *, maximum_distance=.18):
    """Appearance only: nearest measured surface, unknown stays gray."""
    distance, ids = cKDTree(surface).query(means)
    color = np.full((len(means), 3), .66)
    good = distance <= maximum_distance; color[good] = rgb[ids[good]]
    return color, good


def projected_roi(means, covariances, pose, intrinsics, shape, *, minimum_pixels=100):
    """Visible finite 2-sigma support bounds; never a predicted or GT mask.

    Entire supports crossing the near plane are excluded rather than projected
    through infinity. The ROI is display-only, clipped to actual image bounds.
    """
    inv = np.linalg.inv(pose); points = []
    h, w = shape[:2]
    for mean, cov in zip(means, covariances):
        vertices, _ = ellipsoid_vertices(mean, cov)
        pc = vertices @ inv[:3, :3].T + inv[:3, 3]
        if pc[:, 2].min() <= .2: continue
        uv = pc @ intrinsics.T; uv = uv[:, :2]/uv[:, 2:]
        if uv[:, 0].max() < 0 or uv[:, 0].min() >= w or uv[:, 1].max() < 0 or uv[:, 1].min() >= h: continue
        points.extend(uv.tolist())
    if not points: return None
    points = np.asarray(points)
    lower = np.maximum(points.min(0), [0, 0]); upper = np.minimum(points.max(0), [w, h])
    center = (lower+upper)/2; extent = np.maximum(upper-lower+36, minimum_pixels)
    x0, y0 = np.maximum(np.floor(center-extent/2), [0, 0]).astype(int)
    x1, y1 = np.minimum(np.ceil(center+extent/2), [w, h]).astype(int)
    return [int(x0), int(y0), int(x1), int(y1)] if x1>x0 and y1>y0 else None


def mapxy(points):
    """Rigid +90deg display rotation only; no deformation or y-up confusion."""
    return np.column_stack([-points[:, 1], points[:, 0]])


def clean_map(ax):
    ax.set_aspect('equal', adjustable='box'); ax.grid(alpha=.12)
    ax.set_xlabel('scene -world y [m]'); ax.set_ylabel('world x [m]')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)


def background(ax, cloud, colors, *, maximum=100000, alpha=.55):
    ids = sample_ids(len(cloud), maximum); p = mapxy(cloud[ids])
    ax.scatter(p[:, 0], p[:, 1], c=colors[ids], s=.65, alpha=alpha, rasterized=True, linewidths=0)
    clean_map(ax)


def curve_plot(ax, xyz, color, *, lw=1.8, label=None):
    xy = mapxy(xyz); ax.plot(*xy.T, color=color, lw=lw, label=label)
    ax.scatter(*xy[0], c='#142b45', s=22, marker='s', zorder=5)
    ax.scatter(*xy[-1], c=color, s=40, edgecolors='white', linewidths=.7, zorder=6)


def format_bytes(value):
    return f'{value/1e6:.2f} MB / {value/2**20:.2f} MiB'


def checked_candidate_geometry(candidate, support):
    """Frozen preview NPZ must still equal actual object/native-parent support."""
    expected = support(int(candidate['object_id']))
    with np.load(candidate['geometry']) as z:
        actual = tuple(z[k].copy() for k in ['means','covariances','weights'])
    for a,b in zip(actual, expected):
        np.testing.assert_array_equal(a,b)
    return actual[:2]


def generate(root, work, previous, publish):
    root, work, previous, publish = map(Path, [root, work, previous, publish])
    if publish.exists(): raise FileExistsError('Preserve old publication; choose an empty target')
    work.mkdir(parents=True, exist_ok=True); out = work/'atlas'
    if out.exists(): raise FileExistsError('Preserve drafts; choose another work directory')
    out.mkdir(); source = sha256(__file__)
    prior = json.loads((previous/'metrics.json').read_text())
    config = json.loads((root/'config.resolved.json').read_text())
    manifest = json.loads((root/'task-map/manifest.json').read_text())
    profile = checked_profile(manifest['profiles'], config)
    navs = [json.loads((root/f'navigation-shard-{i}/results.json').read_text()) for i in range(2)]
    _, reused = validation_cache(previous/'metrics.json', config, navs)
    for record in prior['independent_curve_acceptance']:
        if not record['certificate']['valid']: raise ValueError('Unaccepted published curve')
    retrieval_path = root/'task-map/retrieval/results.json'
    if sha256(retrieval_path) != config['retrieval_sha256']: raise ValueError('Frozen retrieval changed')
    retrieval = json.loads(retrieval_path.read_text()); queries = {r['query_id']: r for r in retrieval['queries']}
    rows = prior['seed0_tasks']; raw_tasks = [t for n in navs for t in n['tasks']]
    if {(r['query_id'], r['arrival_policy']) for r in rows} != {(t['query_id'], t['arrival_policy']) for t in raw_tasks}:
        raise ValueError('Task mismatch')
    known_curves = {r['path_sha256'] for r in prior['independent_curve_acceptance']}
    curves, proof_reuse = {}, []
    for task in raw_tasks:
        if task['status'] != 'certified_estimated_map': continue
        digest = sha256(task['path'])
        if digest not in known_curves: raise ValueError('Trajectory not covered by frozen validation')
        with np.load(task['path']) as z: curves[(task['query_id'], task['arrival_policy'])] = z['xyz'].copy()
        proof_reuse.append(dict(path=task['path'], sha256=digest))
    benchmark = json.loads((work/'readout-benchmark/results.json').read_text())
    if benchmark['retrieval_sha256'] != sha256(retrieval_path) or benchmark['manifest_sha256'] != sha256(root/'task-map/manifest.json'):
        raise ValueError('Benchmark bank does not match evaluation')
    if not benchmark.get('input_sha256') or any(sha256(path)!=digest for path,digest in benchmark['input_sha256'].items()):
        raise ValueError('Benchmark object/semantic input bytes changed')
    vectors = np.load(work/'readout-benchmark/text_vectors.npz')
    if sha256(work/'readout-benchmark/text_vectors.npz') != benchmark['text_vectors_sha256']: raise ValueError('Changed text vectors')
    inventory = capture_inventory(manifest, config, root)
    resources = mapping_metrics(manifest)
    native = json.loads((Path(manifest['planning_geometry']['source'])/'manifest.json').read_text())
    geometry_latency = [r['integration_s'] for r in native['frame_records']]
    native_performance = dict(frames=native['frames'], elapsed_s=native['elapsed_s'], fps=native['frames']/native['elapsed_s'],
                              integration_s=summary(geometry_latency), peak_rss_bytes=native['peak_rss_bytes'],
                              scope='Geometry-only chronological integration; excludes pose recovery, segmentation, visual embeddings and semantic association.')
    times = {key: summary([r[key] for r in rows if r['domain']=='outdoor' and r.get(key) is not None])
             for key in ['all_attempts_s', 'successful_attempt_s', 'times_astar', 'times_collision_set', 'times_polytope', 'times_opt', 'solver_s']}
    # Reuse exact same frozen field used to retrieve the objects, not language
    # copied onto the independent geometry-only planner map by nearest neighbor.
    field_path = Path(manifest['outdoor'])/'field_map/field_query.npz'; field = np.load(field_path)
    scalar = {}
    for qid, q in queries.items():
        if q['domain'] == 'outdoor':
            scalar[qid] = scalar_query_field(field['query_indptr'], field['query_columns'], field['query_mass'],
                                             field['query_objects'], field['feature_ids'], field['features'], vectors[qid])
    values = np.concatenate([v[np.isfinite(v)] for v in scalar.values()])
    norm = Normalize(*np.percentile(values, [2, 98]), clip=True); cmap = plt.get_cmap('magma')
    source_map=Path(manifest['source_task_map'])
    if sha256(source_map/'manifest.json') != manifest['source_task_map_sha256']:
        raise ValueError('Original source-map manifest changed')
    source_manifest=json.loads((source_map/'manifest.json').read_text())
    native_path = source_map/'native_geometry.npz'
    if sha256(native_path) != source_manifest['native_geometry_sha256']:
        raise ValueError('Original complete native visualization geometry changed')
    with np.load(native_path) as z: occupied, free, adapter = planning_geometry(z)
    surface_path = Path(manifest['source_task_map'])/'observed_surface.npz'
    with np.load(surface_path) as z: cloud = z['xyz'].copy(); colors = z['rgb'].astype(float)/255
    # A displayed sample only, not a density change in native GMMap.
    geometry_ids = sample_ids(len(occupied['means']), 7500)
    geometry_color, rgb_known = rgb_for_means(occupied['means'][geometry_ids], cloud, colors)
    low = cloud[:, 2] < 1.8; cc = cloud[low]; cr = colors[low]
    public = PublicRGB(); images, panels = [], []
    pdf = PdfPages(out/'real_capture_paper_atlas.pdf')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 9,
                         'figure.facecolor':'white', 'savefig.facecolor':'white', 'pdf.fonttype':42})
    def save(fig, name):
        fig.savefig(out/(name+'.png'), dpi=175, bbox_inches='tight')
        pdf.savefig(fig, bbox_inches='tight'); plt.close(fig); images.append(name+'.png')
    def footer(fig, text):
        fig.text(.03, .017, text, fontsize=8, color='#586576', va='bottom')
    supports={domain:load_objects(manifest,domain)[2] for domain in {q['domain'] for q in queries.values()}}
    candidate_geometry={}
    for q in queries.values():
        for candidate in q['candidates']:
            candidate_geometry[candidate['geometry']]=checked_candidate_geometry(candidate,supports[q['domain']])
    def candidate_data(candidate):
        return candidate_geometry[candidate['geometry']]
    def photo(ax, candidate, qid, index=0, *, inset=False):
        views = candidate['observations']
        if not views:
            ax.text(.5,.5,'No saved RGB witness',ha='center'); ax.axis('off'); return None
        view = views[min(index,len(views)-1)]; im = public(view['rgb'])
        means, cov = candidate_data(candidate)
        pose = np.asarray(view['world_from_camera']); K = np.asarray(profile['profiles'][queries[qid]['domain']]['intrinsics'])
        box = projected_roi(means, cov, pose, K, im.shape)
        ax.imshow(im); ax.axis('off')
        if box:
            x0,y0,x1,y1=box; ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,ec=PALETTE[list(queries).index(qid)],lw=2))
            if inset:
                overlay=projection(im.copy(),means,cov,pose,K,maximum=120)
                ins=ax.inset_axes([.57,.04,.42,.46]); ins.imshow(overlay[y0:y1,x0:x1]); ins.set_xticks([]); ins.set_yticks([])
                for spine in ins.spines.values(): spine.set_edgecolor(PALETTE[list(queries).index(qid)]); spine.set_linewidth(1.5)
                fig= ax.figure; fig.add_artist(ConnectionPatch((x1,y1),(0,0),coordsA=ax.transData,coordsB=ins.transAxes,
                                                             color=PALETTE[list(queries).index(qid)],lw=.9))
        return dict(rgb_sha256=sha256(view['rgb']), source_frame_id=view['source_frame_id'],
                    box_xyxy=box, object_id=candidate['object_id'], rank=candidate['rank'])

    # Main paper overview: full scene and four linked real-photo close-ups.
    fig=plt.figure(figsize=(17,10));grid=fig.add_gridspec(2,4,height_ratios=[1.7,1],hspace=.12,wspace=.12,left=.025,right=.98,bottom=.06,top=.92)
    ax=fig.add_subplot(grid[0,:]); background(ax,cc,cr)
    hero=['blue_door','parked_car','courtyard_bench','flower_planter']
    for n,qid in enumerate(hero):
        color=PALETTE[list(queries).index(qid)]; xyz=curves.get((qid,'object_approach'))
        if xyz is not None: curve_plot(ax,xyz,color,lw=1.2,label=LABELS[qid])
        target=queries[qid]['candidates'][0]; panel=fig.add_subplot(grid[1,n]); receipt=photo(panel,target,qid,inset=True)
        panel.set_title(f'({chr(98+n)}) {LABELS[qid]}\nrank 1, ID {target["object_id"]}',loc='left',fontweight='bold',fontsize=10)
        point=mapxy(np.asarray([target['center']]))[0]
        ax.annotate(chr(98+n),point,xytext=(5,8),textcoords='offset points',fontsize=11,fontweight='bold',color=color)
        fig.add_artist(ConnectionPatch(point,(.5,1),coordsA=ax.transData,coordsB=panel.transAxes,color=color,lw=.8,alpha=.65))
        panels.append(dict(query_id=qid,panel='hero',**(receipt or {})))
    ax.legend(fontsize=8,loc='upper left');ax.set_title('(a) Complete routes + original RGB-D scene',loc='left',fontweight='bold')
    fig.suptitle('Open-vocabulary ellipsoid map: retrieval to full-route navigation',fontsize=19,fontweight='bold',y=.99)
    footer(fig,'Actual captured RGB, automatic person blur. Colored boxes/crops = projected 2-sigma model support, NOT masks or semantic GT. Routes are computed, not executed.')
    save(fig,'01_paper_overview_linked_targets')

    # Large same-area views: natural RGB surface, true RGB ellipsoids, and
    # query-limited semantic evidence. Different source branches are explicit.
    fig=plt.figure(figsize=(17,11));grid=fig.add_gridspec(2,2,hspace=.25,wspace=.16)
    ax=fig.add_subplot(grid[0,0]);background(ax,cc,cr,maximum=180000);ax.set_title('(a) Observed RGB-D surface | display cutaway z < 1.8 m',loc='left')
    ax=fig.add_subplot(grid[0,1]);ids=geometry_ids[occupied['means'][geometry_ids,2]<1.8]
    keep=occupied['means'][geometry_ids,2]<1.8
    for p,cov,col in zip(occupied['means'][ids],occupied['covariances'][ids],geometry_color[keep]):
        val,V=np.linalg.eigh(cov[:2,:2]);theta=np.linspace(0,2*np.pi,17);unit=np.array([np.cos(theta),np.sin(theta)])
        xy=(V@np.diag(2*np.sqrt(val))@unit).T+p[:2]; xy=mapxy(np.c_[xy,np.zeros(len(xy))]);ax.fill(*xy.T,color=col,alpha=.5,lw=0)
    clean_map(ax);ax.set_title('(b) Native geometry: RGB-colored occupied 2-sigma ellipsoids',loc='left')
    ax=fig.add_subplot(grid[1,:]);background(ax,cc,cr,maximum=100000,alpha=.18)
    qids=list(scalar);matrix=np.column_stack([scalar[q] for q in qids]);valid=np.isfinite(matrix).any(1)
    winner=np.nanargmax(np.where(np.isfinite(matrix),matrix,-np.inf),axis=1)
    for i,qid in enumerate(qids):
        keep=valid&(winner==i);col=PALETTE[list(queries).index(qid)]
        for j in np.flatnonzero(keep):
            val,V=np.linalg.eigh(field['covariance'][j,:2,:2]);theta=np.linspace(0,2*np.pi,17)
            xy=(V@np.diag(2*np.sqrt(val))@np.array([np.cos(theta),np.sin(theta)])).T+field['means'][j,:2]
            xy=mapxy(np.c_[xy,np.zeros(len(xy))]);ax.fill(*xy.T,color=col,alpha=.65,lw=0,rasterized=True)
        ax.plot([],[],color=col,lw=5,label=LABELS[qid])
    ax.legend(loc='upper left',ncol=4,fontsize=8);ax.set_title('(c) Query-limited semantic evidence on occupied native parents | eight frozen outdoor texts, NOT semantic GT',loc='left')
    footer(fig,'(b) nearest measured RGB within 0.18 m, otherwise gray; no RGB stored in native GMMap. (c) separate frozen semantic branch; free Gaussians have no class or embedding. Display subsets only.')
    save(fig,'02_rgb_and_query_semantic_map')

    # Every query gets a 6-panel detailed sheet AND an uncurated top-3 sheet.
    for qid,q in queries.items():
        color=PALETTE[list(queries).index(qid)];target=q['candidates'][0];m,cov=candidate_data(target)
        fig=plt.figure(figsize=(17,11));grid=fig.add_gridspec(2,3,hspace=.25,wspace=.20,left=.04,right=.97,bottom=.09,top=.87)
        ax=fig.add_subplot(grid[0,0]);receipt=photo(ax,target,qid);ax.set_title('(a) Original RGB + model support box',loc='left')
        bx=fig.add_subplot(grid[0,1]);bx.axis('off')
        if receipt is not None:
            view=target['observations'][0];im=public(view['rgb']);K=np.asarray(profile['profiles'][q['domain']]['intrinsics'])
            over=projection(im.copy(),m,cov,np.asarray(view['world_from_camera']),K,maximum=180);box=receipt['box_xyxy']
            if box:
                x0,y0,x1,y1=box;bx.imshow(over[y0:y1,x0:x1]);fig.add_artist(ConnectionPatch((x1,y0),(0,1),coordsA=ax.transData,coordsB=bx.transAxes,color=color,lw=1.2))
            else: bx.imshow(over);bx.text(.02,.03,'No finite projected support ROI',transform=bx.transAxes,color='white',backgroundcolor='black',fontsize=8)
        bx.set_title('(b) Linked zoom: projected 2-sigma evidence',loc='left')
        center=np.asarray(target['center']); extent=np.maximum(np.ptp(m,axis=0)+1.6,[3.,3.,2.4]) if len(m) else np.array([3.,3.,2.4])
        # Keep model and its accumulated observation centroid visible together.
        if len(m): center=(np.minimum(m.min(0),center)+np.maximum(m.max(0),center))/2
        extent=np.minimum(np.maximum(extent,2),[12,12,6]);lower=center-extent/2;upper=center+extent/2
        local=np.all((cloud>=lower)&(cloud<=upper),axis=1);lp=cloud[local];lc=colors[local];pick=sample_ids(len(lp),16000)
        ax3=fig.add_subplot(grid[0,2],projection='3d');ax3.scatter(*lp[pick].T,c=lc[pick],s=1.5,alpha=.25,rasterized=True,linewidths=0)
        # Local panels query the COMPLETE native occupied set, not the sparse
        # global display pool. Otherwise the figure falsely looks under-mapped.
        ii=np.flatnonzero(np.all((occupied['means']>=lower)&(occupied['means']<=upper),axis=1))
        shown_geometry=0
        if len(ii):
            cols,_=rgb_for_means(occupied['means'][ii],cloud,colors);shown_geometry=filled_ellipsoids(ax3,occupied['means'][ii],occupied['covariances'][ii],cols,maximum=650,alpha=.65)
        target_rgb,_=rgb_for_means(m,cloud,colors) if len(m) else (np.empty((0,3)),None)
        filled_ellipsoids(ax3,m,cov,target_rgb,maximum=150,alpha=.85);wire(ax3,m,cov,color=color,sigma=2,maximum=100,alpha=.9)
        ff=np.all((free['means']>=lower)&(free['means']<=upper),axis=1)
        wire(ax3,free['means'][ff],free['covariances'][ff],color='#339bb7',sigma=3,maximum=40,alpha=.12)
        axes3(ax3,lower,upper,elev=30,azim=-62);ax3.set_title(f'(c) RGB ellipsoids: display {shown_geometry}/{len(ii)} local occupied',loc='left')
        am=fig.add_subplot(grid[1,0]);background(am,cc,cr,maximum=90000,alpha=.4)
        qrows=[r for r in rows if r['query_id']==qid]
        for policy,pc in [('observed_viewpoint','#4d83be'),('object_approach',color)]:
            xyz=curves.get((qid,policy))
            if xyz is not None:curve_plot(am,xyz,pc,label='viewpoint' if policy=='observed_viewpoint' else 'approach')
        am.legend(fontsize=8);am.set_title('(d) Full route from original capture start',loc='left')
        sem=fig.add_subplot(grid[1,1],projection='3d');sem.scatter(*lp[pick].T,c='#aeb5ba',s=1,alpha=.12,rasterized=True,linewidths=0)
        sem_count=0
        if qid in scalar:
            select=np.all((field['means']>=lower)&(field['means']<=upper),axis=1)&np.isfinite(scalar[qid])
            sem_count=int(select.sum());cols=cmap(norm(scalar[qid][select]))
            filled_ellipsoids(sem,field['means'][select],field['covariance'][select],cols,maximum=650,alpha=.7)
            cax=sem.inset_axes([.12,-.14,.76,.035]);cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal');cb.set_label('Object-mixture cosine (not probability)',fontsize=8);cb.ax.tick_params(labelsize=8)
        else:
            filled_ellipsoids(sem,m,cov,color,maximum=150,alpha=.65)
            sem.text2D(.02,.93,'Indoor SigLIP: distinct feature space',transform=sem.transAxes,fontsize=8)
        wire(sem,m,cov,color=color,sigma=2,maximum=100,alpha=.9)
        axes3(sem,lower,upper,elev=30,azim=-62);sem.set_title('(e) Query-semantic colored occupied ellipsoids',loc='left')
        for axis3 in [ax3,sem]:
            axis3.tick_params(labelsize=7,pad=0)
            for axis in [axis3.xaxis,axis3.yaxis,axis3.zaxis]:axis.label.set_size(8)
        at=fig.add_subplot(grid[1,2]);at.axis('off')
        data=[]
        for r in qrows:
            data.append([('Viewpoint' if r['arrival_policy']=='observed_viewpoint' else 'Approach'),str(r['rank']),f"{r.get('path_length_m',float('nan')):.2f}",f"{r['all_attempts_s']:.2f}"])
        table=at.table(cellText=data,colLabels=['Arrival','rank','length m','all tries s'],cellLoc='center',bbox=[0,.64,1,.25]);table.auto_set_font_size(False);table.set_fontsize(9)
        query_ms=benchmark['per_query'][qid]['total_s']['mean']*1000
        lines=[f'Rank-1 object ID {target["object_id"]}; cosine {target["cosine"]:.4f}',
               f'Saved support: {len(m)} ellipsoids; local semantic parents: {sem_count}',
               f'Resident text + exact ranking: {query_ms:.2f} ms / query',
               'Ranked alternatives: '+', '.join(f"#{r['rank']} ID{r['object_id']} ({r['cosine']:.3f})" for r in q['candidates']),
               REVIEWS[qid]]
        at.text(0,.59,'\n\n'.join(textwrap.fill(line,49) for line in lines),va='top',fontsize=9)
        at.set_title('(f) Retrieval and navigation, no GT claims',loc='left')
        fig.suptitle(f'{LABELS[qid]}  |  "{q["text"]}"',fontsize=18,fontweight='bold',y=.985)
        fig.text(.04,.915,'Rank 1 retrieval is shown even when navigation falls back. RGB boxes/crops and colored support are model evidence, not semantic masks.',fontsize=10,color='#566575')
        footer(fig,'Full immutable occupied/free map used by planner. Native geometry and frozen semantic branch are separate. Body r=0.13m; computed geometric arrival is not hardware execution.')
        save(fig,'target_'+qid);panels.append(dict(query_id=qid,panel='detailed',semantic_parents=sem_count,
                                                local_occupied_total=len(ii),local_occupied_displayed=shown_geometry,**(receipt or {})))
        fig,axes=plt.subplots(1,3,figsize=(16,5.8))
        for ax,candidate in zip(axes,q['candidates']):
            receipt2=photo(ax,candidate,qid,inset=True)
            ax.set_title(f'Rank {candidate["rank"]} | ID {candidate["object_id"]} | cosine {candidate["cosine"]:.4f}\n{candidate["support_components"]} support components',loc='left',fontsize=11)
            panels.append(dict(query_id=qid,panel='top3',**(receipt2 or {})))
        fig.suptitle(LABELS[qid]+' — frozen top-3 alternatives, NOT independently annotated positives',fontsize=16,fontweight='bold')
        footer(fig,REVIEWS[qid]+'  |  Insets magnify only recorded pixels; no generative fill or super-resolution.')
        save(fig,'top3_'+qid)

    # Resources: expose all relevant scopes instead of calling 31 MB the system.
    fig,axes=plt.subplots(2,2,figsize=(16,10));b=inventory['group_bytes']
    labels=['Native geometry','Geometry + query inputs','Current navigation + query inputs','Saved mapping directories']
    amounts=[b['native_geometry'],inventory['geometry_plus_query_readout_bytes'],inventory['current_planning_query_input_bytes'],inventory['saved_mapping_artifact_directories']['unique_serialized_bytes']]
    axes[0,0].barh(labels,np.array(amounts)/1e6,color=['#307ea1','#397c68','#af7657','#888d99'])
    for i,v in enumerate(amounts):axes[0,0].text(v/1e6+3,i,f'{v/1e6:.2f} MB',va='center',fontsize=9)
    axes[0,0].set(xlabel='Serialized logical MB (10^6 bytes)',title='Different scopes, NOT additive bars');axes[0,0].set_xlim(0,max(amounts)/1e6*1.25)
    domains=list(benchmark['per_domain']);xx=np.arange(len(domains))
    encoding=[benchmark['per_domain'][d]['text_s']['mean']*1000 for d in domains];ranking=[benchmark['per_domain'][d]['rank_s']['mean']*1000 for d in domains]
    axes[0,1].bar(xx,encoding,label='Official text + GPU transfer',color='#6b9cbb');axes[0,1].bar(xx,ranking,bottom=encoding,label='Unmodified CPU rank_objects',color='#d6a05b')
    axes[0,1].set(xticks=xx,xticklabels=domains,ylabel='mean ms / query',title='Resident encoder; 3 seeds x 3 repeats / text');axes[0,1].legend(fontsize=8)
    names=['All attempts','Successful attempt','A* (success)','Collision set','Polytopes','Optimizer','SOCP solve']
    keys=list(times);means=[times[k]['mean'] for k in keys];axes[1,0].barh(names,means,color='#477b9b');axes[1,0].invert_yaxis()
    for i,v in enumerate(means):axes[1,0].text(v+.3,i,f'{v:.3f} s',va='center',fontsize=9)
    axes[1,0].set(xlabel='Outdoor task mean seconds',title='Nested scopes, NOT additive; failures kept');axes[1,0].set_xlim(0,max(means)*1.22)
    axes[1,1].axis('off')
    lines=[f"Native geometry: {native_performance['frames']} frames / {native_performance['elapsed_s']:.2f} s = {native_performance['fps']:.2f} FPS (geometry only)",
           f"Full indoor pipeline: {resources['indoor']['completed_frames']} frames / {resources['indoor']['elapsed_s']:.1f} s = {resources['indoor']['end_to_end_fps']:.3f} FPS",
           f"Full outdoor frame processing: {resources['outdoor']['completed_frames']} frames / {resources['outdoor']['frame_processing_sum_s']:.1f} s (no pose recovery)",
           f"Full offline retrieval workflow: {benchmark['original_outdoor_workflow_s']:.2f} s / eight outdoor texts incl. load and witness export",
           f"Planning worker peak RSS: {prior['totals']['peak_worker_rss_bytes']/2**30:.3f} GiB; Torch allocation: {prior['totals']['peak_worker_torch_allocated_bytes']/2**20:.2f} MiB",
           'No semantic, instance or pose GT for this capture. No IoU/AP/ATE or claimed physical success.',
           'End-to-end system is NOT real-time. GPU allocation is NOT full-card VRAM; worker RSS is NOT concurrent whole-system peak.']
    axes[1,1].text(0,.98,'\n\n'.join(textwrap.fill(x,64) for x in lines),va='top',fontsize=10)
    fig.suptitle('Real-capture resource audit: honest map, retrieval and planning scopes',fontsize=18,fontweight='bold');fig.tight_layout(rect=(0,.04,1,.94))
    footer(fig,'All bytes from current files and SHA-256 inventory. No hypothetical minimal deployment size; journals and redundant cached states shown separately. No GPU mapping rerun.')
    save(fig,'03_resources_and_timing')
    # Detailed latency plot keeps long failures and the indoor control visible.
    fig,axes=plt.subplots(2,1,figsize=(16,10));labels=[LABELS[r['query_id']]+' / '+('view' if r['arrival_policy']=='observed_viewpoint' else 'approach') for r in rows]
    for ax,key,title in zip(axes,['path_length_m','all_attempts_s'],['Accepted full path length [m]', 'Total planning task seconds, including failed candidates / timeouts']):
        ax.bar(np.arange(len(rows)),[r.get(key,np.nan) for r in rows],color=[PALETTE[list(queries).index(r['query_id'])] for r in rows]);ax.set_xticks(np.arange(len(rows)));ax.set_xticklabels(labels,rotation=40,ha='right',fontsize=8);ax.set_title(title,loc='left');ax.grid(axis='y',alpha=.15)
    fig.tight_layout();save(fig,'04_all_navigation_metrics')
    pdf.close()
    interactive(out,field,scalar,norm,queries,curves,cloud,colors,free)
    metrics=dict(schema='go2w_paper_atlas_v1',navigation_unchanged=True,geometry_unchanged=True,
                 previous_navigation_metrics_sha256=sha256(previous/'metrics.json'),
                 navigation=prior,storage=inventory,mapping_resources=resources,native_geometry_performance=native_performance,
                 query_benchmark=benchmark,outdoor_planning_time_s=times,
                 query_color=dict(formula='sum(valid responsibility * object cosine) / sum(valid responsibility)',
                                  range=[float(norm.vmin),float(norm.vmax)],clipped_percentiles=[2,98],unknown_color='gray',
                                  probability=False,free_has_language=False,source=str(field_path),source_sha256=sha256(field_path),
                                  feature_vectors_copied_to_gaussians=False),
                 display=dict(rgb_source=str(surface_path),rgb_source_sha256=sha256(surface_path),nearest_surface_max_distance_m=.18,
                              geometry_ellipsoid_pool=len(geometry_ids),total_occupied=len(occupied['means']),rgb_matched_display_components=int(rgb_known.sum()),
                              free_sigma=3,occupied_sigma=2,global_cutaway_z_m=1.8,all_local_views_full_height=True,
                              map_display_transform='rigid +90deg about world z: (x,y)->(-y,x), z unchanged'),
                 reused_validation=reused,validated_primary_paths=proof_reuse,panels=panels,rgb_redaction=public.receipts,
                 source_sha256=source,scope='Single real capture; display and readout timing audit, not new mapping or navigation experiments.')
    initial=work/'readout-benchmark-initial-scope/results.json'
    if initial.exists():
        diagnostic=json.loads(initial.read_text())
        metrics['initial_timing_diagnostic']=dict(path=str(initial),sha256=sha256(initial),per_domain=diagnostic['per_domain'],
            note='Earlier timing also kept, not used as primary: input file hashes were not captured. '
                 'Indoor CPU ranking differs appreciably across sessions; shared-server timings are not guaranteed isolated benchmarks.')
    atomic_json(out/'metrics.json',metrics);atomic_json(out/'storage_inventory.json',inventory)
    atomic_json(out/'query_benchmark.json',benchmark);atomic_json(out/'mapping_and_planning_metrics.json',dict(mapping=resources,native_geometry=native_performance,planning=times))
    shutil.copy2(previous/'task_metrics.csv',out/'task_metrics.csv')
    write_readme(out,metrics,images)
    atomic_json(out/'publication_manifest.json',dict(source_sha256=source,images=images,pages=len(images),
                generator_inputs_sha256={str(Path(__file__)):source,str(Path(__file__).with_name('paper_metrics.py')):sha256(Path(__file__).with_name('paper_metrics.py'))},
                input_sha256=dict(previous_metrics=sha256(previous/'metrics.json'),retrieval=sha256(retrieval_path),config=sha256(root/'config.resolved.json')),
                generated_from_real_sensor_data=True,physical_execution=False,all_frozen_queries_shown=True,
                public_rgb_policy='PublicRGB CPU YOLO person blur before crop/overlay; automatic detection not guaranteed exhaustive'))
    if source != sha256(__file__): raise RuntimeError('Source changed while rendering')
    shutil.copytree(out,publish)
    print(json.dumps(dict(publish=str(publish),figures=len(images),storage_bytes=inventory['current_planning_query_input_bytes'],navigation_unchanged=True)),flush=True)


def interactive(out,field,scalar,norm,queries,curves,cloud,colors,free):
    import plotly.graph_objects as go
    fig=go.Figure();ids=sample_ids(len(cloud),35000);rgb=['rgb('+','.join(map(str,(c*255).astype(int)))+')' for c in colors[ids]]
    fig.add_trace(go.Scatter3d(x=cloud[ids,0],y=cloud[ids,1],z=cloud[ids,2],mode='markers',marker=dict(color=rgb,size=1,opacity=.28),name='Actual RGB-D surface'))
    available=np.isfinite(next(iter(scalar.values())));ids=np.flatnonzero(available);ids=ids[sample_ids(len(ids),650)]
    vertices=[];faces=[]
    for i in ids:
        v,f=ellipsoid_vertices(field['means'][i],field['covariance'][i]);faces.extend((f+len(vertices)).tolist());vertices.extend(v.tolist())
    v=np.asarray(vertices);f=np.asarray(faces);first=next(iter(scalar));count=len(unit_mesh()[0])
    def intensity(qid): return np.repeat(scalar[qid][ids],count).tolist()
    fig.add_trace(go.Mesh3d(x=v[:,0],y=v[:,1],z=v[:,2],i=f[:,0],j=f[:,1],k=f[:,2],intensity=intensity(first),
                           colorscale='Magma',cmin=norm.vmin,cmax=norm.vmax,opacity=.7,name='Query-semantic occupied ellipsoids (display subset)',
                           colorbar=dict(title='mixture cosine'),hoverinfo='skip'))
    # Free geometry is a separate geometry-only toggle, never class-colored.
    p=[];theta=np.linspace(0,2*np.pi,25)
    for i in sample_ids(len(free['means']),250):
        val,V=np.linalg.eigh(free['covariances'][i]);A=V@np.diag(3*np.sqrt(val))
        for a,b in [(0,1),(0,2),(1,2)]:
            unit=np.zeros((3,len(theta)));unit[a]=np.cos(theta);unit[b]=np.sin(theta);line=(A@unit).T+free['means'][i];p.extend(line.tolist());p.append([None,None,None])
    fig.add_trace(go.Scatter3d(x=[v[0] for v in p],y=[v[1] for v in p],z=[v[2] for v in p],mode='lines',line=dict(color='#298ab0',width=1),opacity=.2,name='Native free 3-sigma, no semantics',visible='legendonly'))
    route_ids=[]
    for (qid,policy),xyz in curves.items():
        p=xyz[sample_ids(len(xyz),1200)];fig.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='lines',line=dict(color=PALETTE[list(queries).index(qid)],width=5,dash='solid' if policy=='object_approach' else 'dash'),name=LABELS[qid]+' / '+policy));route_ids.append(qid)
    buttons=[]
    lookup={}
    for qid in scalar:
        buttons.append(dict(label=LABELS[qid],method='skip',args=[]))
        lookup[LABELS[qid]]=dict(intensity=intensity(qid),route_visibility=[q==qid for q in route_ids],
                                title='Query: '+queries[qid]['text']+' | model cosine, NOT semantic GT')
    fig.update_layout(title='Colored occupied ellipsoids + actual RGB-D scene; free Gaussians remain semantic-free',height=1000,
                      updatemenus=[dict(buttons=buttons,x=0,y=1.08)],scene=dict(aspectmode='data',zaxis_title='world z up [m]',xaxis_title='world x [m]',yaxis_title='world y [m]',camera=dict(up=dict(x=0,y=0,z=1))),margin=dict(l=0,r=0,b=0,t=120))
    # Update only the Mesh3d intensity; never send an unsupported intensity
    # attribute to Scatter3d. Keep semantic color and route selection in sync.
    post="""const plot=document.getElementById('{plot_id}');
const queryData=QUERY_DATA;
const routeIndices=ROUTE_INDICES;
function selectQuery(label){const q=queryData[label];
  Plotly.restyle(plot,{intensity:[q.intensity]},[1]);
  Plotly.restyle(plot,{visible:q.route_visibility},routeIndices);
  Plotly.relayout(plot,{'title.text':q.title});}
plot.on('plotly_buttonclicked',e=>selectQuery(e.button.label));
selectQuery(FIRST_LABEL);
""".replace('QUERY_DATA',json.dumps(lookup)).replace('ROUTE_INDICES',json.dumps(list(range(3,3+len(route_ids))))).replace('FIRST_LABEL',json.dumps(LABELS[first]))
    fig.write_html(str(out/'semantic_interactive.html'),include_plotlyjs=True,full_html=True,post_script=post)


def write_readme(out,metrics,images):
    inv=metrics['storage'];b=inv['group_bytes'];bench=metrics['query_benchmark'];times=metrics['outdoor_planning_time_s'];nav=metrics['navigation']['totals']
    lines=['# 真实场景：彩色语义椭球、多尺度检索与资源指标','',
           '[论文风格PDF](real_capture_paper_atlas.pdf) · [交互语义椭球](semantic_interactive.html) · [全部图库](index.html) · [完整指标JSON](metrics.json) · [逐任务CSV](task_metrics.csv)',
           '',f'{len(images)}页PDF及同名高清图。所有9个冻结查询、top-3候选均保留，不按效果筛选。导航与几何不重跑、不改指标。',
           '', '## 先看哪些图','',
           '- `01_paper_overview_linked_targets.png`：原场景、完整路线、真实目标RGB与相连放大窗。',
           '- `02_rgb_and_query_semantic_map.png`：原始RGB-D、RGB着色的原生occupied椭球、八文本展示词表的语义证据。',
           '- `target_*.png`：每目标六联图，真实RGB→椭球投影放大→RGB椭球→全路线→语义彩色椭球→指标。',
           '- `top3_*.png`：全部排名候选，含不确定结果，不把视觉近景当作GT。',
           '- `03_resources_and_timing.png`、`04_all_navigation_metrics.png`：分清存储、检索和全部规划尝试时间。',
           '', '## 地图及配套文件大小','',
           '| 范围 | 实际字节 | 十进制MB / 二进制MiB |','|---|---:|---|']
    entries=[('完整独立原生occupied/free几何',b['native_geometry']),('室内实际检索读出输入（含最终选帧特征文件）',b['indoor_query_inputs']),
             ('室外实际检索读出输入',b['outdoor_query_inputs']),('原生几何＋室内外检索输入',inv['geometry_plus_query_readout_bytes']),
             ('当前派生碰撞NPZ（替代原生几何用于规划）',b['collision_export']),('地面支持＋坡面',b['terrain']),('位姿＋profile元数据',b['profile_and_pose']),
             ('当前规划/检索输入合计',inv['current_planning_query_input_bytes']),('含原生源图备份的上述文件联合',inv['archive_plus_current_input_bytes']),
             ('已保存建图目录（另列，含大观测状态/其他导出）',inv['saved_mapping_artifact_directories']['unique_serialized_bytes'])]
    for name,value in entries:lines.append(f'| {name} | {value:,} | {format_bytes(value)} |')
    lines+=['','范围不能相加重复计算。97MB级合计不是最小可部署包，而是当前实际文件输入；不含原始RGB-D、模型权重、代码、日志和显示点云。也不是可续建完整mapper；室内运行仍保留TSDF身份层，历史观测状态单独列出。`storage_inventory.json`逐文件给路径、SHA及去重结果。',
            '', '## 检索计时','', '| 域 | 对象数/可用数 | 文本ms mean/P95 | 排序ms mean/P95 | 合计ms mean/P95 |','|---|---|---:|---:|---:|']
    for domain,r in bench['per_domain'].items():
        d=bench['domains'][domain];fmt=lambda key:f"{r[key]['mean']*1000:.2f}/{r[key]['p95']*1000:.2f}"
        lines.append(f"| {domain} | {d['objects']}/{d['eligible']} | {fmt('text_s')} | {fmt('rank_s')} | {fmt('total_s')} |")
    lines+=['',f"GPU {bench['gpu']}显式单卡，seeds 0/1/2 × 每文本3次，共室外72、室内9次。文本编码器常驻，含官方模板（室外80个）、tokenize、GPU同步与D2H和未改动CPU `rank_objects`；不含模型/对象表加载、支持可用性重建、证据RGB-D视图扫描或几何导出。",'',
            f"历史完整室外8查询流程为 {bench['original_outdoor_workflow_s']:.2f}s，包括模型初始化与多视角证据导出，不能称作单次检索时延。新基准排名及cosine逐条核对历史top3，不改变查询结果。",'',
            '## 真实场景建图与规划','', '| 阶段 | 完整记录 | 范围 |','|---|---|---|']
    geo=metrics['native_geometry_performance'];indoor=metrics['mapping_resources']['indoor'];outdoor=metrics['mapping_resources']['outdoor']
    lines+= [f"| 独立原生几何 | {geo['frames']}帧 / {geo['elapsed_s']:.2f}s / {geo['fps']:.2f} FPS | 不含位姿恢复、掩膜、语义 |",
             f"| 完整室内流程 | {indoor['completed_frames']}帧 / {indoor['elapsed_s']:.2f}s / {indoor['end_to_end_fps']:.3f} FPS | 室内TSDF身份＋视觉/语义；历史运行 |",
             f"| 完整室外处理 | {outdoor['completed_frames']}帧 / {outdoor['frame_processing_sum_s']:.2f}s | 帧处理求和，不含位姿恢复 |",
             f"| 室外任务几何到达 | {nav['outdoor_geometric_success']}/{nav['outdoor_tasks']}；rank1 {nav['outdoor_rank1_geometric_success']}/{nav['outdoor_tasks']} | 含3项rank2回退，非语义/实机成功率 |",'',
             '| 规划范围（室外16项） | mean s | P50 s | P95 s |','|---|---:|---:|---:|']
    for key,t in times.items():lines.append(f"| {key} | {t['mean']:.3f} | {t['p50']:.3f} | {t['p95']:.3f} |")
    lines+=['','第一份缺少bank文件SHA的计时诊断也保留在JSON的 `initial_timing_diagnostic`：其室内CPU排序约32.7ms，补齐SHA后的主记录约3.76ms。共享服务器不同会话有明显波动，不能据此宣称本轮算法提速或独占硬件性能。',
            '', '`all_attempts_s`包含失败/超时；其余分项来自最后成功尝试，且solver嵌套于optimizer，不能相加成为新总时间。两分片setup另约15s/worker，不含在任务时间。缓存优化重放时间不能代替完整搜索。',
            '',f"规划worker peak RSS {nav['peak_worker_rss_bytes']/2**30:.3f}GiB，Torch allocated {nav['peak_worker_torch_allocated_bytes']/2**20:.2f}MiB；不是同时全系统RSS或整卡VRAM。首次全局规划仍分钟级，不能宣称整个系统实时。",'',
            '## 彩色椭球如何得到','',
            '1. RGB色：从真实RGB-D表面找0.18m内最近颜色，仅绘图使用，找不到就灰色；不是给native GMMap新增外观参数。',
            '2. 语义色：对象特征与查询取cosine，再按已有稀疏对象responsibility在occupied父高斯上加权，仅生成标量热图。模型向量仍只在对象表，无高维语言复制。',
            '3. free高斯只用蓝色几何线框，无类别/语言。语义分支与独立纯几何分支分别标明，不用最近邻把语义伪装成纯几何原生属性。',
            '4. 颜色条是cosine，不是概率；八文本winner图仅是展示词表，不是完整语义分类或GT。语义热图统一2–98%截断显示范围，JSON保留范围。',
            '5. RGB框来自有限2σ椭球投影，不是分割mask，也没有凭空补全目标。放大图只裁剪真实像素；人体在裁剪前自动模糊。',
            '', '## 限制与来源','',
            '- 没有语义/实例/位姿真值，不报告IoU/AP/ATE或把数值终点残差解释为物理精度。只有单场景，不伪造scene bootstrap CI。',
            '- 亭柱检索主要落亭顶；晾晒衣物未确认。top3全部展示，不确定结果同样保留。',
            '- 仍使用之前382组件可撤回碰撞overlay及217个分层坡面；原始native几何不变。0.13m球不等于经验证整狗身体，未执行实机控制。',
            '- 借鉴[ConceptGraphs官方可视化](https://github.com/concept-graphs/concept-graphs)的实例色/CLIP查询色分离及[OpenScene](https://github.com/pengsongyou/openscene)的交互文本热图；未复现其模型、未把其结果写为本次对比。',
            '- 原始结果：`/runs/go2w_ramp_outdoor_20261109`；本次只增加读出计时与报告：`/runs/go2w_paper_atlas_20261109`。',
            '- 原有轨迹证书按配置、源文件、位姿和每条曲线SHA复用，不把重绘当新导航实验。完整失败记录仍在原报告及本JSON的navigation字段。','',
            '## 复现','', '```bash',
            'PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python scripts/benchmark-go2w-readout.py --gpu 7 --output /runs/NEW/readout-benchmark',
            "CUDA_VISIBLE_DEVICES='' PYTHONPATH=src python scripts/report-go2w-paper-atlas.py --work /runs/NEW --publish-dir /runs/NEW_PUBLIC",'```']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    # Real navigation tasks unchanged, expose a single easily consumed table.
    cards=''.join('<section><h2>'+html.escape(n.replace('.png','').replace('_',' '))+'</h2><a href="'+n+'"><img loading="lazy" src="'+n+'"></a></section>' for n in images)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Real capture: ellipsoid retrieval and navigation atlas</title><style>body{margin:0;background:#eef1f5;color:#17283a;font:16px system-ui}main{max-width:1550px;margin:auto;padding:24px}section{background:white;margin:24px 0;padding:20px;border-radius:12px;box-shadow:0 4px 20px #193a5010}img{width:100%}a{color:#226d95}nav{position:sticky;top:0;background:#fff;padding:15px;z-index:10}</style><main><h1>Real capture: RGB → colored ellipsoid retrieval → full-route navigation</h1><p>Every frozen query, including ambiguous results. Actual sensor RGB; geometry and navigation unchanged. Not physical execution or semantic ground truth.</p><nav><a href="real_capture_paper_atlas.pdf">PDF</a> · <a href="semantic_interactive.html">Interactive semantic ellipsoids</a> · <a href="metrics.json">All metrics</a> · <a href="task_metrics.csv">Per task CSV</a> · <a href="README.md">Definitions & limits</a></nav>'+cards+'</main>')
