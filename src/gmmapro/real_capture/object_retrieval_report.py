"""Actual RGB/mask/native-GMMap retrieval audit, including failed text matches."""
import csv
import html
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

from .io import atomic_json,sha256
from .clear_targets import bounds,external_roi,tint_mask
from .refined_report import PublicRGB,projection,axes3,wire
from .paper_atlas import filled_ellipsoids,sample_ids,rgb_for_means
from .object_support import lift_mask
from ..outdoor.proposals import load_proposal_frame

NAMES=dict(blue_door='Blue door',parked_car='White parked car',courtyard_bench='Courtyard bench',
    shared_bicycle='Yellow-green shared bicycle',shared_scooter='Yellow-green shared electric scooter',trash_bin='Trash bin',laundry='Laundry',
    outdoor_stairs='Outdoor stairs / entrance',indoor_stairs='Indoor staircase')
REVIEWS=dict(blue_door='Door visible; indoor mask is a spatial match, not proven final-ID lineage.',
    parked_car='Whole-body region rather than the original door fragment; unseen surfaces are NOT completed.',
    courtyard_bench='Bench visible. Native geometric support remains incomplete on this thin structure.',
    shared_bicycle='Small/distant bicycle candidate. The requested color and whole-object identity need visual confirmation.',
    shared_scooter='Explicit electric-scooter query added after RGB inventory; original bicycle query is retained separately.',
    trash_bin='Roadside green containers visible but small. Automatic person blur can hide a nearby distractor.',
    laundry='NEGATIVE: top1 is a scooter rain cover, not verified clothes hanging to dry.',
    outdoor_stairs='Stairs visible in the RGB context, but top1 mask primarily localizes the entrance, NOT the stair treads.',
    indoor_stairs='Staircase visibly localized. No semantic or geometric GT is available.')


def read(path):return json.loads(Path(path).read_text())


def mask_image(obs,domain):
    if sha256(obs['mask_path'])!=obs['mask_sha256'] or sha256(obs['frame']['rgb'])!=obs['rgb_sha256']:
        raise ValueError('Changed cached RGB/mask witness')
    if domain=='outdoor':
        frame=load_proposal_frame(obs['mask_path'])
        return np.any(frame.masks[np.asarray(obs['mask_entities'])-1],axis=0)
    return cv2.imread(obs['mask_path'],cv2.IMREAD_UNCHANGED)==obs['mask_entities'][0]


def frame_rows(geometry,frame_id):
    """Only actual support evidence of this SAME frame, never arbitrary nearby Gaussians."""
    offsets=geometry['view_indptr'];views=geometry['view_frame_ids']
    return np.asarray([i for i in range(len(offsets)-1) if int(frame_id) in views[offsets[i]:offsets[i+1]]],int)


def generate(work,publish,render_dirname='report'):
    work,publish=Path(work),Path(publish)
    if publish.exists():raise FileExistsError(publish)
    ranking=read(work/'ranking.json');audit=read(work/'support_audit.json');cfg=read(work/'config.resolved.json');hierarchy=read(work/'hierarchy.json')
    for p,digest in {**audit['input_sha256'],**ranking['input_sha256']}.items():
        if sha256(p)!=digest:raise ValueError('Frozen source changed: '+p)
    objects={(r['domain'],r['object_id']):r for r in audit['objects']}
    manifest=read(Path(cfg['root'])/'task-map/manifest.json');profile=read(manifest['profiles'])
    nav=read('reports/latest/real_capture_native_ramp_20261109/metrics.json')['aggregate']
    if len(ranking['queries'])!=len(cfg['queries']) or len(ranking['rows'])!=len(cfg['queries'])*9:raise ValueError('Incomplete query cohort')
    geometry={}
    for key,record in objects.items():
        if sha256(record['support'])!=record['support_sha256']:raise ValueError('Support changed')
        with np.load(record['support']) as z:geometry[key]={k:z[k].copy() for k in z.files}
        if len(geometry[key]['means'])!=record['native_observed_components']:raise ValueError('Wrong component count')
    if Path(render_dirname).name!=render_dirname:raise ValueError('Report draft must be a single child directory')
    out=work/render_dirname;out.mkdir(exist_ok=False);public=PublicRGB();images=[];layouts=[];pdf=PdfPages(out/'whole_object_retrieval_audit.pdf')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'figure.facecolor':'white'})
    def save(fig,name):
        fig.savefig(out/(name+'.png'),dpi=175);pdf.savefig(fig);plt.close(fig);images.append(name+'.png')
    def footer(fig,text):fig.text(.03,.018,text,va='bottom',fontsize=8,color='#536478')
    def photo(ax,im,title):ax.imshow(im,interpolation='nearest');ax.axis('off');ax.set_title(title,loc='left',fontsize=10,pad=8)
    def native_projection(image,record,frame):
        g=geometry[(record['domain'],record['object_id'])];rows=frame_rows(g,frame['frame_id'])
        over=projection(image.copy(),g['means'][rows],g['covariances'][rows],np.asarray(frame['world_from_camera']),
            np.asarray(profile['profiles'][record['domain']]['intrinsics']),maximum=400)
        return cv2.addWeighted(image,.65,over,.35,0),len(rows)

    # First page directly answers the user's one-ellipsoid criticism at fixed frame 121.
    car=objects[('outdoor',128)];part=objects[('outdoor',139)]
    view=next(r for r in car['observations'] if r['frame']['frame_id']==121)
    part_view=next(r for r in part['observations'] if r['frame']['frame_id']==121)
    image=public(view['frame']['rgb']);cmask=mask_image(view,'outdoor');pmask=mask_image(part_view,'outdoor')
    box=external_roi(bounds(cmask),image.shape,panel_width_ratio=1.);x0,y0,x1,y1=box
    fig,axes=plt.subplots(2,3,figsize=(17,10))
    photo(axes[0,0],image,'Same real RGB: source '+str(view['frame']['source_frame_id']))
    photo(axes[0,1],tint_mask(image,pmask,[60,110,210])[y0:y1,x0:x1],'Old raw top1 ID 139: a door/part mask')
    photo(axes[0,2],tint_mask(image,cmask,[30,160,115])[y0:y1,x0:x1],'Containing region ID 128: own cosine 0.3943')
    old=np.load(work/'native_support/outdoor-139-old-sparse.npz');over=projection(image.copy(),old['means'],old['covariances'],np.asarray(view['frame']['world_from_camera']),np.asarray(profile['profiles']['outdoor']['intrinsics']))
    photo(axes[1,0],over[y0:y1,x0:x1],'Old publication: only 1 committed support')
    over,nvisible=native_projection(image,car,view['frame'])
    photo(axes[1,1],over[y0:y1,x0:x1],f'Existing native support: {nvisible} in this view\n{car["native_observed_components"]} total across {car["frames"]} mask observations')
    axes[1,2].axis('off');relation=next((r for r in hierarchy['relations'] if r['child']==139 and r['parent']==128),None)
    explain=['NOT one Gaussian for a whole car.',
      '139 is a part; the original whole-object\ntext ranking preferred it by only 0.002.',
      f"Old sparse supports: part {part['old_committed_components']}, larger region {car['old_committed_components']}.",
      f"Full native mask-support readout: {car['native_observed_components']} existing occupied IDs.",
      'No ellipsoid splitting/refitting, no new\ngeometry or permanent identity merging.',
      f"Larger-mask relation: {relation['comparable_frames']}/{relation['coobservations']} comparable co-views." if relation else 'Containing-region relation not accepted.',
      f"Native geometric 2/3 sigma support of\nvalid depth samples: {car['covered_2sigma']/car['valid_depth_samples']:.1%} / {car['covered_3sigma']/car['valid_depth_samples']:.1%}.",
      'This is NOT object IoU, complete shape,\nor a new online reconstruction result.']
    axes[1,2].text(.01,.98,'\n\n'.join(explain),va='top',fontsize=11)
    fig.suptitle('Why the previous car had one ellipsoid: part ranking + sparse identity readout',fontsize=18,weight='bold')
    fig.subplots_adjust(left=.025,right=.98,top=.91,bottom=.11,wspace=.16,hspace=.28)
    footer(fig,'Same RGB/masks/poses. Old anchors: DOMAIN SEMANTIC field; new support: SEPARATE full native GEOMETRY branch. IDs/covariances are not interchangeable.\nObserved support is non-exclusive: this is NOT same-map recovery of 133 hidden labels, complete shape, or a solved online identity benchmark.')
    save(fig,'00_car_part_vs_whole_audit')

    # New target categories replace tree/planter. Keep all eight, including failures.
    fig,axes=plt.subplots(3,3,figsize=(17,12));byq={q['id']:q for q in ranking['queries']}
    ordered=[byq[q['id']] for q in cfg['queries']]
    for ax,q in zip(axes.flat,ordered):
        record=objects[(q['domain'],q['selected_id'])];obs=record['observations'][0]
        photo(ax,public(obs['frame']['rgb']),f"{NAMES[q['id']]}\nID {q['selected_id']} / cosine {q['selected_cosine']:.3f}")
        if q['id'] in ['laundry','outdoor_stairs']:ax.set_title(ax.get_title()+'\nNEGATIVE / localization incomplete',color='#a52f43',fontsize=9)
    fig.suptitle('Expanded frozen text queries — actual RGB, including wrong/partial matches',fontsize=18,weight='bold')
    fig.subplots_adjust(left=.025,right=.98,bottom=.08,top=.89,wspace=.1,hspace=.27)
    footer(fig,'No tree/planter hero examples. Electric scooter and bicycle are separate frozen queries. Indoor stairs localized; laundry top1 is a rain cover. No GT accuracy claim.')
    save(fig,'01_expanded_rgb_targets')

    colors=['#187e95','#416fb7','#ca6b42','#b19a20','#65803e','#9d5486','#896049','#457d65']
    for serial,q in enumerate(ordered,2):
        record=objects[(q['domain'],q['selected_id'])];obs=record['observations'][0];frame=obs['frame']
        mask=mask_image(obs,q['domain']);image=public(frame['rgb']);color=colors[(serial-2)%len(colors)]
        fig=plt.figure(figsize=(16,10));gs=fig.add_gridspec(2,4,width_ratios=[1.3,1.3,1,1],height_ratios=[1.5,1],
            left=.04,right=.98,top=.88,bottom=.12,wspace=.30,hspace=.35)
        ax=fig.add_subplot(gs[0,:2]);photo(ax,image,f"(a) Full RGB | source {frame['source_frame_id']} | {frame['elapsed_s']:.1f}s")
        zoom=fig.add_subplot(gs[0,2]);ma=fig.add_subplot(gs[0,3]);fig.canvas.draw()
        ratio=zoom.get_window_extent().width/ax.get_window_extent().width
        box=external_roi(bounds(mask),image.shape,panel_width_ratio=ratio);x0,y0,x1,y1=box
        photo(zoom,image[y0:y1,x0:x1],'(b) External RGB detail')
        tinted=tint_mask(image,mask,np.asarray(to_rgb(color))*255)
        photo(ma,tinted[y0:y1,x0:x1],'(c) Actual cached 2D region')
        contours,_=cv2.findContours(mask[y0:y1,x0:x1].astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            line=contour[:,0]
            if len(line)>2:ma.plot(*np.vstack([line,line[0]]).T,c=color,lw=1)
        ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,ec=color,lw=1.1,fill=False));fig.canvas.draw()
        magnification=zoom.get_window_extent().width/(x1-x0)/(ax.get_window_extent().width/640.)
        if magnification>2+1e-6 or ax.get_position().overlaps(zoom.get_position()) or ax.get_position().overlaps(ma.get_position()):raise ValueError('Crop overlaps / excess magnification')
        zoom.set_title(f'(b) RGB detail | {magnification:.2f}x',loc='left',fontsize=9)
        ma.set_title(f'(c) Cached mask | {magnification:.2f}x',loc='left',fontsize=9)
        layouts.append(dict(query_id=q['id'],roi=box,magnification=magnification,original_covered=False))
        projected=fig.add_subplot(gs[1,2]);over,nvisible=native_projection(image,record,frame)
        photo(projected,over[y0:y1,x0:x1],f'(f) Native occupied 2-sigma wires\n{nvisible} same-view supports; not a 2D mask')
        depth=cv2.imread(frame['depth'],-1)*.001
        points,rc=lift_mask(mask,depth,np.asarray(frame['world_from_camera']),np.asarray(profile['profiles'][q['domain']]['intrinsics']),maximum_points=12000)
        appearance=image[rc[:,0],rc[:,1]]/255.
        lower=np.percentile(points,2,axis=0)-.3;upper=np.percentile(points,98,axis=0)+.3
        pa=fig.add_subplot(gs[1,0],projection='3d');ga=fig.add_subplot(gs[1,1],projection='3d')
        pa.scatter(*points.T,c=appearance,s=1,alpha=.5,rasterized=True)
        gg=geometry[(q['domain'],q['selected_id'])];ii=frame_rows(gg,frame['frame_id'])
        ga.scatter(*points.T,c=appearance,s=.6,alpha=.12,rasterized=True)
        vis=ii[np.all((gg['means'][ii]>=lower)&(gg['means'][ii]<=upper),axis=1)]
        rgb,_=rgb_for_means(gg['means'][vis],points,appearance)
        filled_ellipsoids(ga,gg['means'][vis],gg['covariances'][vis],rgb,maximum=900,alpha=.7)
        wire(ga,gg['means'][vis],gg['covariances'][vis],color=color,sigma=2,maximum=900,alpha=.55)
        for a3 in [pa,ga]:axes3(a3,lower,upper,elev=26,azim=-60);a3.tick_params(labelsize=6,pad=0)
        pa.set_title('(d) Actual masked RGB-D pixels',fontsize=9)
        ga.set_title(f'(e) Existing native Gaussians\n{len(vis)} displayed; {len(gg["means"])} across views',fontsize=9)
        ta=fig.add_subplot(gs[1,3]);ta.axis('off');t=ranking['per_query'][q['id']]
        info=[f"Raw / selected IDs: {q['raw_top1_id']} / {q['selected_id']}",f"Own cosine: {q['selected_cosine']:.3f}",
            f"Old sparse anchors: {record['old_committed_components']}",f"Native support: {record['native_observed_components']}",
            f"RGB-D observations: {record['frames']}",f"Valid samples: {record['valid_depth_samples']:,}",
            f"Geometric support 2/3 sigma:\n{record['covered_2sigma']/record['valid_depth_samples']:.1%} / {record['covered_3sigma']/record['valid_depth_samples']:.1%}",
            f"Warm retrieval mean/P95:\n{t['mean']*1000:.2f} / {t['p95']*1000:.2f} ms",
            f"Cold support readout: {record['elapsed_s']:.2f}s",'No new planning trial for this target.']
        ta.text(0,1,'\n\n'.join(info),va='top',fontsize=8.5)
        negative=q['id'] in ['laundry','outdoor_stairs']
        fig.suptitle(('NEGATIVE / partial localization: ' if negative else '')+NAMES[q['id']]+f" | raw {q['raw_top1_id']} -> selected {q['selected_id']}",
            fontsize=16,weight='bold',y=.98,color='#a52f43' if negative else '#142c3f')
        fig.text(.04,.92,q['text']+' | '+obs['link'],fontsize=10,color='#34576b')
        footer(fig,REVIEWS[q['id']]+'\nObserved support is non-exclusive and snapshot-specific; free has no language/instance evidence. No new fitting or complete-shape claim.\n3D display uses a 2–98% ROI for legibility; inputs are retained. Native support/cold readout time is separate from warm text ranking.')
        save(fig,f'{serial:02d}_query_{q["id"]}')

    # Show top THREE separately, not just the nicer-looking selected candidate.
    for qid in ['shared_bicycle','shared_scooter','trash_bin','laundry','outdoor_stairs']:
        q=byq[qid];fig,axes=plt.subplots(2,3,figsize=(17,10))
        for col,candidate in enumerate(q['raw_top10'][:3]):
            rec=objects[(q['domain'],candidate['object_id'])];obs=rec['observations'][0]
            image=public(obs['frame']['rgb']);mask=mask_image(obs,q['domain']);box=external_roi(bounds(mask),image.shape,panel_width_ratio=1.)
            x0,y0,x1,y1=box;photo(axes[0,col],image,f"Raw rank {col+1}: ID {candidate['object_id']} / {candidate['cosine']:.3f}")
            over=tint_mask(image,mask,[40,160,130]);photo(axes[1,col],over[y0:y1,x0:x1],f"Actual region | {rec['old_committed_components']} old anchors / {rec['native_observed_components']} native supports")
        fig.suptitle(q['text']+' — all raw top-3 witnesses',fontsize=17,weight='bold')
        fig.subplots_adjust(left=.03,right=.98,top=.91,bottom=.1,hspace=.25,wspace=.1)
        footer(fig,REVIEWS[qid]+'\nSame frozen words and ranking; no GT selection or fabricated segmentation. This page does NOT convert top-3 context into top-1 accuracy.')
        save(fig,'top3_'+qid)

    fig,ax=plt.subplots(figsize=(17,9));ax.axis('off');table_rows=[];csv_rows=[]
    for q in ordered:
        r=objects[(q['domain'],q['selected_id'])];t=ranking['per_query'][q['id']];n=r['valid_depth_samples']
        table_rows.append([q['id'],f"{q['raw_top1_id']} -> {q['selected_id']}",r['old_committed_components'],r['native_observed_components'],r['frames'],
            f"{100*r['covered_2sigma']/n:.1f}/{100*r['covered_3sigma']/n:.1f}",f"{t['mean']*1000:.2f}/{t['p95']*1000:.2f}"])
        csv_rows.append(dict(query_id=q['id'],text=q['text'],domain=q['domain'],raw_top1_id=q['raw_top1_id'],selected_id=q['selected_id'],
            own_cosine=q['selected_cosine'],old_sparse_components=r['old_committed_components'],native_support_components=r['native_observed_components'],
            observed_frames=r['frames'],covered_2sigma_fraction=r['covered_2sigma']/n,covered_3sigma_fraction=r['covered_3sigma']/n,
            warm_query_mean_ms=t['mean']*1000,warm_query_p95_ms=t['p95']*1000,support_readout_s=r['elapsed_s'],review=REVIEWS[q['id']]))
    table=ax.table(cellText=table_rows,colLabels=['Query','Raw -> selected ID','Old sparse','Native support','Frames','2/3 sigma %','Warm mean/P95 ms'],
                   colWidths=[.18,.18,.10,.13,.08,.15,.18],cellLoc='center',bbox=[0,.27,1,.6]);table.auto_set_font_size(False);table.set_fontsize(10)
    ax.text(0,.18,f"Original complete saved map: 81,297,705 bytes (unchanged). Hierarchy cache build: {hierarchy['elapsed_s']:.2f} s.\n"
        f"Native observed-support NPZs: {sum(p.stat().st_size for p in (work/'native_support').glob('*.npz')):,} bytes (diagnostic caches, not a new standard-map claim).\n"
        f"Previous fixed-endpoint planning only: mean/P95 {nav['outdoor_query_s']['mean']:.2f}/{nav['outdoor_query_s']['p95']:.2f} s, preprocessing {nav['setup_s']:.2f} s. NOT rerun for new targets.",fontsize=11)
    fig.suptitle('Complete query audit — geometric sample coverage is NOT semantic IoU',fontsize=18,weight='bold')
    footer(fig,'Warm timing includes resident text encoding + full ranking + hierarchy decision. Geometry/mask scans, model initialization and cold support reconstruction are explicitly separate.\nNo new scene benchmark, confidence interval, semantic GT accuracy or physical navigation success is claimed.')
    fig.subplots_adjust(left=.025,right=.975);save(fig,'10_complete_query_metrics');pdf.close()
    with (out/'query_metrics.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(csv_rows[0]),lineterminator='\n');w.writeheader();w.writerows(csv_rows)
    atomic_json(out/'query_metrics.json',dict(rows=csv_rows,old_map_unchanged=True,native_geometry_sha256=audit['objects'][0]['source_native_geometry_sha256'],
        new_native_geometry_components_fitted=0,identities_merged=False,ground_truth_available=False,layouts=layouts,rgb_redaction=public.receipts,
        source_sha256=sha256(__file__),hierarchy_config=hierarchy['config'],previous_navigation_only=nav))
    for name in ['ranking.json','hierarchy.json','support_audit.json','config.resolved.json']:shutil.copy2(work/name,out/name)
    lines=['# 真实采集：车门/整车纠正、完整原生支持与扩展检索','',
        '[完整PDF](whole_object_retrieval_audit.pdf) · [图库](index.html) · [逐查询指标](query_metrics.csv) · [诊断JSON](query_metrics.json)', '',
        '## 为什么旧车只有一个椭球','',
        '- 旧top1 ID139的二维mask实际是后车门/局部，cosine .3962；较大车身ID128为.3943，差仅.002。旧图把部件候选作为“白车”展示，确实不适合。',
        f"- 旧已提交的稀疏语义支持：139为{part['old_committed_components']}个、128为{car['old_committed_components']}个。这不是完整原生GMMap的全部车身几何。相同完整原生地图，用真实掩码+有效深度查已有occupied：139为{part['native_observed_components']}个、128为{car['native_observed_components']}个；没有新拟合/新增/拆分椭球。",
        '- 必须区分几何源：旧1/7来自室外语义分支field_query（200,979个occupied），新55/134来自既有完整独立几何分支（147,703个occupied）。不是同一个组件表，不是从旧field表找回133行。新支持也没有伪装成已提交独占实例；不能据此宣称在线关联准确率提高。',
        '- 新增类别无关的多帧包含关系，只有“整体”查询且父区域自己的文本相似度近似时，才选择父区域；不覆盖原track、不合并身份、不把子区域的相似度当父区域分数。原始top3/排名均保留。',
        '- 包含关系只在父区域足够可见、面积关系可比较的帧判断；至少一半共同观测必须可比较，不允许用极少方便帧挑结果。原始版本保留在v1配置/历史提交，v2独立记录。',
        '- 这些是离线冻结地图的查询/证据读出改进，不代表已修复完整在线关联，更不代表真实车辆全部未知表面被恢复。新occupied支持是非排他的，不能用134代替“车已完美分割”。free无实例/语义，高维特征仍在对象级。','',
        '## 新增查询及完整结果','',
        f'主展示不再用树干/花箱；新增楼梯（室内/室外各一条）、黄绿色共享单车/电动车、垃圾桶和晾晒衣物。{len(ordered)}条固定文本全部报告，另给5类原始top3；错误结果不删。电动车查询是RGB核查后明确追加，原bicycle查询保留，不能偷偷换词后只汇报成功。','',
        '| 查询 | raw→所选ID | 旧支持→原生观测支持 | 检索mean/P95 ms | 视觉核查 |','|---|---:|---:|---:|---|']
    for r in csv_rows:lines.append(f"| {r['text']} | {r['raw_top1_id']}→{r['selected_id']} | {r['old_sparse_components']}→{r['native_support_components']} | {r['warm_query_mean_ms']:.2f}/{r['warm_query_p95_ms']:.2f} | {r['review']} |")
    lines+=['','## 失败和限制','',
        '- 晾晒衣物top1实际是电动车雨罩，不能称为衣物检索成功。室外楼梯top1仍偏门厅定位而非踏面；室内楼梯是真正可见的完整楼梯区域。共享单车目标较远，颜色/整车身份不做无GT的准确率宣称。',
        '- 几何覆盖率统计对象mask内的有效深度采样点被现有2σ/3σoccupied支持覆盖的比例，不是mask IoU或语义准确率；车身约60.6%/83.7%，长椅仍有明显缺口。2σ绘图、3σ查询的含义分开，不通过扩大椭球假造完整形状。',
        '- 81.30 MB是原完整标准地图读出大小，未修改；本轮新增的关系/投影证据NPZ仅是离线诊断缓存，单列大小。冷读出扫描、模型加载、关系构建不计入“常驻检索ms”，但在表中单列成本。',
        '- 原7.43s规划和54/54曲线是此前固定端点结果，并未为新增目标重跑，不把旧路径套到新候选上。没有语义GT、实机执行或多场景CI；只报告真实采集定性证据。','',
        '## 复现','', '```bash',
        '# 先检查空闲GPU。输出新目录；没有权重/数据下载。',
        'PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python scripts/audit-go2w-object-retrieval.py --gpu 1 --output /runs/NEW-object-retrieval',
        "CUDA_VISIBLE_DEVICES='' PYTHONPATH=src python scripts/report-go2w-object-retrieval.py --work /runs/NEW-object-retrieval --publish-dir /runs/NEW-object-report",
        'PYTHONPATH=src pytest -q tests/test_real_capture_object_support.py','```', '',
        '原始掩码、地图、语言空间、8条文本、pose、模型SHA和全部候选均在配置/审计中记录。旧报告保留：[旧RGB图册](../real_capture_clear_targets_20261109/README.md)。']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Whole object retrieval</title><style>body{max-width:1700px;margin:24px auto;background:#f0f3f6;font-family:system-ui}img{width:100%}figure{background:white;padding:14px;border-radius:12px;margin:28px 0}</style><h1>车门/整车审计与扩展检索：原RGB、掩码、原生椭球</h1><p><a href="whole_object_retrieval_audit.pdf">PDF</a> · <a href="README.md">完整说明</a> · <a href="query_metrics.csv">全部指标</a></p><p>All queries and raw top3 retained. Rain-cover retrieval is not a successful laundry result. No geometry refitting or new navigation trial.</p>'+''.join('<figure><a href="'+n+'"><img loading="lazy" src="'+n+'"></a><figcaption>'+html.escape(n)+'</figcaption></figure>' for n in images))
    atomic_json(out/'publication_manifest.json',dict(figures=images,raw_work=str(work),renderer_sha256=sha256(__file__),
        source_hashes={str(work/n):sha256(work/n) for n in ['ranking.json','support_audit.json','hierarchy.json','config.resolved.json']},
        files={p.name:dict(bytes=p.stat().st_size,sha256=sha256(p)) for p in out.iterdir() if p.is_file()}))
    shutil.copytree(out,publish)
    print(json.dumps(dict(published=str(publish),figures=len(images),car_native_supports=car['native_observed_components'],queries=len(ordered)),indent=2))
