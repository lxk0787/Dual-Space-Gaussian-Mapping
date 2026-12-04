"""Publication figures for a frozen bench cohort; no scientific input mutation."""
import csv
import html
import json
import shutil
import textwrap
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

from .bench_report import read, fractions
from .io import atomic_json, sha256
from .clear_targets import bounds, external_roi, tint_mask
from .object_retrieval_report import mask_image, frame_rows
from .paper_atlas import (filled_ellipsoids, rgb_for_means, sample_ids,
                          background, curve_plot, mapxy)
from .refined_report import PublicRGB, projection, wire

COLORS = ['#167f9a', '#c36837', '#578c39', '#a84d8b', '#5363b5', '#af9026']
BENCH_TYPES = {'large_bench', 'bench_backrest', 'bench_part', 'mixed_part'}


def local_coordinates(points, frame):
    """Rigid camera display: right, forward/depth, up. No geometry deformation."""
    inverse = np.linalg.inv(np.asarray(frame['world_from_camera']))
    pc = points @ inverse[:3, :3].T + inverse[:3, 3]
    return pc[:, [0, 2, 1]] * [1, 1, -1]


def local_gaussians(means, covariances, frame):
    inverse = np.linalg.inv(np.asarray(frame['world_from_camera']))
    rotation = inverse[:3, :3][[0, 2, 1]] * np.array([1, 1, -1])[:, None]
    return local_coordinates(means, frame), np.einsum('ij,njk,lk->nil', rotation, covariances, rotation)


def write_csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()} for row in rows)


def thumbnail(patch, width=420, height=260):
    """Letterbox, never stretch thin legs or change apparent ellipsoid shape."""
    h, w = patch.shape[:2]
    scale = min(width/w, height/h)
    rw, rh = max(1, round(w*scale)), max(1, round(h*scale))
    image = np.full((height, width, 3), 255, np.uint8)
    x, y = (width-rw)//2, (height-rh)//2
    image[y:y+rh, x:x+rw] = cv2.resize(patch, (rw, rh), interpolation=cv2.INTER_AREA)
    return image


def render(audit, navigation, validation_path, work, publish):
    audit, navigation, validation_path, work, publish = map(Path, [audit, navigation, validation_path, work, publish])
    if publish.exists(): raise FileExistsError('Preserve previous published reports')
    work.mkdir(parents=True, exist_ok=False)
    out = work/'report'; out.mkdir(); (out/'views').mkdir()
    validation = read(validation_path); catalog = read(audit/'catalog.json')
    review_path = Path('configs/real_capture/bench_visual_review_20261110.json')
    reviews = read(review_path)['reviews']; candidates = catalog['candidates']
    cfg = read(audit/'config.resolved.json')
    for path, digest in validation['input_sha256'].items():
        if sha256(path) != digest: raise ValueError('Changed validated input '+path)
    profile = read(Path(cfg['source_root'])/'task-map/manifest.json')
    profile = read(profile['profiles']); intrinsics = np.asarray(profile['profiles']['outdoor']['intrinsics'])
    tasks = read(audit/'tasks.json')['tasks']; seeds = validation['tasks']
    primary_tasks = {r['query_id']: r for r in seeds if r['seed'] == 0}
    curves = {}
    for r in seeds:
        if r['status'] == 'certified_estimated_map':
            with np.load(r['path']) as z: curves[(r['query_id'], r['seed'])] = z['xyz'].copy()
    with np.load(catalog['native_geometry_source']) as z:
        native_ids = {int(v): i for i, v in enumerate(z['component_ids'])}
        full = {k: z[k].copy() for k in ['means', 'covariances', 'is_free']}
    geometry = {}
    for c in candidates:
        with np.load(c['native_support']) as z: g = {k: z[k].copy() for k in z.files}
        indices = np.array([native_ids[int(i)] for i in g['component_ids']], int)
        if np.any(full['is_free'][indices]): raise ValueError('Free component in object support')
        np.testing.assert_array_equal(g['means'], full['means'][indices])
        np.testing.assert_array_equal(g['covariances'], full['covariances'][indices])
        geometry[c['object_id']] = g
    del native_ids, full
    with np.load('/runs/go2w_refined_20261107/capture3/task-map/observed_surface.npz') as z:
        take = sample_ids(len(z['xyz']), 100000)
        cloud = z['xyz'][take]; colors = z['rgb'][take]/255.
    public = PublicRGB(); images = []; layouts = []; view_cards = {}; pages = []
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42,
                         'figure.facecolor': 'white', 'axes.titlesize': 10})
    pdf = PdfPages(out/'bench_catalog_and_global_navigation.pdf')

    def save(fig, name, title):
        fig.savefig(out/(name+'.png'), dpi=155)
        pdf.savefig(fig); plt.close(fig)
        images.append(name+'.png'); pages.append((name+'.png', title))

    def footer(fig, text):
        fig.text(.035, .018, text, fontsize=7.5, va='bottom', color='#536477')

    def photo(ax, image, title):
        ax.imshow(image, interpolation='nearest'); ax.axis('off')
        ax.set_title(title, loc='left', fontsize=9, pad=6)

    def scene(ax, task=None, all_routes=False):
        background(ax, cloud, colors, maximum=75000, alpha=.42)
        if all_routes:
            for i, t in enumerate(tasks):
                r = primary_tasks[t['query_id']]; color = plt.get_cmap('tab20')(i)
                if r['status'] == 'certified_estimated_map':
                    curve_plot(ax, curves[(t['query_id'], 0)], color, lw=1.)
                else:
                    q = mapxy(np.asarray([t['goal']]))[0]
                    ax.scatter(*q, c='#bc3044', marker='x', s=60, lw=2)
                q = mapxy(np.asarray([t['goal']]))[0]
                ax.annotate(str(i), q, xytext=(4, 3), textcoords='offset points', fontsize=7)
        elif task is not None:
            if task['status'] == 'certified_estimated_map':
                curve_plot(ax, curves[(task['query_id'], 0)], '#1b6eb5', lw=1.9)
            else:
                q = mapxy(np.asarray([task['goal']]))[0]
                ax.scatter(*q, c='#ba3045', marker='x', s=70, lw=2)
        start = mapxy(np.asarray([tasks[0]['start']]))[0]
        ax.scatter(*start, c='#172e43', marker='s', s=32, zorder=8)
        ax.tick_params(labelsize=7)

    def view_data(c, view):
        image = public(view['frame']['rgb']); mask = mask_image(view, 'outdoor')
        if sha256(view['arrays']) != view['arrays_sha256']: raise ValueError('Changed point witness')
        with np.load(view['arrays']) as z: a = {k: z[k].copy() for k in z.files}
        g = geometry[c['object_id']]; ii = frame_rows(g, view['frame']['frame_id'])
        over = projection(image.copy(), g['means'][ii], g['covariances'][ii],
                          np.asarray(view['frame']['world_from_camera']), intrinsics, maximum=1000)
        over = cv2.addWeighted(image, .30, over, .70, 0)
        return image, mask, a, ii, over

    def local_axes(ax, lower, upper):
        ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), zlim=(lower[2], upper[2]),
               xlabel='camera right [m]', ylabel='camera depth [m]', zlabel='camera up [m]')
        # Equal box sizes for readability; numerical metric axes are explicit.
        ax.set_box_aspect((1, 1, .8)); ax.view_init(elev=25, azim=-63)
        ax.tick_params(labelsize=6, pad=0); ax.grid(alpha=.15)

    def depth_hist(ax, view):
        b = view['depth_bands']; x = np.asarray(b['edges'][:-1])+.125
        ax.bar(x, b['points'], width=.24, color='#c7cdd4', label='All valid samples')
        ax.step(x, b['support3'], where='mid', color='#509b64', lw=1.2, label='3 sigma supported')
        ax.step(x, b['support2'], where='mid', color='#d88133', lw=1.3, label='2 sigma supported')
        ax.set(xlabel='camera depth [m]', ylabel='sample count'); ax.legend(fontsize=6)
        ax.tick_params(labelsize=7); ax.set_title('Raw depth layers (no layer removed)', fontsize=9)

    # The original problematic bench, not a cherry-picked replacement.
    original = next(c for c in candidates if c['object_id'] == 1879)
    v = original['views'][0]; image, mask, a, ii, over = view_data(original, v)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    photo(axes[0, 0], image, 'Original bench | actual RGB, source '+str(v['frame']['source_frame_id']))
    photo(axes[0, 1], tint_mask(image, mask, [222, 132, 45]), 'Actual cached frontend region, NOT GT')
    depth_image = np.full(mask.shape, np.nan); depth_image[a['pixel_rc'][:, 0], a['pixel_rc'][:, 1]] = a['depth']
    axes[0, 2].imshow(image, alpha=.35)
    d = axes[0, 2].imshow(depth_image, vmin=2, vmax=12, cmap='turbo')
    axes[0, 2].axis('off'); axes[0, 2].set_title('Depth inside the same mask; pixels retained')
    fig.colorbar(d, ax=axes[0, 2], label='camera depth [m]', shrink=.65)
    photo(axes[1, 0], over, f'Actual 2-sigma native supports: {len(ii)} in this frame')
    depth_hist(axes[1, 1], v); axes[1, 2].axis('off')
    f = fractions(original['totals']); quantiles = v['depth_quantiles']
    text = [f"Fixed raw top1: ID 1879, cosine {original['cosine']:.3f}",
        f"Mask pixels {v['mask_pixels']:,}; valid depth {v['valid_depth_pixels']:,}",
        f"Frame depth min / median / max:\n{quantiles[0]:.2f} / {quantiles[3]:.2f} / {quantiles[-1]:.2f} m",
        f"Pooled raw support 2 / 3 sigma:\n{f['covered2']:.1%} / {f['covered3']:.1%}",
        f"Native FULL occupied/free Pocc > .5:\n{f['occupancy_gt_half']:.1%} of raw valid samples",
        'Slats/occlusions/depth disagreement introduce\nseveral layers; they are not all chair surface.',
        'Native map has genuine unsupported evidence.\nA visualization opacity change cannot repair it.',
        'No larger sigma, fitted replacement, depth\nfiltering or geometry completion used here.']
    axes[1, 2].text(0, 1, '\n\n'.join(text), va='top', fontsize=10)
    fig.suptitle('Why the original bench does not look enveloped', fontsize=18, weight='bold')
    fig.subplots_adjust(left=.035, right=.96, top=.91, bottom=.10, wspace=.27, hspace=.32)
    footer(fig, 'Raw multi-view denominators are retained. 2/3 sigma are geometric support diagnostics, NOT object IoU.\nNative support is a readout of a separate geometry branch, not hidden labels recovered from the old sparse semantic branch.')
    save(fig, '00_original_bench_depth_audit', 'Original bench: depth layers and real support gaps')

    # All raw candidates, including false retrievals, in unchanged rank order.
    candidate_rows = []
    for c in candidates:
        f = fractions(c['totals']); kind, review = reviews[str(c['object_id'])]
        row = dict(rank=c['rank'], object_id=c['object_id'], cosine=c['cosine'], rgb_review=kind,
            review=review, views=len(c['views']), native_components=c['native_components'],
            old_sparse_components=c['old_sparse_components'], samples=c['totals']['samples'],
            raw_support2_fraction=f['covered2'], raw_support3_fraction=f['covered3'],
            full_native_occupancy_gt_half_fraction=f['occupancy_gt_half'],
            valid_depth_fraction=c['totals']['valid_depth_pixels']/max(c['totals']['mask_pixels'], 1),
            vantage_task_id=c['vantage_task_id'], navigation_status=primary_tasks[c['vantage_task_id']]['status'])
        candidate_rows.append(row)
    for offset in range(0, len(candidates), 6):
        fig, axes = plt.subplots(3, 2, figsize=(15, 11))
        for ax, c in zip(axes.flat, candidates[offset:offset+6]):
            view = c['views'][0]; im = public(view['frame']['rgb']); m = mask_image(view, 'outdoor')
            x0, y0, x1, y1 = external_roi(bounds(m), im.shape, panel_width_ratio=1.)
            photo(ax, tint_mask(im, m, [221, 136, 50])[y0:y1, x0:x1],
                f"Rank {c['rank']:02d} | ID {c['object_id']} | cosine {c['cosine']:.3f} | {reviews[str(c['object_id'])][0]}\n"
                f"raw 2/3 sigma {fractions(c['totals'])['covered2']:.1%}/{fractions(c['totals'])['covered3']:.1%}; {c['native_components']} native supports")
        fig.suptitle(f'ALL frozen bench candidates | ranks {offset+1}-{min(offset+6, len(candidates))}', fontsize=17, weight='bold')
        fig.subplots_adjust(left=.035, right=.97, top=.90, bottom=.09, hspace=.4, wspace=.1)
        footer(fig, 'Not 30 physical benches: repeated tracks, parts and false matches remain visible. RGB-only review is NOT GT.\nHigh geometric coverage of grass/paving is not successful bench retrieval. Each crop is external and uses actual redacted RGB.')
        save(fig, f'01_contact_{offset//6+1}', 'All-candidate contact sheet')

    # Global maps cover the complete observed scene, not only target ellipsoids.
    fig, axes = plt.subplots(1, 2, figsize=(16, 10))
    scene(axes[0], all_routes=True); axes[0].set_title('Whole capture + all 20 groups | seed 0; red crosses = failures')
    scene(axes[1], all_routes=True)
    target_xy = mapxy(np.asarray([t['goal'] for t in tasks]))
    axes[1].set_xlim(target_xy[:, 0].min()-4, target_xy[:, 0].max()+4)
    axes[1].set_ylim(target_xy[:, 1].min()-4, target_xy[:, 1].max()+4)
    axes[1].set_title('Courtyard detail | numbers are vantage groups, not physical bench IDs')
    fig.suptitle('Global path planning from the original capture start', fontsize=18, weight='bold')
    fig.subplots_adjust(left=.055, right=.97, top=.91, bottom=.11, wspace=.25)
    footer(fig, '20 fixed recorded body-viewpoint groups x seeds 0/1/2 = 60 attempts; 48 passed full-curve map collision/support verification.\nAll routes use the frozen best native-ramp planner; failed exact endpoints are not moved. Not physical robot execution or semantic success.')
    save(fig, '02_all_global_routes', 'All new global paths and failed endpoints')

    fig = plt.figure(figsize=(16, 9)); ax = fig.add_subplot(121, projection='3d'); ar = fig.add_subplot(122)
    ids = sample_ids(len(cloud), 45000)
    ax.scatter(*cloud[ids].T, c=colors[ids], s=.45, alpha=.18, rasterized=True)
    for i, t in enumerate(tasks):
        r = primary_tasks[t['query_id']]
        if r['status'] == 'certified_estimated_map':
            xyz = curves[(t['query_id'], 0)]; jj = sample_ids(len(xyz), 1600)
            ax.plot(*xyz[jj].T, color=plt.get_cmap('tab20')(i), lw=1.2)
        else: ax.scatter(*t['goal'], c='#bb3045', marker='x', s=35)
    ax.set(xlabel='world x [m]', ylabel='world y [m]', zlabel='world up [m]', title='Measured RGB-D context + certified paths')
    ax.set_box_aspect((1, 1.5, .38)); ax.view_init(38, -45)
    for i, t in enumerate(tasks):
        rr = [r for r in seeds if r['query_id'] == t['query_id']]
        good = [r for r in rr if r['status'] == 'certified_estimated_map']
        ar.barh(i, np.mean([r['elapsed_s'] for r in good]) if good else .05,
                color='#27818c' if good else '#bb3045')
    ar.set_yticks(range(len(tasks))); ar.set_yticklabels([t['query_id'].replace('bench_', '') for t in tasks], fontsize=7)
    ar.set(xlabel='mean successful end-to-end query [s]', title='All groups (red = failed exact endpoint)')
    ar.invert_yaxis(); ar.grid(axis='x', alpha=.15)
    fig.suptitle('3D global context and planning latency', fontsize=18, weight='bold')
    fig.subplots_adjust(left=.045, right=.97, top=.90, bottom=.12, wspace=.28)
    footer(fig, 'Timing includes grid search, official Splat corridors, native-free equations and full-curve acceptance; shared map setup is separate.\nDisplay aspect differs from metric axes for legibility. No uncertainty band across physical scenes: only one unannotated capture.')
    save(fig, '03_3d_global_routes_and_latency', '3D paths and per-group planning times')

    # Complete per-candidate plates with original full RGB and global route.
    for c in candidates:
        view = c['views'][0]; image, mask, a, ii, over = view_data(c, view)
        g = geometry[c['object_id']]; kind, review = reviews[str(c['object_id'])]
        color = COLORS[(c['rank']-1) % len(COLORS)]
        f = fractions(c['totals']); task = primary_tasks[c['vantage_task_id']]
        fig = plt.figure(figsize=(17, 12))
        gs = fig.add_gridspec(3, 4, left=.04, right=.97, top=.88, bottom=.11,
            height_ratios=[1.1, 1., 1.], wspace=.35, hspace=.45)
        main = fig.add_subplot(gs[0, :2]); zoom = fig.add_subplot(gs[0, 2]); ma = fig.add_subplot(gs[0, 3])
        photo(main, image, f"(a) Full RGB | source {view['frame']['source_frame_id']} | {view['frame']['elapsed_s']:.1f}s")
        fig.canvas.draw()
        ratio = zoom.get_window_extent().width/main.get_window_extent().width
        box = external_roi(bounds(mask), image.shape, panel_width_ratio=ratio)
        x0, y0, x1, y1 = box
        photo(zoom, image[y0:y1, x0:x1], '(b) RGB detail')
        photo(ma, tint_mask(image, mask, np.asarray(to_rgb(color))*255)[y0:y1, x0:x1], '(c) Actual cached entity mask')
        main.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, ec=color, lw=1.2))
        fig.canvas.draw()
        magnification = zoom.get_window_extent().width/(x1-x0)/(main.get_window_extent().width/640.)
        if magnification > 2.000001 or main.get_position().overlaps(zoom.get_position()):
            raise ValueError('Zoom overlaps original or exceeds declared 2x')
        zoom.set_title(f'(b) External RGB detail | {magnification:.2f}x', loc='left', fontsize=9)
        layouts.append(dict(object_id=c['object_id'], roi=box, magnification=magnification, original_covered=False))
        pts = local_coordinates(a['points'], view['frame'])
        means, cov = local_gaussians(g['means'][ii], g['covariances'][ii], view['frame'])
        # Full raw-point bounds, no percentile clipping of distant depth layers.
        lower = pts.min(0)-.12; upper = pts.max(0)+.12
        pa = fig.add_subplot(gs[1, 0], projection='3d'); ga = fig.add_subplot(gs[1, 1], projection='3d')
        appearance = image[a['pixel_rc'][:, 0], a['pixel_rc'][:, 1]]/255.
        pa.scatter(*pts.T, c=appearance, s=1., alpha=.7, rasterized=True)
        ga.scatter(*pts.T, c=appearance, s=.5, alpha=.15, rasterized=True)
        rgb, _ = rgb_for_means(g['means'][ii], a['points'], appearance)
        filled_ellipsoids(ga, means, cov, rgb, maximum=1000, alpha=.55)
        wire(ga, means, cov, color=color, sigma=2, maximum=1000, alpha=.7)
        for ax in [pa, ga]: local_axes(ax, lower, upper)
        pa.set_title('(d) All raw measured mask samples', fontsize=9)
        ga.set_title(f'(e) Native occupied 2-sigma ellipsoids\n{len(ii)} same-view / {c["native_components"]} multi-view', fontsize=9)
        po = fig.add_subplot(gs[1, 2]); photo(po, over[y0:y1, x0:x1], '(f) Same-view 2-sigma wire projection\nNot a predicted 2D mask')
        depth_hist(fig.add_subplot(gs[1, 3]), view)
        route = fig.add_subplot(gs[2, :2]); scene(route, task)
        route.set_title('(g) Full global route: '+task['query_id']+(' | FAILED endpoint' if task['status'] == 'failed' else ' | accepted seed 0'), fontsize=9)
        info = fig.add_subplot(gs[2, 2:]); info.axis('off')
        status = ('FAILED exact endpoint; no replacement goal' if task['status'] == 'failed' else
                  f"{task['path_length_m']:.2f} m route; {task['elapsed_s']:.2f} s; full-curve accepted")
        detail = [f"RGB-only review: {kind} (NOT GT)", textwrap.fill(review, 65),
            f"Raw support 2 / 3 sigma: {f['covered2']:.1%} / {f['covered3']:.1%}; Pocc > .5: {f['occupancy_gt_half']:.1%}",
            f"{len(c['views'])} recorded views; {c['totals']['samples']:,} raw samples; old sparse / native supports: {c['old_sparse_components']} / {c['native_components']}",
            'Group members: '+', '.join(str(i) for i in task['member_object_ids']), status,
            'Shared group endpoint = first exact observed pose; up to 0.75 m / 0.15 m height grouping.',
            'NOT a route to the physical chair surface or proof that retrieval is correct.']
        info.text(0, 1, '\n\n'.join(detail), va='top', fontsize=9)
        fig.suptitle(f"Bench candidate rank {c['rank']:02d} | ID {c['object_id']} | cosine {c['cosine']:.3f}", fontsize=18, weight='bold', y=.975)
        fig.text(.04, .92, 'Frozen query: a bench in an outdoor courtyard | original ranking, masks, depth, poses and native geometry', fontsize=10, color='#38576c')
        footer(fig, 'Free Gaussians have no instance or language labels. Geometry support is non-exclusive; branches/IDs must not be conflated.\nNo new Gaussians fitted. Raw depth layers and false candidates are retained; no unobserved bench shape is invented. Local 3D box aspect is display-normalized.')
        save(fig, f'candidate_{c["rank"]:02d}_id{c["object_id"]}', f'Rank {c["rank"]} / ID {c["object_id"]} / {kind}')
        print('rendered candidate', c['rank'], c['object_id'], flush=True)

    # Every saved observation of bench-related tracks, not only a good hero view.
    for c in candidates:
        if reviews[str(c['object_id'])][0] not in BENCH_TYPES: continue
        cards = []
        for number, view in enumerate(c['views']):
            image, mask, a, ii, over = view_data(c, view)
            x0, y0, x1, y1 = external_roi(bounds(mask), image.shape, panel_width_ratio=1.)
            patches = [image[y0:y1, x0:x1], tint_mask(image, mask, [218, 130, 45])[y0:y1, x0:x1], over[y0:y1, x0:x1]]
            width = 420; height = 260
            tiles = []
            for title, patch in zip(['Actual RGB', 'Cached 2D region', 'Native 2-sigma wires'], patches):
                tile = np.full((height+32, width, 3), 255, np.uint8)
                tile[32:] = thumbnail(patch, width, height)
                cv2.putText(tile, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (35, 50, 65), 1, cv2.LINE_AA)
                tiles.append(tile)
            file = f'views/id{c["object_id"]}_frame{view["frame"]["frame_id"]}.jpg'
            cv2.imwrite(str(out/file), cv2.cvtColor(np.concatenate(tiles, axis=1), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
            cards.append(dict(file=file, frame_id=view['frame']['frame_id'], source_frame_id=view['frame']['source_frame_id'],
                elapsed_s=view['frame']['elapsed_s'], samples=view['samples'],
                raw_support2=fractions(view)['covered2'], raw_support3=fractions(view)['covered3'], same_view_supports=len(ii)))
        view_cards[str(c['object_id'])] = cards
        print('rendered all views', c['object_id'], len(cards), flush=True)

    # Actual statistics, including the four groups rejected before search.
    totals = validation['aggregate']
    for offset in [0, 15]:
        fig, ax = plt.subplots(figsize=(16, 10)); ax.axis('off')
        rows = candidate_rows[offset:offset+15]
        table = ax.table(cellText=[[r['rank'], r['object_id'], f"{r['cosine']:.3f}", r['rgb_review'],
            r['native_components'], f"{r['raw_support2_fraction']:.1%}", f"{r['raw_support3_fraction']:.1%}",
            f"{r['full_native_occupancy_gt_half_fraction']:.1%}", r['navigation_status'].replace('certified_estimated_map', 'accepted')]
            for r in rows], colLabels=['Rank', 'Track ID', 'Cosine', 'RGB review (not GT)', 'Native', '2 sigma', '3 sigma', 'Pocc > .5', 'Vantage seed 0'],
            cellLoc='left', loc='center', colWidths=[.045, .065, .065, .16, .06, .08, .08, .08, .15])
        table.auto_set_font_size(False); table.set_fontsize(9); table.scale(1, 2.)
        for (i, j), cell in table.get_celld().items():
            cell.set_linewidth(.25)
            if i == 0: cell.set_facecolor('#183c52'); cell.set_text_props(color='white', weight='bold')
            elif i % 2: cell.set_facecolor('#edf3f5')
        fig.suptitle(f'Complete candidate metrics | ranks {offset+1}-{offset+len(rows)}', fontsize=18, weight='bold')
        footer(fig, 'All values pool fixed <=4096 samples per observation; repeated pixels/views are not independent surface area.\nSupport/occupancy fractions are NOT semantic accuracy or object IoU. All raw view arrays are retained under /runs; no GT exists.')
        save(fig, f'04_metrics_{offset//15+1}', 'Complete candidate metrics')
    pdf.close()

    atomic_json(out/'candidate_metrics.json', dict(query=catalog['query'], candidates=candidate_rows,
        scope=catalog['note'], no_new_gaussians=True, qualitative_review_not_gt=True))
    atomic_json(out/'view_gallery.json', view_cards)
    atomic_json(out/'navigation_metrics.json', validation)
    write_csv(out/'candidate_metrics.csv', candidate_rows); write_csv(out/'navigation_tasks.csv', seeds)
    for src, name in [(audit/'config.resolved.json', 'audit.config.resolved.json'),
        (navigation/'config.resolved.json', 'navigation.config.resolved.json'),
        (audit/'tasks.json', 'fixed_vantage_tasks.json'), (review_path, 'rgb_only_review.json')]: shutil.copy2(src, out/name)
    atomic_json(out/'privacy_redaction.json', dict(frames=public.receipts,
        checkpoint_sha256=sha256('/checkpoints/real_capture/yolo11n-seg.pt'),
        scope='CPU person-box blur before any crop. Automatic detection may miss people or blur false positives.'))
    atomic_json(out/'display_layout.json', layouts)
    # PDF text is English for portable typography; the entry point is Chinese.
    md = ['# 全部长椅候选、椭球覆盖审计与全局路径', '',
        '[完整 PDF](bench_catalog_and_global_navigation.pdf) · [可筛选网页图册](index.html) · [全部路径总图](02_all_global_routes.png)', '',
        '## 原图为什么包络不好', '',
        '不是把椭球画密就能解决。原 ID 1879 显示帧的掩码有 2710 像素，2245 个有效深度；'
        '深度范围 3.09–11.75 m，中位数 4.51 m，存在多层。细条靠背、遮挡和深度/位姿误差可能混入背景；'
        '目前无真值，不能断言每个远点都错误，也不能断言具体是哪一项剪枝造成。', '',
        '原始多视角 2σ/3σ 支持为 **13.5%/29.0%**；完整原生 occupied/free 后验 Pocc>0.5 为 **23.6%**。'
        '这说明既有深度观测问题，也有实际地图支持不足；这次不放大 sigma、不删除点、不重拟合。', '',
        '## 可以优先对照的长椅', '',
        '| ID | RGB 核查 | 原始 2σ/3σ 支持 | 原生支持数 |',
        '|---|---|---:|---:|']
    for obj in [1879, 1882, 2553, 1148, 521, 524, 2602, 2600]:
        r = next(r for r in candidate_rows if r['object_id'] == obj)
        md.append(f"| [{obj}](candidate_{r['rank']:02d}_id{obj}.png) | {r['rgb_review']} | {r['raw_support2_fraction']:.1%}/{r['raw_support3_fraction']:.1%} | {r['native_components']} |")
    md += ['', '2553、1148 的可见靠背与座面比较清晰；2602、2600 主要是靠背/局部，不能把其高覆盖率当作整椅重建。'
        '人工核查只供挑组会图，不改原始排名，不是真值。', '',
        '## 全量范围', '',
        f'- 固定同一文本向量、语义表和 eligibility 的 raw top-30：**30 个 track，不是 30 张物理长椅**。包括部件、重复、误检。',
        f'- 全部 30 个候选各有完整 RGB、放大细节、真实掩码、同视角原生椭球、原始点云、深度直方图和全局路径。',
        f'- 15 个长椅相关候选的全部 **{sum(map(len, view_cards.values()))} 个保存视角**均在网页展开；全部候选的 974 个观测元数据保留在审计文件。', '',
        '## 本轮新增规划结果', '',
        f"- 20 组固定已记录本体观测站位 × seeds 0/1/2 = **{totals['successful']}/{totals['tasks']} 次成功**；seed 0 为 {totals['seed0_successful']}/20。",
        f"- 成功路径长度均值 **{totals['successful_path_m']['mean']:.2f} m**，范围 {totals['successful_path_m']['min']:.2f}–{totals['successful_path_m']['max']:.2f} m。",
        f"- 成功任务耗时 mean/P50/P95：**{totals['successful_elapsed_s']['mean']:.2f}/{totals['successful_elapsed_s']['p50']:.2f}/{totals['successful_elapsed_s']['p95']:.2f} s**；共享地图初始化 {totals['setup_s']:.2f} s 另计。",
        f"- 全部任务（含快速失败）耗时 mean/P95：{totals['task_elapsed_s']['mean']:.2f}/{totals['task_elapsed_s']['p95']:.2f} s，不能用此均值冒充成功查询速度。",
        f"- 峰值 worker RSS {totals['peak_worker_rss_bytes']/2**30:.2f} GiB；峰值 torch allocated {totals['peak_worker_torch_allocated_bytes']/2**30:.2f} GiB；GPU {totals['gpu']}。",
        f"- 失败组：{', '.join(totals['failed_groups'])}，均为 `No safe exact-endpoint connector to official ramp grid`。全部保留，不移动目标制造成功。", '',
        '规划保持最佳 native-ramp 配置：官方 GSplatVoxel/Dijkstra/Splat 走廊 + 原生自由椭球度量/SOCP，'
        '球半径 0.13 m，occupied 2σ/free 3σ，原实测坡面和历史 382 组件 collision overlay 不变。'
        '48 条成功曲线已额外独立复验完整 Bézier 碰撞/支撑约束。这里是模型内几何验收，不是实机执行或完整机器狗安全包络。', '',
        '组号是观测站位，不是物理长椅编号；0.75 m/高差0.15 m 内共享首个准确端点，不平均。'
        '每候选图显示其共享组的路径，并保留组内所有 ID；这不等于为每个候选独立规划。', '',
        '原 1879 本轮照片站位不可接入；旧报告中的成功轨迹使用不同 stand-off 端点，不能套过来称本轮成功。'
        '[旧任务和路径报告](../real_capture_native_ramp_20261109/README.md)仍单独保留。', '',
        '## 文件、口径与限制', '',
        '- `candidate_metrics.json/csv`：30 候选原始几何支持、完整场后验、视角数、原生/旧稀疏支持数、共享路径状态。',
        '- `navigation_metrics.json`、`navigation_tasks.csv`：全部 60 次成功/失败、分项耗时和 48 次完整曲线独立验收。',
        '- `view_gallery.json`、`views/`：所有长椅相关观测的 RGB/掩码/2σ 投影；未隐藏较差视角。',
        '- `audit.config.resolved.json`、`navigation.config.resolved.json`、`fixed_vantage_tasks.json`：冻结参数与端点。',
        '- `rgb_only_review.json` 仅定性说明；高草地覆盖不代表成功长椅语义。两套 component 表的 ID 不可混用。',
        '- 图中投影是原生协方差的 2σ 线框，不是 GT 或渲染预测 mask；free 从不携带实例或语言特征。',
        '- 无语义/几何/位姿真值，不报告虚构 AP/IoU；一次真实采集，不制造 scene bootstrap CI。',
        '- 采样覆盖率按每视角至多 4096 点统计，不是独立表面积；没有把局部深度一致样本的条件覆盖当主结果。',
        '- RGB 自动 CPU 人体框模糊后再裁剪；可能漏检或误模糊，不承诺人工级匿名化。',
        '- 所有模型/权重/位姿/RGB-D/语言向量复用；本轮没有重建地图、补面或重训。', '',
        '## 可复现命令', '', '见 [docs/117](../../../docs/117_长椅完整候选与深度分层及全局路径.md)。',
        '原始审计点、掩码 SHA、几何支持、全部曲线：`/runs/go2w_bench_catalog_20261110/`。', '']
    (out/'README.md').write_text('\n'.join(md))
    cards = []
    for c in candidates:
        obj = str(c['object_id']); kind, comment = reviews[obj]
        file = f'candidate_{c["rank"]:02d}_id{obj}.png'
        views = ''.join(f'<figure><img loading="lazy" src="{r["file"]}"><figcaption>source {r["source_frame_id"]} / {r["elapsed_s"]:.1f}s; raw 2/3 sigma {r["raw_support2"]:.1%}/{r["raw_support3"]:.1%}; same-view supports {r["same_view_supports"]}</figcaption></figure>' for r in view_cards.get(obj, []))
        cards.append(f'<article id="id{obj}" data-kind="{kind}"><h2>Rank {c["rank"]} | ID {obj} | {kind}</h2><p>{html.escape(comment)} (RGB-only review, NOT GT)</p><a href="{file}"><img loading="lazy" src="{file}"></a><details><summary>All {len(view_cards.get(obj, []))} saved bench-related views — including weak observations</summary>{views}</details></article>')
    (out/'index.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>Bench catalog and global routes</title><style>body{max-width:1500px;margin:30px auto;padding:0 24px;background:#f3f6f8;color:#19384b;font:16px system-ui}img{max-width:100%;height:auto}article{background:white;padding:20px;margin:24px 0;border-radius:12px}figure{margin:16px 0}button{padding:12px;margin:5px}summary{cursor:pointer;padding:15px;background:#edf3f5}</style><h1>全部长椅候选与全局路径</h1><p>30 个 raw track ≠ 30 张物理长椅。全部候选/误检保留；manual RGB review 不是 GT。</p><p><a href="README.md">中文说明</a> · <a href="bench_catalog_and_global_navigation.pdf">完整 PDF</a> · <a href="candidate_metrics.csv">30 候选指标</a> · <a href="navigation_tasks.csv">60 规划尝试</a></p><button onclick="filter(false)">全部候选</button><button onclick="filter(true)">只浏览人工核查的长椅/部件（不改指标）</button><img src="00_original_bench_depth_audit.png"><img src="02_all_global_routes.png">'+''.join(cards)+'<script>function filter(bench){document.querySelectorAll("article").forEach(e=>e.hidden=bench&&!['+','.join(json.dumps(t) for t in sorted(BENCH_TYPES))+'].includes(e.dataset.kind))}</script></html>')
    atomic_json(out/'report_sources.json', dict(generator_sha256=sha256(__file__), validation_sha256=sha256(validation_path),
        review_sha256=sha256(review_path), catalog_sha256=sha256(audit/'catalog.json'),
        candidates=len(candidates), saved_bench_views=sum(map(len, view_cards.values())),
        full_candidate_observations=sum(len(c['views']) for c in candidates), pages=len(pages),
        source_native_geometry=catalog['native_geometry_source'], native_geometry_sha256=sha256(catalog['native_geometry_source']),
        supports_checked_exact_against_native=True, no_free_in_object_support=True,
        no_map_or_feature_update=True, input_sha256=validation['input_sha256']))
    files = {str(p.relative_to(out)): dict(bytes=p.stat().st_size, sha256=sha256(p)) for p in out.rglob('*') if p.is_file()}
    atomic_json(out/'publication_manifest.json', dict(files=files, pages=pages, candidate_plates=30,
        native_source_unchanged=True, failures_retained=True, generator_sha256=sha256(__file__)))
    # Publication follows caller-side PDF and image validation, not this draft writer.
    print('Draft complete:', out, 'pages', len(pages), flush=True)
    return out
