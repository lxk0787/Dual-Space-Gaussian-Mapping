"""RGB-first evidence plates with external zooms and frozen real-capture metrics.

Display-only: masks are cached frontend observations, NOT Gaussian-rendered masks
or ground truth. Changing a display witness never changes retrieval or navigation.
"""
import csv
import html
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from .io import atomic_json, sha256
from .paper_metrics import file_inventory, summary


def track_mask(masks, assignments, track_id):
    """Recover exact mask order used by lift_proposal_masks_to_world (ID = i+1)."""
    masks = np.asarray(masks, bool)
    if masks.ndim != 3:
        raise ValueError('Expected N x H x W cached masks')
    seen, indices = set(), []
    for row in assignments:
        entity = int(row['entity_id'])
        if entity in seen or not 1 <= entity <= len(masks):
            raise ValueError('Duplicate or out-of-range cached entity ID')
        seen.add(entity)
        if int(row['track_id']) == int(track_id):
            indices.append(entity-1)
    if not indices:
        return None, []
    indices.sort()
    return np.any(masks[indices], axis=0), [i+1 for i in indices]


def bounds(mask):
    y, x = np.where(mask)
    if not len(x):
        raise ValueError('Empty masks cannot be presented as retrieved objects')
    return [int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1]


def external_roi(box, shape, *, panel_width_ratio=.35, maximum_zoom=2., padding=1.2):
    """Shape-adaptive crop with bounded magnification against the full RGB panel.

    panel_width_ratio is measured from the final axes, not the image pixel size.
    No resampling or super-resolution is performed here. Crop never loses target
    pixels and is returned as exclusive x1/y1 coordinates.
    """
    h, w = shape[:2]
    if not (h > 0 and w > 0 and 0 < panel_width_ratio <= 1 and maximum_zoom >= 1 and padding >= 1):
        raise ValueError('Invalid crop / display scale')
    b = np.asarray(box, float)
    if b.shape != (4,) or not np.isfinite(b).all() or not (0 <= b[0] < b[2] <= w and 0 <= b[1] < b[3] <= h):
        raise ValueError('ROI must be inside the actual image')
    # Don't force a tall door/tree into a landscape crop: the resulting empty
    # background shrinks the target below its size in the original photograph.
    rw = min(w, max(128., panel_width_ratio*w/maximum_zoom, (b[2]-b[0])*padding))
    rh = min(h, max(72., (b[3]-b[1])*padding))
    rw = min(w, max(rw, b[2]-b[0]))
    x0 = int(np.clip(np.floor((b[0]+b[2]-rw)/2), 0, w-np.ceil(rw)))
    y0 = int(np.clip(np.floor((b[1]+b[3]-rh)/2), 0, h-np.ceil(rh)))
    return [x0, y0, x0+int(np.ceil(rw)), y0+int(np.ceil(rh))]


def tint_mask(rgb, mask, color, *, alpha=.28):
    """Tint ONLY actual foreground pixels; don't mutate source or mask."""
    rgb, mask = np.asarray(rgb), np.asarray(mask, bool)
    if rgb.dtype != np.uint8 or rgb.shape != (*mask.shape, 3) or not 0 <= alpha <= 1:
        raise ValueError('Invalid RGB/mask blend')
    color = np.asarray(color, float)
    if color.shape != (3,) or not np.isfinite(color).all() or np.any((color < 0) | (color > 255)):
        raise ValueError('Invalid RGB color')
    out = rgb.copy()
    out[mask] = np.rint((1-alpha)*rgb[mask]+alpha*color).astype(np.uint8)
    return out


def view_quality(rgb, mask, confidence):
    """Deterministic qualitative witness selection; never a retrieval score."""
    box = bounds(mask); x0, y0, x1, y1 = box
    patch = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    focus = float(cv2.Laplacian(patch, cv2.CV_64F).var())
    # Segmentation may stop 1px before a clipped photo edge; don't mistake that
    # for a complete object. This is a display-only eight-pixel guard band.
    guard = min(8, max(1, min(mask.shape)//4))
    clipped = bool(mask[:guard].any() or mask[-guard:].any() or mask[:, :guard].any() or mask[:, -guard:].any())
    if not np.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError('Invalid cached proposal confidence')
    score = float(mask.sum()*(.4 if clipped else 1.)*np.sqrt(confidence)*(.5+.5*min(focus/200., 1.)))
    return dict(area_pixels=int(mask.sum()), bbox=box, clipped=clipped, focus_variance=focus,
                frontend_confidence=float(confidence), display_score=score)


def matched_cropformer_region(labels, box):
    """Spatial display match ONLY; this is not an indoor track-lineage claim."""
    labels = np.asarray(labels)
    if labels.ndim != 2:
        raise ValueError('Expected cached CropFormer label PNG')
    h, w = labels.shape
    x0, y0, x1, y1 = map(int, box)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError('Invalid saved observation bbox')
    values, counts = np.unique(labels[y0:y1, x0:x1], return_counts=True)
    choices = []
    for label, count in zip(values, counts):
        if label == 0:
            continue
        area = int((labels == label).sum())
        iou = float(count/(area+(x1-x0)*(y1-y0)-count))
        choices.append((iou, -int(label)))
    if not choices or max(choices)[0] < .15:
        return None, None, None
    iou, label = max(choices); label = -label
    return labels == label, label, iou


def validate_navigation_cohort(rows, query_ids):
    expected = {(q, p, s) for q in query_ids for p in ['object_approach', 'observed_viewpoint'] for s in [0, 1, 2]}
    keys = [(r['query_id'], r['arrival_policy'], r['seed']) for r in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError('Incomplete / duplicate frozen navigation cohort')


def _json(path):
    return json.loads(Path(path).read_text())


def _checked(path, expected):
    if sha256(path) != expected:
        raise ValueError('Frozen input changed: '+str(path))


def generate(root, native_report, atlas_report, work, publish):
    """Validate bytes, then render a new gallery/PDF without rerunning inference."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Rectangle
    from matplotlib.colors import to_rgb
    from .outdoor_navigation_report import checked_profile, REVIEWS
    from .refined_report import PublicRGB, projection, wire, axes3
    from .paper_atlas import (LABELS, PALETTE, filled_ellipsoids, rgb_for_means,
                              background, curve_plot, sample_ids, checked_candidate_geometry)
    from .tasks import load_objects
    from .navigation import planning_geometry
    from ..outdoor.proposals import load_proposal_frame

    root, native_report, atlas_report, work, publish = map(Path, [root, native_report, atlas_report, work, publish])
    if publish.exists():
        raise FileExistsError('Preserve published reports; choose a new output')
    work.mkdir(parents=True, exist_ok=True)
    out = work/'report'
    out.mkdir(exist_ok=False)
    cfg = _json(root/'config.resolved.json'); manifest = _json(root/'task-map/manifest.json')
    profile = checked_profile(manifest['profiles'], cfg)
    _checked(root/'task-map/retrieval/results.json', cfg['retrieval_sha256'])
    retrieval = _json(root/'task-map/retrieval/results.json')
    queries = {q['query_id']: q for q in retrieval['queries']}
    if len(queries) != 9 or set(queries) != set(cfg['query_ids']):
        raise ValueError('Frozen nine-query cohort changed')
    nav = _json(native_report/'metrics.json'); atlas = _json(atlas_report/'metrics.json')
    bench = _json(atlas_report/'query_benchmark.json'); rows = nav['rows']
    validate_navigation_cohort(rows, queries)
    if bench['retrieval_sha256'] != cfg['retrieval_sha256'] or bench['manifest_sha256'] != sha256(root/'task-map/manifest.json'):
        raise ValueError('Wrong timing benchmark')
    for path, digest in bench['input_sha256'].items():
        _checked(path, digest)
    for domain, expected in bench['per_domain'].items():
        for key in ['text_s', 'rank_s', 'total_s']:
            actual = summary([r[key] for r in bench['rows'] if r['domain'] == domain])
            if actual != expected[key]:
                raise ValueError('Benchmark summary cannot be regenerated')
    # Standard saved-map readout: don't count logs, raw captures or archived journals.
    groups = {}
    expected_files = [r for r in atlas['storage']['files'] if r['group'] in
                      ['native_geometry', 'indoor_query_inputs', 'outdoor_query_inputs']]
    for r in expected_files:
        _checked(r['path'], r['sha256'])
        groups.setdefault(r['group'], []).append(r['path'])
    inventory = file_inventory(groups)
    if inventory['unique_serialized_bytes'] != atlas['storage']['geometry_plus_query_readout_bytes']:
        raise ValueError('Standard-map byte scope changed')
    # Reuse previously accepted exact curves only, not merely a status string.
    actual_tasks = _json(native_report/'missions_results.json')['tasks']
    actual_map = {(r['query_id'], r['arrival_policy'], r['seed']): r for r in actual_tasks}
    proofs = {(r.get('query_id'), r.get('policy'), r.get('seed')): r for r in nav['proofs'] if 'query_id' in r}
    curves, path_receipts = {}, []
    for r in rows:
        key = (r['query_id'], r['arrival_policy'], r['seed']); actual = actual_map[key]
        if r['status'] != actual['status']:
            raise ValueError('Changed task status')
        if r['status'] != 'certified_estimated_map':
            continue  # Still present in every numerical table.
        proof = proofs[key]
        if not proof['certificate']['valid']:
            raise ValueError('Invalid curve certificate')
        _checked(actual['path'], proof['path_sha256'])
        path_receipts.append(dict(key=list(key), path=actual['path'], sha256=proof['path_sha256']))
        if r['seed'] == 0:
            with np.load(actual['path']) as z:
                curves[key[:2]] = z['xyz'].copy()
    outside = [r for r in rows if r['seed'] == 0 and r['domain'] == 'outdoor']
    if summary([r['elapsed_s'] for r in outside]) != nav['aggregate']['outdoor_query_s']:
        raise ValueError('Planner timing summary changed')
    old_tasks = {(t['query_id'], t['arrival_policy']): t for i in range(2)
                 for t in _json(root/f'navigation-shard-{i}/results.json')['tasks']}
    sources = {str(p): sha256(p) for p in [root/'config.resolved.json', root/'task-map/manifest.json',
               root/'task-map/retrieval/results.json', native_report/'metrics.json', native_report/'missions_results.json',
               atlas_report/'metrics.json', atlas_report/'query_benchmark.json', Path(__file__)]}

    outdoor = Path(manifest['outdoor']); timing = _json(outdoor/'online_instance_timing.json')
    proposal_manifest = _json(outdoor/'manifest.json')['instance_proposal_manifest']
    receipts = {int(r['frame_id']): r for r in proposal_manifest['frames']}
    proposal_root = Path(_json(outdoor/'manifest.json')['instance_proposal_cache'])
    sources[str(outdoor/'online_instance_timing.json')] = sha256(outdoor/'online_instance_timing.json')
    sources[str(outdoor/'manifest.json')] = sha256(outdoor/'manifest.json')
    frames = {d: {int(r['frame_id']): r for r in p['frames']} for d, p in profile['profiles'].items()}
    supports = {d: load_objects(manifest, d)[2] for d in ['indoor', 'outdoor']}
    candidate_geometry = {}
    for q in queries.values():
        for c in q['candidates']:
            candidate_geometry[c['geometry']] = checked_candidate_geometry(c, supports[q['domain']])

    # All top-1 controls remain, even when visually weak. Rank-2 is extra and explicit.
    entries = [(q, q['candidates'][0]) for q in queries.values()]
    entries.append((queries['parked_bicycles'], queries['parked_bicycles']['candidates'][1]))
    candidates, view_audit = {}, []
    public = PublicRGB()
    for q, c in entries:
        key = (q['query_id'], int(c['rank'])); oid = int(c['object_id']); options = []
        if q['domain'] == 'outdoor':
            for r in timing:
                if not any(int(a['track_id']) == oid for a in r['assignments']):
                    continue
                fid = int(r['frame_id']); frame = frames['outdoor'][fid]
                path = proposal_root/f'{fid:06d}.npz'
                _checked(path, receipts[fid]['sha256']); _checked(frame['rgb'], receipts[fid]['rgb_sha256'])
                p = load_proposal_frame(path)
                if len(p.masks) != r['proposal_masks']:
                    raise ValueError('Frontend cache and online assignment count differ')
                mask, entities = track_mask(p.masks, r['assignments'], oid)
                if mask is None:
                    raise ValueError('Lost matching cached observation')
                image = cv2.cvtColor(cv2.imread(frame['rgb']), cv2.COLOR_BGR2RGB)
                quality = view_quality(image, mask, float(np.mean(p.scores[np.array(entities)-1])))
                options.append(dict(frame=frame, quality=quality, mask_path=str(path), entities=entities,
                                    mask_sha256=sha256(path), rgb_sha256=sha256(frame['rgb']),
                                    frontend=str(p.source), link='exact online entity_id -> track_id'))
        else:
            for view in c['observations']:
                frame = frames['indoor'][int(view['frame_id'])]
                # manifest['indoor'] points to .../seed-0/serialized_map, not
                # seed-0 itself. Resolve from the known profile root instead.
                capture_root = Path(profile['profiles']['indoor']['root']).parents[1]
                path = capture_root/'domain-indoor/cache/cropformer/scannet/indoor'/f"{frame['frame_id']}.png"
                labels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if labels is None:
                    continue
                mask, region, iou = matched_cropformer_region(labels, view['bounding_box'])
                if mask is None:
                    continue
                image = cv2.cvtColor(cv2.imread(frame['rgb']), cv2.COLOR_BGR2RGB)
                quality = view_quality(image, mask, 1.)
                options.append(dict(frame=frame, quality=quality, mask_path=str(path), entities=[region],
                                    mask_sha256=sha256(path), rgb_sha256=sha256(frame['rgb']),
                                    frontend='cached CropFormer', bbox_iou=iou,
                                    link='spatial bbox match to saved OVI witness; NOT exact track lineage'))
        options.sort(key=lambda r: (-r['quality']['display_score'], r['frame']['frame_id']))
        if options:
            selected = options[0]
        else:
            if not c['observations']:
                raise ValueError('No genuine RGB evidence for frozen query '+q['query_id'])
            view = c['observations'][0]
            selected = dict(frame=frames[q['domain']][int(view['frame_id'])], mask_path=None,
                            entities=[], link='context only; no exact cached mask link', quality=None)
        audit = dict(query_id=q['query_id'], object_id=oid, rank=c['rank'], cosine=c['cosine'],
                     selected=selected, all_candidate_views=options, semantic_review=REVIEWS[q['query_id']])
        view_audit.append(audit); candidates[key] = (q, c, audit)

    # Import/rendering state is isolated to this display-only function.
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 10,
                         'figure.facecolor': 'white', 'pdf.fonttype': 42})
    pdf = PdfPages(out/'clear_rgb_targets_and_metrics.pdf'); images = []; layout_audit = []
    def save(fig, name):
        fig.savefig(out/(name+'.png'), dpi=175)
        pdf.savefig(fig); plt.close(fig); images.append(name+'.png')
    def footer(fig, text):
        fig.text(.035, .015, text, fontsize=8, color='#516072', va='bottom')
    def panel(ax, im, title):
        ax.imshow(im, interpolation='nearest'); ax.axis('off'); ax.set_title(title, loc='left', pad=8)
    def read_mask(item, domain):
        if item['mask_path'] is None:
            return None
        _checked(item['mask_path'], item['mask_sha256'])
        if domain == 'outdoor':
            p = load_proposal_frame(item['mask_path'])
            return np.any(p.masks[np.asarray(item['entities'])-1], axis=0)
        return cv2.imread(item['mask_path'], cv2.IMREAD_UNCHANGED) == item['entities'][0]

    hero_keys = [('blue_door', 1), ('courtyard_bench', 1), ('parked_car', 1), ('tree_trunk', 1), ('flower_planter', 1)]
    # Main summary: actual RGB context, not another anonymous ellipse cloud.
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    for ax, key in zip(axes.flat[:5], hero_keys):
        q, c, a = candidates[key]; item = a['selected']; frame = item['frame']
        panel(ax, public(frame['rgb']), f"{LABELS[key[0]]} | rank {c['rank']} / ID {c['object_id']}")
    ax = axes.flat[5]; ax.axis('off')
    ax.text(.02, .98, 'REAL CAPTURE / FROZEN READOUT\n\n81.30 MB  complete saved map readout\n31.04 MB  native occupied / free geometry\n\n11.17 ms  outdoor resident text retrieval\n7.77 ms    indoor resident text retrieval\n\n7.43 s      outdoor planning mean\n9.73 s      outdoor planning P95\n27.27 s    one-time map preparation\n\n54 / 54  fixed-endpoint map checks\nSeeds 0 / 1 / 2; not physical execution',
            va='top', fontsize=12, color='#21394a', linespacing=1.5)
    fig.suptitle('Readable RGB first; masks and ellipsoids are separate evidence layers', fontsize=18, weight='bold')
    fig.subplots_adjust(left=.03, right=.98, bottom=.08, top=.91, hspace=.19, wspace=.08)
    footer(fig, 'Selected qualitative examples only; all 9 frozen queries and all 54 navigation tasks remain in the tables. Detected people blurred.')
    save(fig, '00_rgb_first_summary')

    source_map = Path(manifest['source_task_map'])
    _checked(source_map/'manifest.json', manifest['source_task_map_sha256'])
    source_manifest = _json(source_map/'manifest.json')
    _checked(source_map/'native_geometry.npz', source_manifest['native_geometry_sha256'])
    with np.load(source_map/'native_geometry.npz') as z:
        occupied, free, _ = planning_geometry(z)
    with np.load(source_map/'observed_surface.npz') as z:
        cloud = z['xyz'].copy(); rgb = z['rgb'].astype(float)/255
    from scipy.spatial import cKDTree
    cloud_tree = cKDTree(cloud)
    color_index = {qid: PALETTE[i] for i, qid in enumerate(queries)}
    ordered = hero_keys+[key for key in candidates if key not in hero_keys]
    for serial, key in enumerate(ordered, 1):
        q, c, audit = candidates[key]; item = audit['selected']; frame = item['frame']
        im = public(frame['rgb']); mask = read_mask(item, q['domain'])
        means, cov = candidate_geometry[c['geometry']]; color = color_index[key[0]]
        fig = plt.figure(figsize=(16, 10))
        grid = fig.add_gridspec(2, 4, width_ratios=[1.3, 1.3, 1, 1], height_ratios=[1.5, 1],
                               left=.035, right=.98, bottom=.11, top=.89, hspace=.32, wspace=.30)
        original = fig.add_subplot(grid[0, :2])
        panel(original, im, f"(a) Full RGB | source frame {frame['source_frame_id']} | {frame['elapsed_s']:.1f}s")
        za = fig.add_subplot(grid[0, 2]); ma = fig.add_subplot(grid[0, 3]); pa = fig.add_subplot(grid[1, 2])
        if mask is not None:
            fig.canvas.draw()
            ratio = za.get_window_extent().width/original.get_window_extent().width
            box = external_roi(bounds(mask), im.shape, panel_width_ratio=ratio)
            x0, y0, x1, y1 = box
            panel(za, im[y0:y1, x0:x1], '(b) External RGB crop')
            tinted = tint_mask(im, mask, np.asarray(to_rgb(color))*255)
            panel(ma, tinted[y0:y1, x0:x1], '(c) Cached 2D mask')
            local = mask[y0:y1, x0:x1]
            contours, _ = cv2.findContours(local.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                line = contour[:, 0]
                if len(line) >= 3:
                    ma.plot(*np.vstack([line, line[0]]).T, color=color, lw=1.)
            # A small outline indicates ROI; original pixels remain otherwise untouched.
            original.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, ec=color, lw=1.1))
            over = projection(im.copy(), means, cov, np.asarray(frame['world_from_camera']),
                              np.asarray(profile['profiles'][q['domain']]['intrinsics']))
            panel(pa, over[y0:y1, x0:x1], '(d) 2-sigma GMM projection\nNOT a 2D mask')
            fig.canvas.draw()
            zoom = (za.get_window_extent().width/(x1-x0))/(original.get_window_extent().width/im.shape[1])
            # After aspect fitting zoom must also obey the recorded publication bound.
            if zoom > 2.+1e-6:
                raise ValueError('External zoom exceeded the 2x display cap')
            if key in hero_keys and zoom < 1.05:
                raise ValueError('Main example was cropped, but not actually enlarged')
            za.set_title(f'(b) RGB detail | {zoom:.2f}x', loc='left', pad=8)
            ma.set_title(f'(c) 2D mask | {zoom:.2f}x', loc='left', pad=8)
            if any(original.get_position().overlaps(a.get_position()) for a in [za, ma, pa]):
                raise ValueError('External zoom covers the full RGB panel')
            layout_audit.append(dict(query_id=key[0], rank=key[1], roi=box, magnification=float(zoom),
                                     original_axes=list(original.get_position().bounds),
                                     crop_axes=list(za.get_position().bounds), mask_axes=list(ma.get_position().bounds),
                                     source_image_unchanged=True, no_inset=True))
        else:
            for ax in [za, ma, pa]:
                ax.axis('off'); ax.text(.03, .5, 'No verified mask link.\nNo synthetic outline substituted.', va='center', fontsize=9)

        # Same coordinates, two distinct map layers: measured context vs object support.
        a_rgb = fig.add_subplot(grid[1, 0], projection='3d')
        a_gmm = fig.add_subplot(grid[1, 1], projection='3d')
        center = np.median(means, axis=0)
        lo = np.maximum(means.min(0)-.65, center-3.)
        hi = np.minimum(means.max(0)+.65, center+3.)
        local_ids = np.asarray(cloud_tree.query_ball_point((lo+hi)/2, float(np.linalg.norm(hi-lo)/2)), int)
        local_ids = local_ids[np.all((cloud[local_ids] >= lo) & (cloud[local_ids] <= hi), axis=1)]
        local_ids = local_ids[sample_ids(len(local_ids), 10000)]
        a_rgb.scatter(*cloud[local_ids].T, c=rgb[local_ids], s=1, alpha=.5, rasterized=True)
        a_gmm.scatter(*cloud[local_ids].T, c=rgb[local_ids], s=.5, alpha=.12, rasterized=True)
        local_occ = np.flatnonzero(np.all((occupied['means'] >= lo) & (occupied['means'] <= hi), axis=1))
        local_occ = local_occ[sample_ids(len(local_occ), 400)]
        appearance, _ = rgb_for_means(occupied['means'][local_occ], cloud[local_ids], rgb[local_ids]) if len(local_ids) else (np.full((len(local_occ),3),.6), None)
        filled_ellipsoids(a_gmm, occupied['means'][local_occ], occupied['covariances'][local_occ], appearance, maximum=400, alpha=.3)
        filled_ellipsoids(a_gmm, means, cov, color, maximum=1000, alpha=.85)
        ff = np.flatnonzero(np.all((free['means'] >= lo) & (free['means'] <= hi), axis=1))
        wire(a_gmm, free['means'][ff], free['covariances'][ff], color='#6286ac', sigma=3, maximum=25, alpha=.16)
        for ax in [a_rgb, a_gmm]:
            axes3(ax, lo, hi, elev=23, azim=-60); ax.tick_params(labelsize=6, pad=0)
            ax.set_xlabel('x [m]', fontsize=7); ax.set_ylabel('y [m]', fontsize=7); ax.set_zlabel('z up [m]', fontsize=7)
        a_rgb.set_title('(e) Measured RGB-D context', fontsize=9)
        a_gmm.set_title(f'(f) Native geometry + target GMM\n{len(means)} target supports; blue = free', fontsize=9)
        route = fig.add_subplot(grid[1, 3]); low = cloud[:, 2] < 1.8
        background(route, cloud[low], rgb[low], maximum=30000, alpha=.35)
        task = old_tasks[(key[0], 'object_approach')]
        if (key[0], 'object_approach') in curves:
            curve_plot(route, curves[(key[0], 'object_approach')], color, label=f"Accepted route -> ID {task['object_id']}")
        route.legend(fontsize=6, loc='best'); route.set_title('(g) Full route\nOriginal capture start', fontsize=9)
        route.tick_params(labelsize=7); route.set_xlabel('scene -world y [m]', fontsize=8); route.set_ylabel('world x [m]', fontsize=8)
        top = 'MAIN EXAMPLE' if key in hero_keys else 'CONTROL / AUDIT'
        fig.suptitle(f"{LABELS[key[0]]}   |   {top}   |   retrieval rank {c['rank']}, ID {c['object_id']}, cosine {c['cosine']:.3f}",
                     fontsize=15, weight='bold', y=.975)
        fig.text(.035, .92, f"Text: {q['text']}   |   {item['link']}", fontsize=10, color='#344d60')
        row = next(r for r in rows if r['seed'] == 0 and r['query_id'] == key[0] and r['arrival_policy'] == 'object_approach')
        foot = f"Resident retrieval: {bench['per_query'][key[0]]['total_s']['mean']*1000:.2f} ms mean; approach plan: {row['elapsed_s']:.2f} s / {row['path_length_m']:.2f} m. "
        footer(fig, foot+'\n'+REVIEWS[key[0]]+'\n2D masks are frozen frontend observations, not Gaussian rendering or GT. Crop is external; people redacted before cropping.')
        save(fig, f'{serial:02d}_target_{key[0]}_rank{key[1]}')

    # A quantitative page, not metrics hidden only inside JSON.
    headline = [
        ['Complete saved map readout', f"{inventory['unique_serialized_bytes']:,} B / {inventory['unique_serialized_bytes']/1e6:.2f} MB", 'Geometry + both domains identity/language; not resumable state'],
        ['Native occupied / free geometry', f"{inventory['group_bytes']['native_geometry']/1e6:.2f} MB", f"{len(occupied['means']):,} occupied / {len(free['means']):,} free"],
        ['Geometry-only map construction', f"{atlas['native_geometry_performance']['elapsed_s']:.2f} s / {atlas['native_geometry_performance']['fps']:.2f} FPS", '2806 frames; excludes segmentation, poses, language'],
        ['Complete indoor mapper', f"{atlas['mapping_resources']['indoor']['elapsed_s']:.2f} s / {atlas['mapping_resources']['indoor']['end_to_end_fps']:.3f} FPS", '1009 frames; historical pipeline, runtime TSDF identity retained'],
        ['Complete outdoor mapper', f"{atlas['mapping_resources']['outdoor']['wall_timing']['run_wall_s_until_manifest_write']:.2f} s", '1797 frames; enclosing wall, excludes pose recovery'],
        ['Outdoor resident retrieval mean / P95', f"{bench['per_domain']['outdoor']['total_s']['mean']*1000:.2f} / {bench['per_domain']['outdoor']['total_s']['p95']*1000:.2f} ms", '72 queries incl. text encoding + full object ranking'],
        ['Indoor resident retrieval mean / P95', f"{bench['per_domain']['indoor']['total_s']['mean']*1000:.2f} / {bench['per_domain']['indoor']['total_s']['p95']*1000:.2f} ms", '9 queries incl. text encoding + full object ranking'],
        ['Outdoor fixed-endpoint plan mean / P95', f"{nav['aggregate']['outdoor_query_s']['mean']:.3f} / {nav['aggregate']['outdoor_query_s']['p95']:.3f} s", '16 seed0 tasks; includes query + independent acceptance'],
        ['One-time planning map preparation', f"{nav['aggregate']['setup_s']:.3f} s", 'Once per process; not hidden in the warm query'],
        ['Accepted estimated-map curves', f"{nav['aggregate']['successes']} / {nav['aggregate']['tasks']}", '18 endpoints x seeds 0/1/2; not physical robot execution'],
        ['Outdoor accepted path length', f"{np.mean([r['path_length_m'] for r in outside]):.2f} m mean", 'Same accepted endpoints; not a shortest-path proof'],
        ['Planner worker peak RSS / Torch allocated', f"{nav['aggregate']['peak_worker_rss_bytes']/2**30:.3f} / {nav['aggregate']['peak_torch_allocated_bytes']/2**30:.3f} GiB", 'Includes preprocessing; not concurrent full-system peak'],
    ]
    fig, ax = plt.subplots(figsize=(17, 9)); ax.axis('off')
    table = ax.table(cellText=headline, colLabels=['Measurement', 'Observed value', 'Scope / exclusions'], cellLoc='left',
                     colWidths=[.30, .26, .44], bbox=[0, .08, 1, .85])
    table.auto_set_font_size(False); table.set_fontsize(9)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('#d8e0e6'); cell.set_facecolor('#e4edf3' if r == 0 else ('#f5f8fa' if r % 2 else 'white'))
    fig.suptitle('Real-capture measurements — exact file bytes and instrumented boundaries', fontsize=18, weight='bold')
    footer(fig, 'MB = 1,000,000 bytes. Original frozen recordings reused; no new mapping / visual encoding / navigation run. Single environment: no scene CI or IoU/AP without GT.')
    fig.subplots_adjust(left=.025, right=.975); save(fig, '11_complete_resource_table')

    fig, axes = plt.subplots(1, 3, figsize=(16, 7))
    labels = ['Native\ngeometry', 'Indoor query\ninputs', 'Outdoor query\ninputs']
    axes[0].bar(labels, [inventory['group_bytes'][k]/1e6 for k in ['native_geometry','indoor_query_inputs','outdoor_query_inputs']], color=PALETTE[:3])
    axes[0].set(ylabel='serialized MB', title='Complete map readout = 81.30 MB')
    axes[1].bar(['Indoor', 'Outdoor'], [bench['per_domain'][d]['total_s']['mean']*1000 for d in ['indoor', 'outdoor']], color=PALETTE[:2])
    axes[1].set(ylabel='milliseconds', title='Resident text + object ranking')
    times = nav['aggregate']['outdoor_phase_s']; keys = ['times_astar','times_collision_set','times_polytope','times_opt']
    axes[2].bar(['A*','Candidate\ncollisions','Polytopes','Optimize'], [times[k]['mean'] for k in keys], color=PALETTE[:4])
    axes[2].set(ylabel='seconds', title='Outdoor query phase means')
    for ax in axes:
        ax.grid(axis='y', alpha=.15); ax.spines['right'].set_visible(False); ax.spines['top'].set_visible(False)
    fig.suptitle('Storage / retrieval / navigation: different units and scopes', fontsize=17, weight='bold')
    fig.subplots_adjust(left=.06, right=.98, wspace=.35, bottom=.16, top=.85)
    footer(fig, 'SOCP solve is nested in optimization (not added twice). Full query includes additional setup/acceptance overhead; map preprocessing reported separately.')
    save(fig, '12_resource_breakdown')

    # All texts and BOTH arrival policies, not only the clearer hero examples.
    fig, ax = plt.subplots(figsize=(17, 10)); ax.axis('off'); task_table = []
    for qid, q in queries.items():
        t = bench['per_query'][qid]['total_s']; c = q['candidates'][0]
        for policy in ['observed_viewpoint', 'object_approach']:
            r = next(r for r in rows if r['query_id']==qid and r['arrival_policy']==policy and r['seed']==0)
            task_table.append([qid, f"{c['object_id']} / {c['cosine']:.3f}", f"{t['mean']*1000:.2f} / {t['p95']*1000:.2f}",
                               policy.replace('observed_viewpoint', 'view').replace('object_approach', 'approach'),
                               old_tasks[(qid,policy)]['object_id'], f"{r['elapsed_s']:.3f}", f"{r.get('path_length_m',float('nan')):.2f}"])
    table = ax.table(cellText=task_table, colLabels=['Query', 'Top1 ID / cosine', 'Retrieval mean/P95 ms',
                      'Arrival', 'Actual goal ID', 'Plan s', 'Path m'], cellLoc='left',
                      colWidths=[.20,.15,.19,.12,.13,.10,.11], bbox=[0,.04,1,.91])
    table.auto_set_font_size(False); table.set_fontsize(9)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('#d8e0e6'); cell.set_facecolor('#e4edf3' if r==0 else ('#f5f8fa' if r%2 else 'white'))
    fig.suptitle('Complete nine-query / eighteen-endpoint table (seed 0)', fontsize=18, weight='bold')
    footer(fig, 'All three seeds / 54 attempts in CSV and JSON; semantic identity not confirmed by GT. Different goal IDs are recorded fallbacks, not silent top-1 successes.')
    fig.subplots_adjust(left=.025,right=.975); save(fig,'13_all_queries_and_arrivals')

    fig, ax = plt.subplots(figsize=(17, 8)); ax.axis('off')
    names = {'native_geometry':'Native occupied/free', 'indoor_query_inputs':'Indoor identity/language', 'outdoor_query_inputs':'Outdoor identity/language'}
    inventory_table = [[names[r['group']], Path(r['path']).name, f"{r['bytes']:,}", r['sha256'][:20]+'...'] for r in inventory['files']]
    table=ax.table(cellText=inventory_table, colLabels=['Map subsystem','Actual saved file','Bytes','SHA256 prefix'],
                   cellLoc='left',colWidths=[.23,.35,.15,.27],bbox=[0,.18,1,.70])
    table.auto_set_font_size(False);table.set_fontsize(10)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor('#d8e0e6');cell.set_facecolor('#e4edf3' if r==0 else ('#f5f8fa' if r%2 else 'white'))
    fig.suptitle('Complete standard saved-map readout: 81,297,705 actual bytes',fontsize=18,weight='bold')
    footer(fig,'Exact paths, full SHA256 and inode de-duplication in metrics.json. Not log folders or a resumable mapper; no same-capture baseline saved map exists.')
    fig.subplots_adjust(left=.025,right=.975);save(fig,'14_saved_map_file_inventory')

    # Explicitly distinguish a displayed sample from the dense stored map.
    fig=plt.figure(figsize=(17,9)); ax=fig.add_subplot(121,projection='3d'); ga=fig.add_subplot(122,projection='3d')
    display=sample_ids(len(cloud),65000);ax.scatter(*cloud[display].T,c=rgb[display],s=.4,alpha=.45,rasterized=True)
    oi=sample_ids(len(occupied['means']),5000);color,_=rgb_for_means(occupied['means'][oi],cloud,rgb)
    filled_ellipsoids(ga,occupied['means'][oi],occupied['covariances'][oi],color,maximum=5000,alpha=.55)
    fi=sample_ids(len(free['means']),600)
    wire(ga,free['means'][fi],free['covariances'][fi],color='#467daf',sigma=3,maximum=600,alpha=.18)
    lower=cloud.min(0);upper=cloud.max(0)
    for a in [ax,ga]: axes3(a,lower,upper,elev=52,azim=-58)
    ax.set_title('Measured RGB-D point cloud: unchanged display context',fontsize=12)
    ga.set_title(f"Native occupied / free: {len(occupied['means']):,} / {len(free['means']):,} stored",fontsize=12)
    fig.suptitle('One shared coordinate frame; complete native geometry, sampled only for drawing',fontsize=17,weight='bold')
    footer(fig,'Rendering: 5,000 appearance-colored occupied + 600 blue free supports, not a sparse reconstruction or refit. Free has no semantic labels or language.\nNative source is unchanged; planner still uses the previously documented 382-component reversible collision overlay.')
    fig.subplots_adjust(left=.02,right=.98,bottom=.10,top=.9,wspace=.1);save(fig,'15_native_occupied_free_scene')
    pdf.close()

    metrics = dict(schema='go2w_clear_rgb_evidence_v1', all_frozen_queries=list(queries),
                   visualization_only=True, geometry_changed=False, labels_changed=False,
                   retrieval_changed=False, navigation_changed=False,
                   standard_map_inventory=inventory, retrieval_benchmark=bench,
                   native_geometry_performance=atlas['native_geometry_performance'],
                   mapping_resources=atlas['mapping_resources'], navigation=nav['aggregate'],
                   navigation_rows=rows, per_query_retrieval=bench['per_query'],
                   per_query_navigation_ids={qid:{p:int(old_tasks[(qid,p)]['object_id']) for p in ['object_approach','observed_viewpoint']} for qid in queries},
                   curve_certificate_reuse=path_receipts, rgb_redaction=public.receipts,
                   input_sha256=sources, display_layout=layout_audit,
                   single_environment_no_scene_ci=True, no_semantic_ground_truth=True)
    environment = dict(python=sys.version, platform=platform.platform(), numpy=np.__version__,
                       opencv=cv2.__version__, matplotlib=matplotlib.__version__,
                       integration_base_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                       renderer_sha256=sha256(__file__), runner_sha256=sha256('scripts/report-go2w-clear-targets.py'),
                       device='CPU only (privacy detector and plotting); no GPU job or mapping/semantic inference',
                       upstream_and_checkpoint_provenance='Inherited unchanged benchmark and navigation source manifests in metrics.json')
    atomic_json(out/'software_environment.json', environment)
    atomic_json(out/'metrics.json', metrics); atomic_json(out/'view_selection.json', view_audit)
    atomic_json(out/'config.resolved.json', dict(root=str(root), native_report=str(native_report), atlas_report=str(atlas_report),
                hero_keys=[list(k) for k in hero_keys], maximum_zoom=2., minimum_main_example_zoom=1.05,
                mask_alpha=.28, minimum_roi_width=128, crop_shape='adaptive, not forced landscape',
                policy='Rank display witnesses by area * 8px border-truncation factor * sqrt(frontend score) * capped focus; tie frame ID. Never changes text/object ranking.',
                outside_original_only=True, no_mapping_or_semantic_inference=True, cpu_privacy_detector_only=True,
                qualitative_examples_not_accuracy=True, source_sha256=sha256(__file__)))
    cols = ['query_id','domain','rank1_id','cosine','retrieval_mean_ms','retrieval_p95_ms','arrival','arrival_id','seed','status','planning_s','path_length_m']
    with (out/'query_task_metrics.csv').open('w') as stream:
        writer=csv.DictWriter(stream, fieldnames=cols, lineterminator='\n'); writer.writeheader()
        for r in rows:
            q=queries[r['query_id']]; c=q['candidates'][0]; t=bench['per_query'][r['query_id']]['total_s']
            writer.writerow(dict(query_id=r['query_id'], domain=q['domain'], rank1_id=c['object_id'], cosine=c['cosine'],
                retrieval_mean_ms=t['mean']*1000, retrieval_p95_ms=t['p95']*1000, arrival=r['arrival_policy'],
                arrival_id=old_tasks[(r['query_id'],r['arrival_policy'])]['object_id'], seed=r['seed'], status=r['status'],
                planning_s=r['elapsed_s'], path_length_m=r.get('path_length_m')))
    lines = ['# 真实采集：清晰 RGB 检索证据与完整资源指标', '',
             '[完整PDF](clear_rgb_targets_and_metrics.pdf) · [可视化图库](index.html) · [完整指标JSON](metrics.json) · [54项任务CSV](query_task_metrics.csv) · [逐帧掩码/视角审计](view_selection.json)', '',
             '## 展示做了什么改进', '',
             '- 主展示改用蓝门清晰观测帧、长椅、白色停放车辆、树干、花箱。完整原图单独占大面板，放大窗全部在图外，实际显示倍率不超过2倍；不做超分辨率或生成式补全。',
             '- 室外通过实际 `online_instance_timing.json` 的 `entity_id -> track_id` 对回原缓存 FastSAM 掩码，不再仅凭三维质心选择视角。二维掩码/黄色GMM投影/三维椭球分开展示，不能把二维mask当成高斯渲染或GT。',
             '- 蓝门使用保存的OVI选帧框与CropFormer区域做空间匹配；这不是经过证明的2D区域到最终ID谱系。该限制写在图和审计中，不将其伪装成精确实例mask。',
             '- 展示选择只改变照片，不改变任何文本、top3、语义、几何、站位、轨迹或指标。9个原查询全部保留；自行车另加明确标注的rank2补充，亭柱/衣物等弱结果保留。',
             '- 图中的路线可能导航至rank2候选，必须读路线实际ID，不把top1照片冒充实际到达对象。人体在裁剪前自动模糊，非人工完整隐私保证。', '',
             '## 当前真实场景指标（复用已验证记录，不重新跑长实验）', '',
             '| 指标 | 数值 | 口径 |', '|---|---:|---|']
    for name, value, scope in headline:
        lines.append(f'| {name} | {value} | {scope} |')
    lines += ['', '81.30 MB 的确切值是 **81,297,705 字节**：31,039,344 原生occupied/free几何 + 31,038,331室内身份/语义读出输入 + 19,220,030室外身份/语义读出输入。只统计当前实际保存的完整标准地图读出文件，不包含原始RGB-D、权重、日志、绘图点云或历史回放状态；也不是完整可续建mapper。规划辅助栅格483,193字节另列，不冒充地图大小。', '',
              '检索为编码器常驻、实际文本编码+对象合法性/归一化/排序；室外8文本×9次、室内蓝门×9次，seeds0/1/2。排除权重加载、RGB证据扫描与图像导出。原8查询完整导出流程30.315秒另见旧报告，不能把它和单次常驻查询混用。', '',
              '完整室外建图历史记录：1797帧，处理时间求和4585.988秒，入口到manifest完成4767.880秒；不是仅几何18.02 FPS。室内1009帧7573.293秒，端到端约0.133 FPS。原始位姿重估不在这些时间内；历史并行运行，不能把不同范围时间相加声称新端到端指标。', '',
              '## 全部文本与逐目标导航（seed 0；三种子54项见CSV）', '',
              '| 文本 | top1 ID / cosine | 检索mean/P95 ms | approach实际ID | approach耗时s / 路长m |', '|---|---:|---:|---:|---:|']
    for qid, q in queries.items():
        c=q['candidates'][0]; t=bench['per_query'][qid]['total_s']
        r=next(r for r in rows if r['query_id']==qid and r['arrival_policy']=='object_approach' and r['seed']==0)
        lines.append(f"| {q['text']} | {c['object_id']} / {c['cosine']:.3f} | {t['mean']*1000:.2f} / {t['p95']*1000:.2f} | {old_tasks[(qid,'object_approach')]['object_id']} | {r['elapsed_s']:.3f} / {r['path_length_m']:.2f} |")
    lines += ['', '## 不可混淆的限制', '',
              '54/54是18个固定端点×3种子的估计地图连续几何验收，不是54次真实机器人执行，也不是语义准确率；只含一个物理环境，不给虚构的scene bootstrap CI或IoU/AP。半径0.13m球不是整狗实测包络。仍继承382组件可撤回collision overlay；没有因此声称完整原生后验全部都能安全通过。', '',
              '同一真实采集没有OVI/RayFronts完整地图基线，大小对比必须记N/A，不拿Replica/ScanNet的数字顶替。完整标准地图文件和SHA在JSON逐文件列出。灰色/彩色本地native几何、目标实例支持、蓝色free有不同来源并明确标注；只对occupied对象绘语义色，free没有实例/语言。', '',
              '规划均值7.43s不是实时控制频率；27.27s预处理没有隐藏。0.791s SOCP是0.984s优化的子项，不能二者相加；全查询还含组装和独立验收开销。peak Torch allocated不是整卡VRAM或系统同步峰值。', '',
              '## 复现（CPU，只读取已冻结结果）', '', '```bash',
              "CUDA_VISIBLE_DEVICES='' PYTHONPATH=src python scripts/report-go2w-clear-targets.py --work /runs/NEW-clear-targets --publish-dir /runs/NEW-clear-targets-public", '```', '',
              '原始完整结果：[native-ramp三种子规划](../real_capture_native_ramp_20261109/README.md) · [旧语义交互椭球图册](../real_capture_paper_atlas_20261109/README.md)。本轮不运行建图、语义网络或规划；只进行CPU隐私模糊与绘图。']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Real capture: RGB, masks, Gaussian support and metrics</title><style>body{max-width:1700px;margin:30px auto;font-family:system-ui;background:#f0f3f6;color:#193246}h1,p{padding:0 18px}figure{margin:30px 0;background:white;padding:12px;border-radius:12px}img{width:100%;height:auto}figcaption{padding:8px;font-size:16px}a{color:#13628a}</style><h1>真实采集：清晰RGB / 外置放大 / 掩码 / 椭球 / 资源指标</h1><p><a href="clear_rgb_targets_and_metrics.pdf">完整PDF</a> | <a href="README.md">完整说明</a> | <a href="query_task_metrics.csv">54项逐任务指标</a> | <a href="metrics.json">原始指标</a> | <a href="view_selection.json">掩码与视角审计</a></p><p>Only display witnesses changed. All nine queries retained. Frontend masks are not Gaussian rendering or GT. Click a figure for full-size inspection.</p>'+''.join('<figure><a href="'+html.escape(n)+'"><img loading="lazy" src="'+html.escape(n)+'"></a><figcaption>'+html.escape(n)+'</figcaption></figure>' for n in images))
    atomic_json(out/'publication_manifest.json', dict(images=images, input_sha256=sources, raw_work=str(work),
                curve_hashes_checked=len(path_receipts), mask_source='cached frontend only; no new segmentation',
                files={p.name:dict(bytes=p.stat().st_size, sha256=sha256(p)) for p in sorted(out.iterdir()) if p.is_file()}))
    # Publish only after complete integrity checks and successful page rendering.
    shutil.copytree(out, publish)
    print(json.dumps(dict(published=str(publish), figures=len(images), views=len(view_audit), curves=len(path_receipts),
                          map_bytes=inventory['unique_serialized_bytes']), indent=2))
