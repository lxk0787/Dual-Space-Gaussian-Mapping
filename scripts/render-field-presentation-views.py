#!/usr/bin/env python3
"""Readable geometry-only axis selection; no prediction or evaluation changes."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np

from gmmapro.outdoor.field_replay import atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'scripts/report-field-final-visual-summary.py'
spec = importlib.util.spec_from_file_location('validated_visuals', SOURCE)
v = importlib.util.module_from_spec(spec); spec.loader.exec_module(v)


def plane_axes(xyz):
    points = np.asarray(xyz)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        raise ValueError('no finite geometry for presentation')
    extent = np.ptp(points, axis=0)
    # Sort ties by axis index; retain original world axis directions, no reflection.
    return tuple(sorted(sorted(range(3), key=lambda i: (-extent[i], i))[:2]))


def axes_labels(ax, dims):
    ax.set_aspect('equal')
    ax.set_xlabel('world '+ 'xyz'[dims[0]]+' (m)')
    ax.set_ylabel('world '+ 'xyz'[dims[1]]+' (m)')


def packet_axes(packets):
    return plane_axes(np.concatenate([p['query_xyz'] for p in packets], axis=0))


def label_colors(values, colors):
    # Off-taxonomy predictions remain incorrect; do not coerce them to a GT class.
    return [colors.get(int(value), (.2, .2, .2, 1.)) for value in values]


def build(args):
    manifest = v.read(args.visual/'manifest.json')
    if manifest['status'] != 'complete':
        raise ValueError('validated visual manifest required')
    args.output.mkdir(parents=True, exist_ok=False)
    sources = {str(args.visual/'manifest.json'): digest(args.visual/'manifest.json'), str(SOURCE): digest(SOURCE)}
    def checked_npz(path, expected):
        path = Path(path)
        if digest(path) != expected:
            raise ValueError('changed source: '+str(path))
        sources[str(path)] = expected
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}
    plt = v.plotting()
    from matplotlib.patches import Ellipse, Patch
    plane_records = []
    receipts = manifest['ellipsoid_receipts']
    fig, axes = plt.subplots(2, len(receipts), figsize=(7*len(receipts), 12), squeeze=False)
    for col, receipt in enumerate(receipts):
        data = checked_npz(receipt['path'], receipt['sha256'])
        means, cov, free = data['means'], data['covariances'], data['is_free'].astype(bool)
        dims = plane_axes(means); points = means[:, dims]
        occupied = np.flatnonzero(~free)
        if not len(occupied):
            raise ValueError('occupied geometry required for local window')
        median = np.median(points[occupied], axis=0)
        anchor = occupied[np.argmin(np.sum((points[occupied]-median)**2, axis=1))]
        center = points[anchor]; local = np.flatnonzero(np.all(np.abs(points-center) <= 15., axis=1))
        selections = (v.balanced_indices(free, 1800), local[v.balanced_indices(free[local], 1800)])
        for row, indices in enumerate(selections):
            ax = axes[row, col]
            for i in indices:
                values, vectors = np.linalg.eigh(cov[i][np.ix_(dims, dims)])
                values = np.maximum(values, 0)
                angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
                ax.add_patch(Ellipse(points[i], 4*np.sqrt(values[1]), 4*np.sqrt(values[0]),
                    angle=angle, fill=False, lw=.45 if row else .35,
                    alpha=.6, color='#3b9ab2' if free[i] else '#e67e22'))
            if row:
                ax.set_xlim(center[0]-15, center[0]+15); ax.set_ylim(center[1]-15, center[1]+15)
            else:
                lo, hi = points.min(0), points.max(0); pad = np.maximum((hi-lo)*.02, .5)
                ax.set_xlim(lo[0]-pad[0], hi[0]+pad[0]); ax.set_ylim(lo[1]-pad[1], hi[1]+pad[1])
            axes_labels(ax, dims)
            ax.set_title(receipt['scene']+(' / full extent' if row == 0 else ' / fixed 30 m local window'))
        plane_records.append(dict(scene=receipt['scene'],axes=list(dims),local_center=center.tolist(),
            local_half_extent_m=15, displayed=[len(i) for i in selections]))
    fig.suptitle('Occupied (orange) / free (blue), 2-sigma geometry subsample; original world coordinates')
    fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(args.output/'ellipsoids_global_local.png', dpi=160); plt.close(fig)
    for receipt in manifest['strict_qualitative_receipts']:
        packets = [checked_npz(r['path'], r['sha256']) for r in receipt['packets']]
        dims = packet_axes(packets)
        tax, _, _ = v.taxonomy(receipt['dataset'])
        ids = [0, *sorted(tax)]; cmap = plt.get_cmap('tab20', len(ids)); colors = {k: cmap(i) for i, k in enumerate(ids)}
        fig, axes = plt.subplots(5, 3, figsize=(16, 18), squeeze=False)
        for col, (packet, frame) in enumerate(zip(packets, receipt['frames'])):
            predictions = {}
            for method in receipt['methods']:
                r = next(p for p in method['predictions'] if p['frame'] == frame)
                predictions[method['method']] = checked_npz(r['path'], r['sha256'])['semantic']
            xyz, gt, _, keep, _ = v.strict_qualitative_mask(receipt['dataset'], packet, predictions['selected'])
            candidates = np.flatnonzero(keep); sample = candidates[::max(1, len(candidates)//30000)]
            xy = xyz[sample][:, dims]; labels = [gt[sample]]
            for name in ('OVI', 'RayFronts', 'selected'):
                _, _, pred, other, _ = v.strict_qualitative_mask(receipt['dataset'], packet, predictions[name])
                if not np.array_equal(keep, other):
                    raise ValueError('method-dependent support')
                labels.append(pred[sample])
            for row, (name, values) in enumerate(zip(('GT', 'OVI native', 'RayFronts CC26', 'Selected R native'), labels)):
                axes[row,col].scatter(xy[:,0], xy[:,1], s=.4, c=label_colors(values, colors))
                axes[row,col].set_title(name+' / frame '+str(frame))
            correct = labels[-1] == labels[0]
            axes[4,col].scatter(xy[:,0], xy[:,1], s=.4, c=np.where(correct[:,None],[.1,.65,.25],[.85,.15,.15]))
            axes[4,col].set_title('Selected correct / incorrect')
            for ax in axes[:,col]:
                axes_labels(ax, dims)
        fig.legend(handles=[Patch(color=colors[k], label='unknown' if k == 0 else tax[k]) for k in ids]
            +[Patch(color=(.2,.2,.2,1.),label='off-taxonomy prediction')],
            loc='lower center', ncol=7, fontsize=8)
        fig.suptitle(receipt['scene']+' / fixed first, middle, last / unchanged strict evaluation mask')
        fig.tight_layout(rect=(0, .07, 1, .96)); fig.savefig(args.output/(receipt['scene']+'.png'), dpi=160); plt.close(fig)
        plane_records.append(dict(scene=receipt['scene'],axes=list(dims),frames=receipt['frames'],scope='strict qualitative'))
    atomic_json(args.output/'manifest.json', dict(status='complete',source_hashes=sources,
        script_sha256=digest(Path(__file__)),axis_policy='two largest geometry extents; fixed original axis directions; no GT/prediction scoring',
        planes=plane_records,query_sigma_unchanged=3,display_sigma=2,
        outputs={p.name: digest(p) for p in args.output.iterdir() if p.is_file()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--visual', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    build(parser.parse_args())
