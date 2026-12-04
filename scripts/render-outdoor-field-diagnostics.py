#!/usr/bin/env python3
"""Deterministic engineering figures, not selected best-case accuracy examples."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Patch
import numpy as np

from gmmapro.outdoor.field_replay import atomic_json, digest


def sample(indices, maximum):
    return indices[np.linspace(0, len(indices)-1, min(len(indices), maximum), dtype=int)] if len(indices) else indices


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture', type=Path, required=True)
    p.add_argument('--field', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if json.loads((a.field/'manifest.json').read_text()).get('status') != 'complete':
        raise ValueError('figures require a completed field replay')
    a.output.mkdir(parents=True, exist_ok=True)
    native = a.capture/'raw_predictions/gmmap_ellipsoids.npz'
    modes = a.field/'field_map/field_modes.npz'
    timing_path = a.field/'frame_timing.json'
    with np.load(native, allow_pickle=False) as z:
        mean, cov, free = z['means'], z['covariances'], z['is_free']
    with np.load(modes, allow_pickle=False) as z:
        order = np.argsort(z['ids'], kind='stable')
        local, lc, active = z['means'][order], z['covariance'][order], z['active'][order]
    active_indices = np.flatnonzero(active)
    center = local[active_indices[0]] if len(active_indices) else np.median(mean, axis=0)
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for column, dims in enumerate(([0, 1], [0, 1], [0, 2])):
        for row, (mu, cv) in enumerate(((mean, cov), (local, lc))):
            ax = axes[row, column]
            eligible = np.ones(len(mu), bool)
            if column > 0:
                extent = 2*np.sqrt(np.maximum(0, cv[:, dims, dims]))
                eligible = np.all(np.abs(mu[:, dims]-center[dims]) <= 10+extent, axis=1)
            if row == 0:
                indices = np.r_[sample(np.flatnonzero(eligible & free), 1200),
                                sample(np.flatnonzero(eligible & ~free), 1200)]
            else:
                # Keep every active mode, rather than losing sparse activity
                # in a uniform sample of hundreds of thousands of tentative rows.
                indices = np.r_[sample(np.flatnonzero(eligible & ~active), 600),
                                np.flatnonzero(eligible & active)]
            for index in indices:
                eigen, rotation = np.linalg.eigh(cv[index][np.ix_(dims, dims)])
                eigen = np.maximum(eigen, 0)
                angle = np.degrees(np.arctan2(rotation[1, 1], rotation[0, 1]))
                color = ('#2898ae' if free[index] else '#bc7018') if row == 0 else ('#96239b' if active[index] else '#d4d4d4')
                display_center = mu[index, dims] - (center[dims] if column > 0 else 0)
                ax.add_patch(Ellipse(display_center, 4*np.sqrt(eigen[1]), 4*np.sqrt(eigen[0]),
                    angle=angle, fill=False, linewidth=.45 if row == 1 and active[index] else .2,
                    color=color, alpha=.85 if row == 1 and active[index] else .35))
            if column > 0:
                low, high = [-10, -10], [10, 10]
            else:
                low, high = mean[:, dims].min(0)-2, mean[:, dims].max(0)+2
            ax.set_xlim(low[0], high[0]); ax.set_ylim(low[1], high[1])
            ax.set_aspect('equal', adjustable='box')
            prefix = 'world ' if column == 0 else 'crop-relative world '
            ax.set_xlabel(prefix+'x (m)'); ax.set_ylabel(prefix+('z' if column == 2 else 'y')+' (m)')
            ax.set_title(('native occupied/free' if row == 0 else 'active modes + tentative context')
                         + (' / deterministic 10 m crop' if column > 0 else ' / full route'))
    axes[0, 0].legend(handles=[Patch(color='#bc7018', label='occupied'), Patch(color='#2898ae', label='free')])
    axes[1, 0].legend(handles=[Patch(color='#96239b', label='active'), Patch(color='#d4d4d4', label='tentative sample')])
    fig.suptitle('2-sigma projected ellipsoids; unchanged world axes\nCrop center: smallest active mode ID (not GT/error selected)')
    fig.tight_layout(); fig.savefig(a.output/'ellipsoids.png', dpi=170); plt.close(fig)
    timing = json.loads(timing_path.read_text())
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    for key in ('update_s', 'support_query_s'):
        axes[0].plot([r[key] for r in timing], label=key)
    for key in ('modes', 'tentative'):
        axes[1].plot([r[key] for r in timing], label=key)
    axes[2].plot([r['active'] for r in timing], label='active modes')
    for ax in axes:
        ax.legend(); ax.grid(alpha=.2); ax.set_xlabel('selected frame')
    axes[0].set_ylabel('seconds (cached field only)')
    axes[1].set_ylabel('total / tentative modes'); axes[2].set_ylabel('active modes')
    fig.tight_layout(); fig.savefig(a.output/'timing_lifecycle.png', dpi=170); plt.close(fig)
    atomic_json(a.output/'manifest.json', dict(status='validated_engineering_figures',
        accuracy_claim=False, scene_condition=str(a.field),
        occupied=int((~free).sum()), free=int(free.sum()),
        modes=len(local), active_modes=int(active.sum()), crop_center=center.tolist(),
        display_sigma=2, query_sigma_unchanged=True, world_axes_flipped=False,
        display_coordinates='global first column; centered translation only in crop columns',
        sampling='native <=1200 each occupancy; tentative <=600; all active modes, no GT selection',
        timing_scope='cached field update/decode, not end-to-end FPS',
        source_sha256={str(path):digest(path) for path in (native, modes, timing_path, Path(__file__).resolve())}))


if __name__ == '__main__':
    main()
