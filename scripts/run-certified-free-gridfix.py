#!/usr/bin/env python3
"""Audited baseline-only rerun; retain the original immutable batch.

The pinned PointCloudVoxel computes robot inflation into `non_navigable`,
but path finding reads `non_navigable_grid`. Apply the already-computed
result; do not change the kernel, obstacles, radius, tasks or solver.
"""
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'scripts/run-certified-free-comparison.py'


def install_grid_fix(cls):
    original = cls.create_navigable_grid

    def create(self):
        original(self)
        if not hasattr(self, 'non_navigable'):
            raise RuntimeError('Pinned upstream inflation output is missing')
        self.non_navigable_grid = self.non_navigable

    cls.create_navigable_grid = create


def main():
    spec = importlib.util.spec_from_file_location('comparison_gridfix', BASE)
    batch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch)
    original_hashes = batch.hashes
    original = original_hashes()
    original[str(Path(__file__).resolve().relative_to(ROOT))] = batch.sha(Path(__file__).resolve())
    batch.hashes = lambda: dict(original)
    # Reuse the original driver, launching this wrapper for every worker.
    batch.__file__ = __file__
    batch.METHODS = ['sfc1', 'sfc2', 'nerfnav_gmm']
    if '--worker' in sys.argv:
        from gmmapro.navigation import splatnav_comparison as planners
        sys.path.insert(0, str(planners.UPSTREAM))
        from initialization.grid_utils import PointCloudVoxel
        install_grid_fix(PointCloudVoxel)
        original_planner = planners.make_planner

        def make(*args, **kwargs):
            query = original_planner(*args, **kwargs)
            log = args[-1] if args else kwargs['log']
            log['adaptations'].append('PointCloudVoxel uses its computed robot-inflated grid (upstream attribute mismatch repaired)')
            log['baseline_grid_fix'] = True
            return query

        planners.make_planner = make
    batch.main()


if __name__ == '__main__':
    main()
