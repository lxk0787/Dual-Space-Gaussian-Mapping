# FOCI SO(3) extension

Upstream: https://github.com/leggedrobotics/foci

Apply both numbered patches in order with `git am` to baseline `79d8ddc3b9461aa3ab88b5d5c9669c73af4f610c`.
Development branch: `gmmap/so3-single-ellipsoid-v1`, commit `714c4ba`.

MIT upstream code retained. This is a full planner-core SO(3) extension, NOT the unmodified paper evaluation. It depends on this integration repository's `src/gmmapro/navigation` through `PYTHONPATH=src`. Existing upstream main is preserved.

Test environment: `/data/external/navigation_benchmarks/foci-env/bin/python -m pytest -q tests/test_navigation_official_so3.py`.
See `docs/94_官方FOCI与Splat完整SO3迁移.md` for exact changes and reproduction.
Patch 2 adds directional continuous free certificates, an occupied-only paired initializer, strict acceptable constraint tolerance, and full-coverage gating of the hard-free optimization problem. Partial coverage keeps the original objective/feasible set. See docs/95 for the failed partial-field ablation and timing accounting.
