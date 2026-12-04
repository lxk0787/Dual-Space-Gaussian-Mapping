# Splat-Nav SO(3) extension

Upstream: https://github.com/chengine/splatnav

Apply numbered patches in order with `git am` to baseline `e996e229daca4e25703a13243541371290a6f7f8`.
Development branch: `gmmap/so3-single-ellipsoid-v1`. Patches 1–2 reproduce `42a06df`.

MIT upstream code retained. Uses official collision set, ellipsoid intersection/decomposition and Bezier matrices, extended to pose-valued initialization and convex rotating-body support constraints. NOT unmodified paper results. Depends on integration `PYTHONPATH=src`.

Test environment: `/data/external/navigation_benchmarks/splatplan-env/bin/python -m pytest -q tests/test_navigation_official_so3.py`.
Pre-existing upstream tracked bytecode modifications are excluded from this patch.
Patch 2 replaces the translation-radius ball with directional Bezier rotating-support certificates and uses exactly the same occupied-only initializer as the baseline.
Patch 3 adds optional piecewise floor/tread center-support regions for the 2026-10-28 two-storey benchmark. It does not change the 27 unconstrained workspace scenes; all planners receive the same support-volume task constraint. This is nominal body support, not articulated quadruped dynamics.
