# DGMM Free-SOCP objective ablation · 2026-12-06

## Experimental question and frozen settings

The experiment isolates the role of the free-space metric (Eq. (15) in the
2026-12-04 manuscript, `eq:freecost`) from the occupied-face clearance hinge
(Eq. (20), `eq:clearance`) in the full Free-SOCP. The hard feasible domain is
identical for all four objective settings **within each archived request**.

| Variant | Free-space metric | Soft clearance |
|---|---|---|
| Full | $\lambda=0.001$, $W_f=Q_f^{-1}$ | $\delta=0.023$ m, $\beta=100$ |
| w/o $J_f$ | $\lambda=0$ | unchanged |
| w/o $J_c$ | unchanged | $\beta=0$ |
| Isotropic $W_f$ | same center, same $\lambda$, replace active metric by $\operatorname{tr}(W_f)/n\ I_n$ | unchanged |

The isotropic control leaves the native ellipsoid/ellipse and its SOC
constraints untouched. For fixed-height scenes, the active metric is the
horizontal $2\times2$ block; its average inverse-metric eigenvalue is retained,
and the vertical component is unchanged. For stairs the active dimensions
are three. Thus this control isolates directionality from centering strength.
Removing clearance auxiliaries leaves the projected feasible set of control
points unchanged: every originally admissible control vector can be extended
with sufficiently large nonnegative slack variables. The entire set of
occupied planes, workspace and ground/stair support constraints, endpoints,
degree-six Bézier spline, and C3 continuity remain enforced. Solver acceptance
is the original strict Clarabel `Solved` status; no fallback, threshold change
or objective-specific resampling was permitted.

## Actual experiment

All 900 matched-campaign requests from November 6 contain the complete archived
seed path, float32 half-space lists, IDs of assigned free domains, and original
prediction. We reconstructed the exact native conic cell and soft-face metadata
from the hash-verified atlas and archived seed/polytope creation sequence, then
invoked the **unmodified** `SparseFreeSplineEquations.calculate` solver with the
four objective settings. All 900 requests were retained per arm, 3,600 rows in
total. There were 744 distinct archived domains; byte-identical inputs shared a
deterministic optimization result only. We did not rebuild or relabel geometry.
The original sparse solver, metric assembly, ground/support and evaluation
sources are hash-identical to the matched campaign. Later atlas query-index
acceleration is not called during this replay, and its used `ConicFreeCell`
class is verified identical to the archived source.
The solve stage was CPU-only; the independent evaluation stage then read the
original solid assets. Full replay reproduced the original 900/900 success set.
Its maximum difference from the original prediction was 6.868 µm in any
control coordinate, 1.520 µm in arc length, and 0.447 µm in sampled minimum
clearance. The differences do not affect the reported resolution.

All returned splines were verified with the same original continuous
solid/ground-support checker (including the 20 µm endpoint tolerance), and
true Bézier arc length was integrated with 64-point Gauss–Legendre quadrature.
Clearance is sampled unsigned mesh-surface distance minus the 0.23 m spherical
body radius, matching the original table. It is a diagnostic, not a safety
certificate. CPU replay optimizer timings are not resident-map query latency;
they are retained for reproducibility but not compared to the earlier timing
table.

## Results

| Variant | Success (all 900) | Pairwise common success | Δ length (m), mean [95% CI] | Δ minimum clearance (mm), mean [95% CI] |
|---|---:|---:|---:|---:|
| Full | 900 (100.00%) | 900 | 0.000 | 0.000 |
| w/o $J_f$ | 785 (87.22%) | 785 | −0.017 [−0.020, −0.014] | −0.998 [−1.806, −0.355] |
| w/o $J_c$ | 889 (98.78%) | 889 | −0.063 [−0.078, −0.049] | −15.739 [−17.440, −13.858] |
| Isotropic $W_f$ | 900 (100.00%) | 900 | +0.005 [+0.003, +0.006] | +0.077 [−0.308, +0.427] |

Deltas are each variant minus Full, paired within the same scene/seed/task and
averaged within scene then across scenes. The scene-level 95% percentiles use
10,000 bootstrap resamples, RNG seed 0; a repeated planner seed is not an
independent scene. Success is evaluated over all 900 requests, not just a
common-success subset. For direct four-way comparisons, the exact 777 requests
successful in all four variants give macro lengths 37.391, 37.375, 37.328,
37.396 m and minimum clearances 68.328, 67.276, 52.644, 68.337 mm respectively
(Full, w/o metric, w/o clearance, isotropic). These and per-arm, pairwise and
all-common scene statistics are available in `aggregate.json`.

- Omitting the free metric led to 115 `AlmostSolved` solver statuses. Under the
  unchanged strict acceptance rule these are rejected before physical
  evaluation; the 785 returned paths all passed physical verification. This
  supports a numerical convergence/regularization benefit for the metric
  under this solver, **not** a claim that omitting it causes physical collision.
- Omitting the soft clearance goal returned all 900 splines, but the independent
  verifier found nine reference-surface intersections and two unresolved
  continuous sweeps. It shortened the shared successful trajectories by about
  63 mm, at the cost of about 15.7 mm minimum clearance. This isolates the
  length/clearance trade-off of the hinge with fixed hard domains.
- The equal-strength isotropic metric matched Full in success and had no
  resolved minimum-clearance advantage or disadvantage (paired CI crosses
  zero). The anisotropic metric yielded a small approximately 4.6 mm mean
  length saving relative to the isotropic metric, not a material safety or
  success-rate gain. Directionality should not be elevated into an independent
  major contribution on this evidence; the central planning contribution is
  the explicit free-domain constraints and combined convex objective.

## Scene protocol, development exposure and seeds

The formal metric-weight development set was `easy_01_offset_doors`,
`medium_03_pillar_gates`, `hard_05_warehouse`, and
`hard_09_two_storey_switchback`, tasks 0–1 and planner seed 0 only. We compared
$\lambda=0.001,0.01,0.1$ by physical success followed by mean path-length
ratio to ground-adapted Splat; all three weights passed their respective 24
trials, and length ratios were 1.015768, 1.025366, and 1.090579. The first
was frozen. The subsequent clearance configuration used the same four-scene
gate (24/24 success, length ratio 1.001699, no parameter search). The nominal
clearance margin was selected as $0.1r$, weight 100, at most eight soft faces
per segment. **All 30 scenes had already been used in previous development
iterations**; the new results are not an independent unseen test set. The
other 26 scenes are reported separately in `aggregate.json` as exploratory
validation beyond the four formal parameter-gate scenes.

The 30 procedural scenes and their ten fixed start–goal pairs are fully listed
in [`scene_protocol.json`](scene_protocol.json), including the original
generator config, seed, asset/task/map/atlas hashes and instantiated native
parameters. Flat easy, medium and hard scenes respectively use workspace
dimensions 16×10×3, 24×14×3 and 32×18×3 m, gate counts 3, 4, 5 and nominal
gaps 1.8, 1.4, 1.0 m. Their ten families are offset doors, serpentine baffles,
pillar gates, mixed gates, warehouse, U courtyard, island forks, staggered
crates, double courtyard and pillar labyrinth. The final three hard families
are replaced by single-, switchback- and dual-stair two-storey assets. Their
actual bounds are 24×16×5.4 m after 2× horizontal scaling of the 12×8×5.4 m
source asset, with sixteen 0.16 m risers, 0.8 m treads and 3.2 m stair width,
and 2.56 m floor separation.

Layout constructors are deterministic; the catalog records seed 7100 plus
family index. Endpoint sampling uses `default_rng(19370 + family_id)`, with
uniform ±0.30 m flat or ±0.20 m stair perturbations, then 0.1 m grid snapping.
Exactly ten distinct pairs per scene have a certified physical reference
witness, detour ratio ≥1.15, and obstructed direct path. The reference witness
is not provided to the planner. The native map is generated once using
`default_rng(20261028)` camera candidates, 60 selected spatial locations and
six cardinal views per location (360 depth frames, 640×480, fx=fy=320,
cx=319.5, cy=239.5, depth limit equal to the workspace diagonal plus 1 m),
with the original indoor `three_branch_indoor_v1` geometry preset.

Planner seeds 0, 1 and 2 share that geometry, map, and start–goal pair. In the
matched original Splat implementation, `torch.manual_seed` controls the
random perpendicular axes of fallback collision bounding boxes (`torch.randn`
and Gram–Schmidt), while the RRT seeds control random search. The archive
confirms all 300 unique seed paths are identical across their three repeats,
78 pairs have all three corridor-plane lists identical and 222 pairs have
three different lists; the free-component assignment lists show 193/81/26
pairs with one/two/three variants. The objective ablations reuse each specific
archived domain, preserving that stochastic variation in the same request.

## Artifacts and reproduction

- `per_request.csv`: every 3,600 result, domain fingerprint, solver status,
  physical acceptance and archived/raw prediction hash.
- `scene_wise.json`, `aggregate.json`: complete per-scene and difficulty
  statistics, paired deltas and common-success subsets, all 126 failures.
- `config.resolved.json`, `scene_protocol.json`, `manifest.json`,
  `validation.json`: frozen configuration, scene specification, precise
  source and input hashes and validation. `MANUSCRIPT_TABLE.md` and
  `ablation_table.tex` are publication-ready results.
- Raw solved controls and independently evaluated data:
  `/runs/navigation-dgmm-ablation-20261206`.

Run with the original solver environment (Python 3.8.20, Clarabel 0.9.0,
NumPy 1.24.4, SciPy 1.10.1). No GPU is required; six single-threaded CPU
workers were used.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONPATH=src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
NAV_PY=/data/external/navigation_benchmarks/splatplan-env/bin/python
$NAV_PY scripts/run-dgmm-free-socp-ablation.py --root /runs/navigation-dgmm-ablation-20261206 --stage solve --workers 6
$NAV_PY scripts/run-dgmm-free-socp-ablation.py --root /runs/navigation-dgmm-ablation-20261206 --stage evaluate --workers 6
$NAV_PY scripts/report-dgmm-free-socp-ablation.py --root /runs/navigation-dgmm-ablation-20261206 --output reports/latest/navigation_dgmm_ablation_20261206
$NAV_PY -m pytest -q tests/test_dgmm_free_socp_ablation.py
```

Source code and original archived campaign inputs are not altered. The three
new deterministic ablation tests and existing sparse/metric/conic/ellipsoid
planner tests pass: 34 total, two dependency deprecation warnings.
