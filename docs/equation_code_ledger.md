# Equation-to-implementation ledger (internal, not a submission appendix)

All paths below are relative to the integration repository. This paper documents
the frozen accepted readout and matched navigation variant, not dormant options.

| Manuscript item | Implemented evidence | Important boundary |
|---|---|---|
| Dual occupied/free map | `third_party/GMMap`; `configs/system/three_branch_converged_v1.json` | Native occupancy regression is inherited, not proposed here |
| Weighted moments and covariance | `src/gmmapro/representation/lineage_gmm.py:509`, `:927` | Count moments preserve multiplicity; capped independent-view weight is distinct from count |
| Identity confidence | `lineage_gmm.py:931`; `core/gaussian_object_query.py:115` | Snapshot weights are categorical responsibility, not object size |
| Finite Mahalanobis kernel | `core/gaussian_object_query.py:24`; native `EllipsoidSupportQuery` | No determinant PDF factor; finite cutoff and minimum likelihood |
| A times R | `core/object_responsibility.py:75` | Row sums ≤1; uncommitted/rejected mass stays unknown |
| Causal exclusion | `core/causal_exclusion.py:28` | Hard prior from committed nearest support and co-visible distinct entities; not semantic learning |
| Final outdoor instances | `outdoor/field_observer.py:158`; `outdoor/identity_core_partition.py:124`; `outdoor/ellipsoid_instances.py:1057` | Stage R preserves hybrid semantics and merges cores; optional splitting is disabled |
| Frozen hybrid semantics | `outdoor/segmentation.py:1237`, `:1484`; `configs/benchmark/outdoor_unified_u18_region_odds_v1.json` | Same-CLIP logit odds, quality/unique-winner gates, local missing-vocabulary completion; not A@R semantic inference |
| Text ranking | `core/object_responsibility.py:145`; deployed object language bank | Matching encoder/checkpoint/preprocessing required |
| Instance-constrained feature fusion, Eq. semanticfusion | `src/gmmapro/semantics/ovi_object.py:26`; `src/gmmapro/backends/gmmap_instance.py:5251`; `src/gmmapro/outdoor/object_language_bank.py:104`, `:322`; OVI `scripts/panoptic_mapping_.py:1689` | Standard weighted object-feature aggregation is credited to OVI. The contribution described here is its integration with object-to-Gaussian spatial associations, not a new averaging estimator. Indoor selected raw SigLIP features use visibility weights; outdoor region features are normalized before their weighted accumulation. The final direction normalization matches cosine retrieval. This formula does not replace the frozen outdoor hybrid semantic surface export. |
| Free domain and all-occupied requery | `navigation/free_conic_splat.py:38` | Free 3σ is a center-domain proposal; occupied planes still mandatory |
| QP versus SOCP domains | `navigation/ground_splat_free.py:47`; `navigation/certified_free.py:73`; `scripts/run-free-equations-navigation.py:20` | QP uses inscribed oriented boxes; SOCP retains complete ellipsoids/slices; domain/ordering differ |
| Plane support function | `navigation/free_conic_splat.py:63` | Inputs are already occupied support shapes; radius/padding added once |
| Exact Bernstein Gram matrix | `navigation/free_metric_qp.py:9` | Normalized segment parameter, not physical-time energy |
| SOCP control containment | `navigation/sparse_free_spline.py:152` | Ground cross-section has 2-dimensional cones; 3D cells have 3-dimensional cones |
| Base QP objective | `navigation/sparse_free_spline.py:18`; official `splatplan/spline_utils.py:66` | Adjacent-control differences despite upstream comment saying jerk |
| Clearance hinge and normalization | `navigation/sparse_free_spline.py:66` | Up to eight faces shape the objective; all faces remain hard constraints |
| Equality structure | `navigation/sparse_free_spline.py:43` | Position through third derivative continuity; preserved official zero rows |
| Exact official-equivalent sparse assembly | `navigation/sparse_free_spline.py:18` | Rounded float32 official inputs promoted to float64; no basis recomputation |

Upstream Splat-Plan: `e996e229daca4e25703a13243541371290a6f7f8`.
Frozen mapping algorithm reference: `1969265` (release config lock records the
complete dependency list). Previous equation-audit integration base: `9200b2d`.
Final-author-figure revision integration base: `6d333c0`.
Current narrative and author-figure revision integration base: `faca9ae`.
2026-12-03 method/narrative revision integration base: `2f8ed1d`.
Current workspace GMMap HEAD is `55bd212b8d507af7fd102485240bb0903f4c8492`;
it must not be substituted retroactively for the hashes in historical manifests.
Current OVI HEAD is `12aa03c2301cadecf31b05828315f156014456a7`.

Inactive experimental options excluded from the claimed method: shape-W2 merge,
finite-observed-cell residual override, F/D diffusion, and general SO(3) robot
planning. Indoor common-surface/identity shadow is disclosed explicitly.

Historical weighted-moment activation was independently checked: office0's
`config.resolved.yaml` SHA `d86dfb29c2dc75ed6172aa934786b6ffe6ec6bec401302bde24bff4afee66362`
sets `gmmap_online_ovi_surface_incremental=true`, independent-view cap 8, and
fractional responsibility. `third_party/OVI-MAP/scripts/backend_runtime.py:780`
passes the incremental flag to `weighted_cells`; the backend passes it into
`LineageGMMConfig`. The final readout loads these saved models without refitting;
its default constructor's `weighted_cells=false` is not a historical fit setting.
