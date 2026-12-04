# Frozen table audit

The five tables in `generated/` use their corresponding sources from
`../ral_gmmap_20261201_finalfigures/generated/`. Only presentation changed:
full method names where space permits, shortened spacing, consistent captions,
and metric definitions consolidated in the manuscript prose. The four mapping
tables remain single-column; the navigation table remains double-column.

Validation matched each numeric cell and its bold/underlined rank annotation
to its source table in order, and independently ranked the displayed values
(best and second-best distinct values, including ties; lower is better for
storage, path length, gap, query time, and RSS).

| Table | Cells verified | Result |
|---|---:|---|
| Replica | 45 | Identical |
| ScanNet | 45 | Identical |
| KITTI-360 | 45 | Identical |
| SemanticKITTI | 45 | Identical |
| Navigation | 40 | Identical |
| **Total** | **220** | **All ranks and values retained** |

An independent cached Tectonic compilation using the original official
`ieeeconf` class, 10 pt text, and manuscript table packages rendered all five
tables without warnings, overfull boxes or underfull boxes. No experiments
were rerun.

## Claim boundaries checked against frozen evidence

- **Storage:** `mapping_compactness_claims.json` reports indoor final query
  maps at 2.51% (Replica) and 1.94% (ScanNet) of the smallest baseline
  exports. Outdoor native-map percentages are 6.01% (KITTI-360) and 5.55%
  (SemanticKITTI); accounting for the entire hybrid evaluation bundle gives
  6.49% and 6.05%, or 150.96 MB and 80.23 MB. The table rows use native
  map sizes; indoor final query storage does not include continuing-integration
  TSDF tracking state.
- **Mapping:** Replica semantic metrics and semantic-instance AP improve,
  while class-agnostic mIoU decreases versus OVI-MAP on both indoor datasets.
  Outdoor semantic mIoU gains over Trident-3D are 2.60 and 5.52 percentage
  points; the paired seed-0 95% scene-bootstrap intervals are [0.34, 4.96]
  and [3.99, 6.87]. Both outdoor AP25 values lead; stricter AP50 and instance
  mIoU show that instance accuracy does not lead uniformly.
- **Navigation:** the frozen 30-scene, 4,500-query benchmark reports
  900/900 independently verified Free-SOCP requests, with 33.0% shorter mean
  resident-query time than ground-adapted Splat-Plan. The scene-bootstrap
  interval for success-rate difference includes zero. The RRT comparison is
  specific to these CPU and CPU-tree/CUDA-contact implementations, and RSS is
  lower for RRT-Connect. All benchmark scenes were used in development.
- **Robot capture:** `final_map_audit.json` and
  `real_route_supplement.json` distinguish the 81.30 MB final query map
  and the overlapping 97.94 MB planner/query input bundle. The Go2-W
  demonstration consists of recorded RGB-D data, retrieval and offline
  terrain-aware approach planning; its separately reported cohorts of
  54, 60 and 15 requests are not closed-loop robot trials.
