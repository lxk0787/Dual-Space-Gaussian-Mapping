# Frozen manuscript evidence

This directory contains the five exact numeric manuscript tables (`*.tex`),
scene/seed evidence, aggregate uncertainty, storage measurements, and paired
navigation metrics. They are copied from the validated December 4 manuscript
source, except for this explanatory document. No new experiment has been
substituted for an existing result.

- `evidence_ledger.json`: source digests and full-precision table inputs.
- `scene_seed_evidence.json`, `aggregate_uncertainties.json`: per-scene/seed
  mapping measurements and uncertainty accounting.
- `storage_evidence.json`, `outdoor_map_bytes.json`,
  `mapping_compactness_claims.json`: serialized mapping size and gain audits.
- `scene_metrics.csv`, `paired_scene_deltas.json`,
  `common_success_paired_deltas.json`, `acceptance_audit.json`: matched
  30-scene navigation summary and paired reporting.

The archived source paths and hashes identify the original measured artifacts;
the large source runs are **not** shipped in this release. Scene names and task
grids correspond to the dataset/protocol specifications under `release/` and
`configs/`. No ground-truth point clouds, predictions, model checkpoints or
robot recordings are included here. Technical scope, exact metric conventions
and claims are described in the manuscript and `docs/TABLE_AUDIT.md`.
