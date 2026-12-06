# Release provenance

This public source snapshot was assembled from integration commit
`1359129` (the December 4, 2026 final-teaser manuscript revision). The underlying
mapping and navigation algorithms are unchanged. It is not a fresh benchmark
or a full export of the historical private integration repository.

## Frozen implementation

| Component | Source reference |
|---|---|
| Frozen mapping algorithm | `1969265`, integrated runtime `39199f564d46cb90d8cc09e0af2a53fedf1de85a` |
| Mapping architecture / parameters | `configs/system/three_branch_converged_v1.json` |
| Mapping source/config lock | `configs/system/three_branch_converged_v1.lock.json` (445 files) |
| GMMap mapping (historical → release) | `669a1268924a24b1b62a210c1145b9988e062e10` → `cda44b385c67764a8c5d3b1d26fac36d3a19a93f` |
| GMMap native-factor extension (historical → release) | `55bd212b8d507af7fd102485240bb0903f4c8492` → `6cd3fabc2daffd0d2bc7f8fb5e3035968bdf5419` |
| OVI-MAP (historical → release) | `12aa03c2301cadecf31b05828315f156014456a7` → `df91117f156725474a35735c3cdd25988c571877` |
| RayFronts perception/semantic baselines (historical → release) | `653182772feb738cfb9ce56b052f868782d46f7a` → `461107c6c5c179b46423683443d3039d51492e3a` |
| Entity/CropFormer | `6e7e13ac91ef508088e1b848167c01f19b00b512` |
| Splat-Nav base for matched ground planning | `e996e229daca4e25703a13243541371290a6f7f8` |
| Navigation planner parameters | `configs/navigation/free_clearance_v2.json` |

`upstream_replay.json` retains the upstream patch ancestry with sanitized Git
commit metadata. Historical author email was replaced with the public GitHub
noreply identity, and dependent parent commit IDs were rewritten. Patch diff
payloads and Git trees are unchanged. `upstream_tree_equivalence.json` records
both commit IDs, tree IDs and header-only patch hash changes for audit.
`setup_upstreams.py` verifies each tree and pinned release SHA so that
reconstruction does not depend on local committer identity or time zone.

The active runtime pins and corresponding source/config lock entries were
updated for this publication metadata only. The historical lock remains as
an archived record. No algorithm source, model, threshold or numerical
configuration was modified in the anonymization step.

`model_receipts.json` records the bytes and digests of the major weights in the
local experiment environment. Model artifacts remain with their original
providers and are not redistributed. The release includes three seeds and
exact public-dataset sensor job grids, separate evaluator jobs and the 30
synthetic navigation task packets.

## Data and results

`results/` contains the validated manuscript table values, scene/seed records,
confidence intervals and map storage evidence from the original evaluation
ledger. It does not contain the original raw predictions, maps or sensor
recordings. Original file references in the ledger are provenance, not paths
to bundled artifacts. The private Go2-W session configurations and recordings
are excluded, while the reusable real-capture processing code is present.

The benchmark tables were frozen before the final figure and video edits.
No model, parameter, scene, seed, metric, or reported table value was changed
when preparing this release. See `docs/REPRODUCE.md` for rerun entrypoints and
`VALIDATION.md` for the checks actually completed on the exported files.

The December 6 title/figure revision retains the frozen mapping/benchmark
tables and the original `v1.0.0` tag. It adds the actual objective-ablation
runner and reporter (CPU replay, all 900 original matched domains per arm),
the exact corresponding regression test, the numeric ablation report, and the
outdoor result diagnostics. No frozen solver, mapping algorithm, thresholds,
or existing experimental outcomes were replaced. The separate
`release/replay_objective_ablation.py` adapter only remaps archive/input/output
paths to support locally regenerated matched campaigns without editing the
original experimental scripts. The historical experiment/source fingerprints
in the ablation report retain their original identifiers.

The snapshot has a source digest inventory (`source_manifest.json`) and
independent licensing notices. Generated build trees, binary checkpoints,
credentials, host/proxy configuration, private recording assets and historical
run directories are not part of the source release.
