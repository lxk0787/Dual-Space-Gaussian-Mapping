# Release validation · 2026-12-04

Packaging was performed without downloading datasets/models or allocating GPU
compute. The following checks ran against the separately exported source:

| Check | Outcome |
|---|---|
| Frozen mapping source/config/patch lock | All 445 SHA-256 entries match after header/identity metadata updates |
| Tree-equivalent GMMap mapping replay (19 patches) | release `cda44b385c67764a8c5d3b1d26fac36d3a19a93f` |
| Tree-equivalent GMMap navigation replay (20 patches) | release `6cd3fabc2daffd0d2bc7f8fb5e3035968bdf5419` |
| Tree-equivalent OVI-MAP replay (78 patches) | release `df91117f156725474a35735c3cdd25988c571877` |
| Tree-equivalent RayFronts replay (2 patches) | release `461107c6c5c179b46423683443d3039d51492e3a` |
| Independent original/release intermediate commit tree comparison | 100/100 source trees identical |
| Selected mapping + pure Python navigation tests (mapping environment) | 91 passed, 6 skipped (Clarabel not installed in this environment) |
| Selected navigation tests (original planning environment) | 47 passed, 1 skipped (explicit CUDA audit required); 2 dependency deprecation warnings |

The patch reconstruction checks used locally available upstream base commits,
not a network installation. Private author email removal changed 79 patch
headers (no diff payloads). The reconstructed release commit IDs and original
source trees are verified by the same setup script used for a fresh upstream
checkout. Selected CPU regression
tests ran using the existing local native library and installed environments;
the release packaging did not rebuild the full native/ROS environment, retest
the visual-frontends or recalculate the full mapping and planning metrics.
Those broader results are retained in the original frozen scientific evidence.

## Test selection

Mapping environment: `test_gaussian_object_query`, `test_query_reuse`,
`test_lineage_gmm`, `test_incremental_instance_gmm`, `test_object_language_bank`,
`test_three_branch_integration`, `test_ground_navigation`,
`test_navigation_free_metric_qp`, `test_navigation_free_conic`,
`test_navigation_sparse_free`.

Planning environment: `test_ground_navigation`, `test_navigation_free_metric_qp`,
`test_navigation_free_conic`, `test_navigation_sparse_free`,
`test_navigation_certified_free`, `test_navigation_ellipsoid_constraints`,
`test_navigation_contact_native`, `test_navigation_cuda_contact`.

The CPU/CUDA contact-agreement gate, matched benchmark and independent verifier
remain part of the experiment protocol. GPU functionality was not silently
inferred from the CPU tests.

## December 6 manuscript revision

The released ablation runner, reporter and test were copied byte-for-byte
from the evaluated implementation. All 10 artifact hashes in its validation
receipt and the three recorded source hashes match. The all-request CSV
contains 3,600 rows: 900 request keys and four objective variants per key,
each with the same domain fingerprint for its four variants. The four success
counts independently recompute as 900, 785, 889, and 900.

- Navigation regression suite in the original planning environment: 34 passed,
  two unchanged dependency deprecation warnings. No GPU was allocated.
- Release path adapter smoke test on `easy_01_offset_doors`: all 120 objective
  replay/evaluation rows match the published domain fingerprints and acceptance
  decisions; the full-arm control coordinates match the archived originals.
- The two revised scientific previews were losslessly rendered from the new
  paper figure PDFs. The remaining three figure assets and original MP4 release
  are unchanged. All figure asset hashes match `assets/figure_assets.json`.

Frozen mapping settings, the 445-entry source lock, and the original five
benchmark tables are unchanged. These checks do not replace the full planning
campaign or claim a new evaluation of the map frontends.
