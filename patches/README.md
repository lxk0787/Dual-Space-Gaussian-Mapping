# Upstream development patches

The integration repository does not vendor the multi-gigabyte upstream worktrees.
These patch series reproduce the named experimental source trees from their
public pinned commits. Historical personal author email was replaced by a
public GitHub noreply identity (patch headers only). The release reconstruction
uses `../release/setup_upstreams.py` and verifies the mapped release commit and
original tree IDs in `../release/upstream_tree_equivalence.json`. Historical
commit references below are provenance, not the new release commit identities.

## OVI-MAP

- upstream: `https://github.com/OVI-MAP/OVI-MAP.git`
- base: `58a804e2d7c82ba05a489eb071aba3367301fed8`
- historical head: `12aa03c2301cadecf31b05828315f156014456a7`
- tree-equivalent release head: `df91117f156725474a35735c3cdd25988c571877`
- branch: `dev/shape-merge-v1`

```bash
python release/setup_upstreams.py --profile mapping
```

## GMMap

OVI patch `0077` exposes the integration-owned `unified_responsibility` readout
choice. It does not change CropFormer, OVI identity formation, view coverage,
SigLIP aggregation or the evaluator. Historical development branches remain.

- upstream: `https://github.com/mit-lean/GMMap.git`
- base: `4b82c5b159b49e82df1eb2ac58b777e236796df0`
- historical navigation head: `55bd212b8d507af7fd102485240bb0903f4c8492`
- tree-equivalent navigation release head: `6cd3fabc2daffd0d2bc7f8fb5e3035968bdf5419`
- mapping release head (patches 1–19): `cda44b385c67764a8c5d3b1d26fac36d3a19a93f`
- branch: `dev/navigation-native-factor-20261014`

```bash
python release/setup_upstreams.py --profile planning
```

After changing either upstream branch, regenerate its series from the same base
with `git format-patch`, review it, run the regression tests, and commit the
refreshed `patches/` directory together with the integration changes.

GMMap patch `0015` checks the Cholesky factorization after covariance rotation.
Only a failed factorization receives the existing escalating diagonal repair;
successful transforms retain the identical float operation path. It also adds
default-off, bounded birth/transform/fusion covariance diagnostics and four CPU
test targets. Archived runs still use the old binary: use the explicitly recorded
native binding SHA, not the checkout's current HEAD, to reproduce them.

Patches `0016` and `0017` expose copied stable-ID snapshots and an immutable,
double-precision ellipsoid-support R-tree. The latter releases the Python GIL,
returns stable-order CSR likelihoods/gradients and fails explicitly on the pair
memory budget. It does not change GMMap geometry, fusion or tracking algorithms.

Patch `0018` adds an exact values-only support query: same CSR ordering and
likelihoods, without gradient edge/output storage. The original gradient API is
unchanged. It is software data-reuse engineering, not a Gleanmer hardware port.
The historical `dev/stable-component-api-m1` head and frozen binaries remain.

Patch `0020` exports the copied native Cholesky factor and its actual LLT status.
It does not change integration, map bytes, map loading, semantic association, or
the legacy covariance export. Navigation may opt into double-precision factor
reconstruction; failed native factorizations remain unknown, never silently repaired.
The isolated validation build is `/runs/gmmap-native-factor-build`; frozen legacy
build directories are deliberately not overwritten.

## Recovered historical runtime

Patch `0019` adds Morton-ordered shared-AABB support queries with bounded
candidate buffers and exact pointwise fallback. It changes no Gaussian geometry
or identity threshold. OVI patch `0078` forwards an optional shape-merge weight;
zero preserves the accepted algorithm. The nonzero development preset is not
promoted to the accepted indoor runtime. Old runtime configs retain old pins.

`recovered/0001-archive-exact-old-causal-online-track-runtime.patch`
preserves the 35-line OVI delta used by the old-causal online-track baseline.
Its integration-layer counterpart is archived on GitHub branch
`recovered-old-causal-online-track-v1` at commit `3316905`; the recovered
runtime source digest matches every historical scene manifest.

## FindAnything / OKVIS2-X

- upstream: `https://github.com/ethz-mrl/OKVIS2-X.git`
- base: `38043e4afe56d9b32a98434cc74e723737dd2bce`
- build-only head: `fc8513fd113da95ac229c8552dae336ffcd61fe3` (0001)
- GT-input head: `2268d3e03c3db9344f114b0ba6d896e756d6f28b` (0001 + 0002)
- read-only mask-audit head: `4bad1daf37b80b7013e7d9c84208ae48289f2207` (0001–0003)
- singleton-mask/live-count audit head: `f23295be354a3bf17d8d33518ac441c707d8e2ed` (0001–0004)
- branch: `dev/findanything-gt-rgbd`; original baseline branch preserved.

`findanything/0001-*` adds hash-verified external model paths (no automatic download).
`findanything/0002-*` adds a synchronous, exactly-once GT RGB-D input adapter using
the **same native mapping kernel**, not a new object tracker. Original eSAM/CLIP
are retained. This is not an unchanged SLAM reproduction. See
[tested conditions and limitations](../docs/23_FindAnything因果GT输入与原生运行.md).

`findanything/0003-*` adds post-integration mask/depth diagnostics in the GT
adapter only. ObjectMap, VLProcessor and the native integration kernel are
unchanged; extra audit time is reported separately, not hidden in network time.
`findanything/0004-*` recognizes the verified official N,H,W,1 singleton mask
layout and separates live book-kept objects from the finalized-submap counter.
