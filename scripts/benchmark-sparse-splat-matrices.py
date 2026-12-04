#!/usr/bin/env python3
"""CPU matched matrix-only benchmark, not an end-to-end planning-speed claim."""
import sys
import time
from pathlib import Path
import numpy as np
import torch
from gmmapro.navigation.ground_splat_free import UPSTREAM
from gmmapro.navigation.sparse_free_spline import official_sparse_matrices
from gmmapro.navigation.ompl_common import save, sha


def main():
    torch.set_num_threads(1); sys.path.insert(0, str(UPSTREAM))
    from splatplan.spline_utils import SplinePlanner, get_qp_matrices
    spline = SplinePlanner(spline_deg=6, device='cpu'); rng = np.random.default_rng(84)
    rows = []
    for n in [8, 32, 64]:
        polys = [(torch.tensor(rng.normal(size=(40, 3)), dtype=torch.float32), torch.ones(40)*5) for _ in range(n)]
        basis = [[spline.time_pts[k]]*n for k in ['time_pts', 'd_time_pts', 'dd_time_pts', 'ddd_time_pts', 'dddd_time_pts']]
        a = torch.tensor([0., 0., .55]); b = torch.tensor([10., 1., .55])
        dense = get_qp_matrices(*basis, polys, a, b, 'cpu')
        small = official_sparse_matrices(spline.time_pts, polys, a, b)
        for ref, got in zip(dense, small):
            np.testing.assert_array_equal(got.toarray() if hasattr(got, 'toarray') else got, ref.numpy())
        memory_dense = sum(v.numel()*v.element_size() for v in dense)
        memory_sparse = sum(v.data.nbytes+v.indices.nbytes+v.indptr.nbytes if hasattr(v, 'indptr') else v.nbytes for v in small)
        measurements = []
        for repeat in range(6):
            order = [0, 1] if repeat % 2 == 0 else [1, 0]
            for variant in order:
                tick = time.perf_counter()
                matrices = (get_qp_matrices(*basis, polys, a, b, 'cpu') if variant == 0 else
                            official_sparse_matrices(spline.time_pts, polys, a, b))
                measurements.append(dict(repeat=repeat, method='dense' if variant == 0 else 'sparse',
                    seconds=time.perf_counter()-tick))
                del matrices
        rows.append(dict(segments=n, degree=6, planes_per_segment=40, entries_exact=True,
            dense_bytes=memory_dense, sparse_bytes=memory_sparse, rows=measurements))
    save(Path('/runs/navigation-sparse-matrices-v2/benchmark.json'), dict(results=rows,
        source_sha256=sha(__file__), torch=torch.__version__,
        note='CPU matrix-only alternating benchmark, same entries, native float32 dense vs sparse float64 entries. Excludes solver/collision/GPU/transfers.'))
    print([(r['segments'], round(r['dense_bytes']/r['sparse_bytes'], 2)) for r in rows])


if __name__ == '__main__': main()
