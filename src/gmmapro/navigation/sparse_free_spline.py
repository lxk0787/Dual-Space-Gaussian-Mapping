"""Sparse official-equivalent Bezier matrices and convex clearance shaping.

No mesh/GT is accepted here. Clearance is relative to occupied support planes,
not physical truth, and its soft target never relaxes the original constraints.
"""
import time
import numpy as np
from scipy import sparse
from .free_conic_splat import FreeSplineEquations, ConicFreeCell
from .free_metric_qp import free_metric_quadratic
from .ground_splat_free import support_constraints


def host(x):
    return np.asarray(x.detach().cpu().numpy() if hasattr(x, 'detach') else x, float)


def official_sparse_matrices(time_pts, polytopes, x0, xf):
    """Exact entries/order of pinned get_qp_matrices, including zero rows.

    Float32 basis/corridor entries are promoted only after upstream rounding.
    Unlike the dense routine, this also defines the single-section case.
    """
    n = len(polytopes)
    if n < 1:
        raise ValueError('at least one corridor required')
    basis = [host(time_pts[k]) for k in
             ['time_pts', 'd_time_pts', 'dd_time_pts', 'ddd_time_pts']]
    k = len(basis[0]); block = 3*k; width = n*block
    difference = sparse.diags([-np.ones(k-1), np.ones(k-1)], [0, 1], shape=(k-1, k))
    P = sparse.kron(sparse.eye(3*n), difference.T @ difference, format='csc')
    inequalities = []; bounds = []
    for a, b in polytopes:
        a, b = host(a), host(b)
        if a.ndim != 2 or a.shape[1] != 3 or b.shape != (len(a),):
            raise ValueError('finite matched 3D corridor required')
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('nonfinite corridor')
        # Rows: control point, plane. Columns: axis, control point.
        columns = np.array([axis*k+i for i in range(k) for axis in range(3)])
        raw = sparse.kron(sparse.eye(k), sparse.csc_matrix(a), format='coo')
        inequalities.append(sparse.coo_matrix((raw.data,
            (raw.row, columns[raw.col])), shape=(len(a)*k, block)).tocsc())
        bounds.append(np.tile(b, k))
    A = sparse.block_diag(inequalities, format='csc'); b = np.concatenate(bounds)
    ri = []; ci = []; values = []
    for section in range(n-1):
        for order, terms in enumerate(basis):
            for axis in range(3):
                row = section*12 + order*3 + axis
                for side, vector in [(0, terms[:, -1]), (1, -terms[:, 0])]:
                    ri.extend([row]*k)
                    ci.extend(((section+side)*block+axis*k+np.arange(k)).tolist())
                    values.extend(vector.tolist())
    for axis in range(3):
        for section, row, vector in [(0, 12*n+axis, basis[0][:, 0]),
                                     (n-1, 12*n+3+axis, basis[0][:, -1])]:
            ri.extend([row]*k); ci.extend((section*block+axis*k+np.arange(k)).tolist())
            values.extend(vector.tolist())
    C = sparse.coo_matrix((values, (ri, ci)), shape=(12*n+6, width)).tocsc()
    C.eliminate_zeros(); A.eliminate_zeros(); P.eliminate_zeros()
    d = np.r_[np.zeros(12*n), host(x0), host(xf)]
    return A, b, C, d, P


def clearance_hinges(polytopes, plane_metadata, degree, margin, weight, max_planes=8):
    """Soft occupied-plane clearance on every control; no hard-plane removal.

    Convex auxiliary u >= margin - (b-a.P)/||a||, u>=0, cost alpha*u^2.
    The selected planes are fixed before solving, from seed/cell center only.
    Selection caps the OBJECTIVE, never the full collision constraint set.
    """
    n = len(polytopes); k = degree+1; width = n*3*k
    if not np.isfinite([margin, weight]).all() or min(margin, weight) < 0:
        raise ValueError('finite nonnegative clearance configuration')
    ri = []; ci = []; val = []; rhs = []; alpha = []
    if not weight or not margin:
        return sparse.csc_matrix((0, width)), np.empty(0), np.empty(0)
    for section, (a, b) in enumerate(polytopes):
        a, b = host(a), host(b)
        rows, center = plane_metadata.get(id(polytopes[section][0]), ([], None))
        if not len(rows):
            continue
        rows = np.asarray(rows, int)
        norms = np.linalg.norm(a[rows], axis=1)
        good = norms > 1e-12; rows = rows[good]; norms = norms[good]
        if not len(rows):
            continue
        normals = a[rows]/norms[:, None]; offsets = b[rows]/norms
        order = np.argsort(offsets-normals@center, kind='stable')[:max_planes]
        for index in order:
            normal, offset = normals[index], offsets[index]
            for control in range(k):
                row = len(rhs); ri.extend([row]*3)
                ci.extend((section*3*k+np.arange(3)*k+control).tolist())
                val.extend(normal.tolist()); rhs.append(offset-margin)
                alpha.append(weight/(k*len(order)))
    H = sparse.coo_matrix((val, (ri, ci)), shape=(len(rhs), width)).tocsc()
    H.eliminate_zeros()
    return H, np.asarray(rhs), np.asarray(alpha)


class SparseFreeSplineEquations(FreeSplineEquations):
    def __init__(self, *args, clearance_margin=.023, clearance_weight=0., **kwargs):
        self.clearance_margin = clearance_margin
        self.clearance_weight = clearance_weight
        self.occupied_planes = {}
        if not np.isfinite([clearance_margin, clearance_weight]).all() or min(clearance_margin, clearance_weight) < 0:
            raise ValueError('finite nonnegative clearance configuration')
        super().__init__(*args, **kwargs)
        planner = self.planner
        previous = planner.get_polytope_from_outputs
        def poly(data):
            A, b = previous(data)
            if 'native_free_cell' in data:
                cell = data['native_free_cell']; count = len(cell.obstacle_ids)
                indices = np.arange(len(cell.A)-count, len(cell.A))
                center = cell.center
            else:
                ground_rows = len(support_constraints(self.domain, *host(data['path']))[1])
                # Official polytope ends in its six bounding-box rows; the
                # shared adapter then appends task rows and six room rows.
                count = len(A)-ground_rows-12
                if count < 0:
                    raise ValueError('unexpected upstream plane layout')
                indices = np.arange(count)
                center = host(data['path']).mean(axis=0)
            self.occupied_planes[id(A)] = (indices, center)
            return A, b
        planner.get_polytope_from_outputs = poly
        previous_route = planner.gsplat_voxel.create_path
        def route(a, b):
            self.occupied_planes.clear()
            return previous_route(a, b)
        planner.gsplat_voxel.create_path = route

    def calculate(self, polytopes, x0, xf):
        import clarabel
        tick = time.perf_counter()
        spline = self.planner.spline_planner; n = len(polytopes)
        degree = spline.spline_deg; k = degree+1; block = 3*k
        A, b, C, d, P = official_sparse_matrices(spline.time_pts, polytopes, x0, xf)
        cells = [self.records.get(id(a), (a, v, None))[2] for a, v in polytopes]
        enabled = self.state['enabled']; q = np.zeros(P.shape[0]); terms = []
        additions = []; soc = []; soc_rhs = []; soc_dims = []
        for section, cell in enumerate(cells):
            Pf = np.zeros((block, block))
            if cell is not None and enabled and self.weight:
                center, shape = self.native[cell.component_id]
                Pf, qf, constant = free_metric_quadratic(center, shape, degree=degree, weight=self.weight)
                q[section*block:(section+1)*block] += qf
                terms.append((section, Pf, qf, constant))
            additions.append(sparse.csc_matrix(Pf))
            if cell is not None and enabled and self.conic and isinstance(cell, ConicFreeCell):
                M = cell.transform; dim = len(M)
                for control in range(k):
                    rows = np.repeat(np.arange(1, dim+1), 3)
                    cols = np.tile(section*block+np.arange(3)*k+control, dim)
                    soc.append(sparse.coo_matrix((-M.ravel(), (rows, cols)), shape=(dim+1, len(q))).tocsc())
                    soc_rhs.append(np.r_[1., -M@cell.center]); soc_dims.append(dim+1)
        P = P+sparse.block_diag(additions, format='csc')
        H, hb, alpha = clearance_hinges(polytopes, self.occupied_planes, degree,
            self.clearance_margin, self.clearance_weight if enabled else 0.)
        controls = len(q); aux = len(alpha)
        if aux:
            P = sparse.block_diag([P, sparse.diags(2*alpha)], format='csc')
            q = np.r_[q, np.zeros(aux)]
        pad = lambda mat: sparse.hstack([mat, sparse.csc_matrix((mat.shape[0], aux))], format='csc')
        matrices = [pad(C), pad(A)]; rhs = [d, b]
        linear = len(b)
        if aux:
            matrices.extend([sparse.hstack([H, -sparse.eye(aux)], format='csc'),
                sparse.hstack([sparse.csc_matrix((aux, controls)), -sparse.eye(aux)], format='csc')])
            rhs.extend([hb, np.zeros(aux)]); linear += 2*aux
        matrices.extend([pad(mat) for mat in soc]); rhs.extend(soc_rhs)
        cones = [clarabel.ZeroConeT(len(d)), clarabel.NonnegativeConeT(linear)]
        cones.extend([clarabel.SecondOrderConeT(dim) for dim in soc_dims])
        constraint = sparse.vstack(matrices, format='csc'); bound = np.concatenate(rhs)
        P.eliminate_zeros(); constraint.eliminate_zeros()
        assembly = time.perf_counter()-tick
        settings = clarabel.DefaultSettings(); settings.verbose = False
        tick = time.perf_counter()
        solver = clarabel.DefaultSolver(P, q, constraint, bound, cones, settings)
        result = solver.solve(); solve = time.perf_counter()-tick
        self.last = dict(metric_segments=len(terms), conic_segments=sum(isinstance(c, ConicFreeCell) for c in cells) if soc else 0,
            soc_constraints=len(soc), variables=len(q), linear_rows=len(d)+linear, assembly_s=assembly, solve_s=solve,
            solver_status=str(result.status), solver_iterations=result.iterations, used_original_qp=False,
            free_component_ids=[None if c is None else c.component_id for c in cells], metric_weight=self.weight,
            sparse_assembly=True, matrix_nnz=int(P.nnz+constraint.nnz),
            matrix_bytes=int(sum(m.data.nbytes+m.indices.nbytes+m.indptr.nbytes for m in [P, constraint])),
            clearance_auxiliaries=aux, clearance_target_m=self.clearance_margin,
            clearance_weight=self.clearance_weight if enabled else 0.)
        if str(result.status) != 'Solved':
            spline.coeffs = None
            return None, False
        z = np.asarray(result.x); spline.coeffs = z[:controls].reshape(n, 3, k)
        costs = []
        for section, Pf, qf, constant in terms:
            local = z[section*block:(section+1)*block]
            costs.append(float(.5*local@Pf@local+qf@local+constant))
        residual = constraint@z-bound
        cone_residuals = [np.max(np.linalg.norm((spline.coeffs[i].T-c.center)@c.transform.T, axis=1)-1)
            for i, c in enumerate(cells) if soc and isinstance(c, ConicFreeCell)]
        self.last.update(free_cost=sum(costs), clearance_cost=float(alpha@z[controls:]**2) if aux else 0.,
            clearance_max_deficit_m=float(np.maximum(H@z[:controls]-hb, 0).max()) if aux else 0.,
            cone_residual_max=float(max(cone_residuals)) if cone_residuals else None,
            plane_residual_max=float(np.max(residual[len(d):len(d)+linear])),
            equality_residual_max=float(np.max(abs(residual[:len(d)]))))
        return spline.coeffs, True
