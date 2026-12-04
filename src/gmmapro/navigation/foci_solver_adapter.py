"""Explicit solver-only adaptation of the pinned upstream FOCI modules.

Both the initialization fit and trajectory NLP require the same available
linear solver. Never accept IPOPT's process exit status as solver success.
"""
import importlib.util
import sys
from pathlib import Path


def load_mumps_modules(root):
    root = Path(root)
    records = []
    for name, relative in (
        ('foci.optim.initial_guess', 'foci/optim/initial_guess.py'),
        ('foci.optim.solvers', 'foci/optim/solvers.py'),
    ):
        path = root / relative
        source = path.read_text()
        needle = '"ipopt.linear_solver": "ma27"'
        if source.count(needle) != 1:
            raise ValueError(f'unexpected solver specification in {path}')
        adapted = source.replace(needle, '"ipopt.linear_solver": "mumps"')
        if name.endswith('initial_guess'):
            needle = "sol = solver(lbg=lbg, ubg=ubg, x0=control_points_init.flatten())"
            if source.count(needle) != 1:
                raise ValueError('unexpected initializer call')
            adapted = adapted.replace(needle, needle + '\n    if not solver.stats().get("success", False):\n        raise RuntimeError("FOCI initialization failed: " + str(solver.stats().get("return_status")))')
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        exec(compile(adapted, str(path) + '[explicit-MUMPS]', 'exec'), module.__dict__)
        records.append(relative)
    return records
