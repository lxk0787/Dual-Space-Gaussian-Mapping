import ast
from pathlib import Path
import sys
import types
import numpy as np
import pytest
from gmmapro.navigation.foci_solver_adapter import load_mumps_modules
from gmmapro.navigation.free_support_bias import install_foci_free_initialization


def test_both_foci_solver_modules_are_adapted_and_checked():
    source=Path('src/gmmapro/navigation/foci_solver_adapter.py').read_text()
    ast.parse(source)
    assert 'foci/optim/initial_guess.py' in source
    assert 'foci/optim/solvers.py' in source
    assert 'solver.stats().get' in source
    assert 'FOCI initialization failed' in source


def test_loader_changes_both_solvers_and_rejects_failed_initialization(tmp_path,monkeypatch):
    directory=tmp_path/'foci/optim';directory.mkdir(parents=True)
    (directory/'solvers.py').write_text('options={"ipopt.linear_solver": "ma27"}\n')
    (directory/'initial_guess.py').write_text('''options={"ipopt.linear_solver": "ma27"}
def fit(solver, control_points_init):
    lbg=[];ubg=[]
    sol = solver(lbg=lbg, ubg=ubg, x0=control_points_init.flatten())
    return sol
''')
    for name in ('foci.optim.solvers','foci.optim.initial_guess'):monkeypatch.setitem(sys.modules,name,None)
    assert len(load_mumps_modules(tmp_path))==2
    for name in ('foci.optim.solvers','foci.optim.initial_guess'):assert sys.modules[name].options['ipopt.linear_solver']=='mumps'
    class Failed:
        def __call__(self,**kw):return 0
        def stats(self):return {'success':False,'return_status':'Invalid_Option'}
    with pytest.raises(RuntimeError,match='initialization failed'):
        sys.modules['foci.optim.initial_guess'].fit(Failed(),np.zeros(2))


def test_free_initialization_keeps_base_seed_for_bound_construction(monkeypatch):
    class AStar:
        def distance_between(self,a,b):return 1
        def heuristic_cost_estimate(self,a,b):return 1
    guess=types.ModuleType('foci.optim.initial_guess');guess.BasicAStar=AStar
    module=types.ModuleType('foci.planners.planner')
    distance=AStar.distance_between;heuristic=AStar.heuristic_cost_estimate
    module.astar_path_spline_fit=lambda:np.array([1 if AStar.distance_between is distance else 2])
    monkeypatch.setitem(sys.modules,guess.__name__,guess);monkeypatch.setitem(sys.modules,module.__name__,module)
    class Solver:
        def __call__(self,**kwargs):return kwargs
        def stats(self):return {'success':True}
    planner=types.SimpleNamespace(solver=Solver())
    state=install_foci_free_initialization(planner,types.SimpleNamespace(cost=lambda a,b:.5))
    baseline=module.astar_path_spline_fit()
    result=planner.solver(x0=baseline,ubg=[99])
    assert baseline.tolist()==[1] and result['x0'].tolist()==[2]
    assert result['ubg']==[99] and state['used']==1
    assert AStar.distance_between is distance and AStar.heuristic_cost_estimate is heuristic
