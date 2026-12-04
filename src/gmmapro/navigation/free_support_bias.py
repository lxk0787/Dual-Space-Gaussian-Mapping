"""Free geometry biases proposals only; it never acts as a safety certificate."""
import numpy as np
from scipy.spatial import cKDTree


class FreeSupportBias:
    def __init__(self, means, covariances):
        self.means=np.asarray(means,float)
        cov=np.asarray(covariances,float)
        if cov.shape!=(len(self.means),3,3) or not len(cov):
            raise ValueError('nonempty 3D free geometry required')
        eigen=np.linalg.eigvalsh(cov)
        if not np.isfinite(cov).all() or not np.isfinite(self.means).all() or np.any(eigen<=0):
            raise ValueError('invalid free geometry')
        self.inverse=np.linalg.inv(cov)
        self.radius=float(np.sqrt(eigen[:,-1]).max())
        self.tree=cKDTree(self.means)
        self.cache={}

    def contains(self, point):
        key=tuple(np.asarray(point,float))
        if key not in self.cache:
            ids=sorted(self.tree.query_ball_point(key,self.radius))
            delta=np.asarray(key)-self.means[ids]
            self.cache[key]=bool(len(ids) and np.any(np.einsum('ni,nij,nj->n',delta,self.inverse[ids],delta)<=1.))
        return self.cache[key]

    def cost(self, a, b):
        a=np.asarray(a,float);b=np.asarray(b,float)
        return float(np.linalg.norm(a-b))*(.5 if self.contains((a+b)*.5) else 1.)


def install_foci_free_initialization(planner, support):
    """Keep official NLP bounds from original A*; change only its starting x0.

    The official Planner uses A* length as its last acceleration bound. Using
    the new seed's length would confound constraints with initialization.
    Both A* fits are charged to augmented query time; no hidden free cache.
    """
    import importlib
    guess=importlib.import_module('foci.optim.initial_guess')
    module=importlib.import_module('foci.planners.planner')
    original=module.astar_path_spline_fit
    distance=guess.BasicAStar.distance_between
    heuristic=guess.BasicAStar.heuristic_cost_estimate
    state={'used':0,'failed':0,'initial':None}
    def fit(*args,**kwargs):
        baseline=original(*args,**kwargs)
        try:
            guess.BasicAStar.distance_between=lambda self,a,b:support.cost(a,b)
            guess.BasicAStar.heuristic_cost_estimate=lambda self,a,b:.5*float(np.linalg.norm(np.asarray(a)-b))
            state['initial']=original(*args,**kwargs)
            state['used']+=1
        except Exception as exc:
            state['initial']=baseline;state['failed']+=1;state['last_failure']=repr(exc)
        finally:
            guess.BasicAStar.distance_between=distance
            guess.BasicAStar.heuristic_cost_estimate=heuristic
        return baseline
    solver=planner.solver
    class SolverProxy:
        def __call__(self,**kwargs):
            kwargs['x0']=state['initial']
            return solver(**kwargs)
        def stats(self):return solver.stats()
    module.astar_path_spline_fit=fit
    planner.solver=SolverProxy()
    return state
