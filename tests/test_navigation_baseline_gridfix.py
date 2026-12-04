import importlib.util
from pathlib import Path


def test_grid_inflation_output_is_used_without_altering_kernel():
    path = Path(__file__).resolve().parents[1] / 'scripts/run-certified-free-gridfix.py'
    spec = importlib.util.spec_from_file_location('baseline_gridfix', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Voxel:
        def create_navigable_grid(self):
            self.non_navigable_grid = [False, True, False]
            self.non_navigable = [True, True, True]

    module.install_grid_fix(Voxel)
    v = Voxel()
    v.create_navigable_grid()
    assert v.non_navigable_grid is v.non_navigable
    assert v.non_navigable_grid == [True, True, True]
