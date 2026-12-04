from types import SimpleNamespace
import numpy as np
from gmmapro.navigation.native_geometry import load_geometry_map, extract_components


def test_geometry_loader_requires_no_object_or_semantic_files(tmp_path):
    class Native:
        def __init__(self, cfg):assert cfg.use_cuda is False
        def load(self, path):self.path = path
    module = SimpleNamespace(MapConfig=lambda:SimpleNamespace(), InstanceMap=Native)
    native = load_geometry_map(tmp_path/'map.gmmap', module)
    assert native.path == str(tmp_path/'map.gmmap')


def test_geometry_export_never_reads_instance_or_language_metadata():
    class Row(dict):
        def __getitem__(self, key):
            assert key not in ('instance_evidence', 'semantic', 'language', 'object_id')
            return super().__getitem__(key)
    rows = [Row(component_id=i, is_free=False, mean=np.ones(3)*i, covariance=np.eye(3)*q)
            for i,q in [(8,1), (2,2), (3,0)]]
    native = SimpleNamespace(query_components=lambda lower,upper,occupied:rows)
    arrays, rejected = extract_components(native, True, np.ones(3))
    assert rejected == 1
    np.testing.assert_array_equal(arrays['ids'], [2,8])
    np.testing.assert_array_equal(arrays['means'], [[1,1,1],[7,7,7]])
