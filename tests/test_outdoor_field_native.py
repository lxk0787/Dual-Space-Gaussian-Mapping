"""No GPU is required for the new immutable native support query."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'third_party/GMMap/build-cpu/python'))


def test_native_support_exact_gradient_ties_and_budget():
    from gmmapro.outdoor.field_support import GeometrySnapshot,EllipsoidSupportIndex
    import gmmap_cpp
    assert hasattr(gmmap_cpp,'EllipsoidSupportQuery'), 'rebuild CPU binding'
    rng=np.random.RandomState(4)
    rotation=np.linalg.qr(rng.randn(3,3))[0]
    cov=rotation@np.diag([100.,.04,.09])@rotation.T
    snap=GeometrySnapshot(0,[2,5],np.zeros((2,3)),[cov,cov])
    points=rng.randn(1000,3)*3
    native=EllipsoidSupportIndex(snap,engine='native').query(points)
    reference=EllipsoidSupportIndex(snap).query(points,exhaustive=True)
    np.testing.assert_array_equal(native.indptr,reference.indptr)
    np.testing.assert_array_equal(native.columns,reference.columns)
    np.testing.assert_allclose(native.likelihood,reference.likelihood,atol=1e-12)
    np.testing.assert_allclose(native.gradient,reference.gradient,atol=1e-10)
    np.testing.assert_array_equal(native.hard(snap)[0],reference.hard(snap)[0])
    with pytest.raises(RuntimeError,match='memory budget'):
        EllipsoidSupportIndex(snap,engine='native',maximum_pairs=1).query(np.zeros((10,3)))


def test_native_backend_replay_matches_scipy():
    import importlib.util
    spec=importlib.util.spec_from_file_location('field_fixtures',Path(__file__).with_name('test_outdoor_field.py'))
    fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
    from gmmapro.outdoor.field_backend import FieldBackend
    from gmmapro.outdoor.field_evidence import FieldConfig
    a=FieldBackend(FieldConfig(support_engine='native'));b=FieldBackend()
    for obs,snap,events in fixture.backend_observations(12):
        np.testing.assert_array_equal(a.update(obs,snap,events)[0],b.update(obs,snap,events)[0])
