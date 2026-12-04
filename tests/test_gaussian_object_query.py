import numpy as np
import pytest

from gmmapro.core.gaussian_object_query import GaussianObjectQuery
from gmmapro.core.object_responsibility import ObjectResponsibilityTable


def test_native_query_same_object_multimode_and_shared_gaussian():
    pytest.importorskip('gmmap_cpp')
    table = ObjectResponsibilityTable([1,2,3],[4,7],[[1,0],[1,0],[.1,.9]])
    query = GaussianObjectQuery([1,2,3],[[-2,0,0],[2,0,0],[0,0,0]],
        np.tile(np.eye(3)*.1,(3,1,1)),table)
    labels,confidence,unknown = query.decode(np.array([[-2,0,0],[2,0,0],[0,0,0],[20,0,0]]))
    assert labels.tolist()==[4,4,7,0]
    np.testing.assert_allclose(confidence,[1,1,.9,0])
    np.testing.assert_allclose(unknown,[0,0,0,1])


def test_object_model_formula_matches_v25_without_geometry_regularization():
    pytest.importorskip('gmmap_cpp')
    from gmmapro.core.gaussian_object_query import from_object_model
    from gmmapro.evaluation.gmm_compression import GaussianModel, MODEL_RECORD_DTYPE, decode_model
    rng = np.random.default_rng(178)
    records = np.zeros(20,MODEL_RECORD_DTYPE)
    records['label']=rng.integers(1,6,20);records['weight']=rng.uniform(.05,1.,20)
    records['mean']=rng.normal(size=(20,3));records['covariance_upper']=[.3,.02,0,.1,0,.05]
    model = GaussianModel(records,20,5,.01,3.)
    points = rng.normal(size=(4096,3)).astype(np.float32)
    expected,_ = decode_model(model,points,candidate_components=20,score_mode='occupancy_support')
    actual,_,_ = from_object_model(model).decode(points)
    np.testing.assert_array_equal(actual,expected)


@pytest.mark.parametrize('parameters', [dict(support_sigma=float('nan')),
    dict(regularizer=float('inf')),dict(threads=0),dict(threads=1.5)])
def test_invalid_query_parameters_rejected(parameters):
    pytest.importorskip('gmmap_cpp')
    with pytest.raises(ValueError,match='invalid occupied'):
        GaussianObjectQuery([1],[[0,0,0]],[np.eye(3)],
                            ObjectResponsibilityTable([1],[2],[[1]]),**parameters)


def test_query_owns_snapshot_and_old_index_cannot_silently_mutate():
    pytest.importorskip('gmmap_cpp')
    ids=np.array([1],np.uint64);means=np.zeros((1,3));cov=np.eye(3)[None]
    query=GaussianObjectQuery(ids,means,cov,ObjectResponsibilityTable([1],[2],[[1]]))
    ids[0]=9;means[:]=100;cov[:]=1e6
    assert query.decode([[0,0,0]])[0].tolist()==[2]
    assert query.ids.tolist()==[1]
    with pytest.raises(ValueError):query.ids[0]=9


def test_shared_graph_adapter_keeps_missing_commit_mass_unknown():
    pytest.importorskip('gmmap_cpp')
    from types import SimpleNamespace
    from gmmapro.core.gaussian_object_query import from_occupied_graph
    graph=SimpleNamespace(_positive={1:{3:8.,4:2.},2:{3:1.}},
        _views={(1,3):{0,1},(1,4):{1},(2,3):{0}},
        config=SimpleNamespace(top_k_instances_per_component=4,minimum_committed_views=2),
        component_entity=lambda component:3 if component==1 else 0,
        score=lambda component,obj:8. if obj==3 else 2.)
    snapshot=SimpleNamespace(ids=np.array([1,2],np.uint64),
        means=np.array([[0,0,0],[10,0,0]]),covariances=np.tile(np.eye(3)*.01,(2,1,1)))
    config=SimpleNamespace(support_sigma=3.,covariance_regularizer=0.,
                           minimum_likelihood=0.,support_threads=1)
    query=from_occupied_graph(snapshot,graph,config)
    labels,confidence,unknown=query.decode(snapshot.means)
    assert labels.tolist()==[3,0]
    np.testing.assert_allclose(confidence,[.8,0])
    np.testing.assert_allclose(unknown,[.2,1])
