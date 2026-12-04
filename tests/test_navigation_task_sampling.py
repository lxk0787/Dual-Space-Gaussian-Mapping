import numpy as np
from gmmapro.navigation.task_sampling import distance_stratified_tasks,trajectory_quantile_indices


def test_distance_tasks_deterministic_and_missing_bins_retained():
    pool=np.array([[0,0,0],[3,0,0],[12,0,0]])
    a=distance_stratified_tasks(pool,0,[[2,5],[5,15],[20,30]],2)
    assert a==distance_stratified_tasks(pool,0,[[2,5],[5,15],[20,30]],2)
    assert len(a)==6 and sum(x['status']=='ready' for x in a)==3
    assert all(x['status']=='insufficient_endpoint_pairs' for x in a[-2:])
    for x in a:
        if x['status']=='ready':
            d=np.linalg.norm(np.array(x['start'])-x['goal'])
            assert x['distance_range_m'][0]<=d<x['distance_range_m'][1]


def test_sampling_keeps_disconnected_pairs_without_graph_access():
    pool=np.array([[0,0,0],[1,0,0],[20,0,0],[21,0,0]])
    tasks=distance_stratified_tasks(pool,2,[[18,23]],4)
    assert len(tasks)==4 and all(x['status']=='ready' for x in tasks)


def test_region_selection_uses_arc_length_not_dense_camera_time():
    p=np.array([[0,0,0],[.1,0,0],[.2,0,0],[10,0,0]])
    assert trajectory_quantile_indices(p,[0,.5,1]).tolist()==[0,3,3]
