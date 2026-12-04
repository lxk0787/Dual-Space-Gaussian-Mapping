import subprocess
from pathlib import Path
import numpy as np
import pytest
from gmmapro.navigation.paired_navigation import (BodyOracle,VoxelOccupancy,lattice,local_edges,
    macro_proposals,accepted_macros,CommonPlanner)


@pytest.fixture(scope='module')
def library(tmp_path_factory):
    target=tmp_path_factory.mktemp('paired')/'planner.so'
    src=Path(__file__).resolve().parents[1]/'src/gmmapro/navigation/paired_astar.cpp'
    subprocess.run(['g++','-std=c++17','-O2','-shared','-fPIC',str(src),'-o',str(target)],check=True)
    return target


class Empty:
    def occupied(self,p):return np.zeros(len(p),bool)


class Wall:
    def occupied(self,p):return np.abs(p[:,0]-1)<.1


def fixture(field,library):
    lo=np.zeros(3);hi=np.full(3,2.);axes=np.full(3,.05)
    nodes,shape,origin,cell=lattice(lo,hi,axes,9)
    oracle=BodyOracle(field,lo,hi,axes);clear=oracle.clear(nodes);edges=local_edges(shape,clear)
    return nodes,shape,origin,cell,oracle,clear,edges


def test_same_map_and_planner_reproduce_exact_path(library):
    n,s,o,c,oracle,clear,edges=fixture(Empty(),library)
    a=CommonPlanner(n,edges,clear,oracle,library,c);b=CommonPlanner(n,edges,clear,oracle,library,c)
    p,ma=a.query([.1,.1,.1],[1.8,1.8,1.8]);q,mb=b.query([.1,.1,.1],[1.8,1.8,1.8])
    np.testing.assert_array_equal(p,q);assert ma==mb
    np.testing.assert_array_equal(p[0],[.1,.1,.1]);np.testing.assert_array_equal(p[-1],[1.8,1.8,1.8])


def test_free_macros_never_override_wall(library):
    n,s,o,c,oracle,clear,edges=fixture(Wall(),library)
    left=np.argmin(np.linalg.norm(n-[.2,1,1],axis=1));right=np.argmin(np.linalg.norm(n-[1.8,1,1],axis=1))
    assert len(accepted_macros(np.array([[left,right]]),n,clear,oracle))==0


def test_macros_keep_base_graph_and_equal_proposal_budget(library):
    n,s,o,c,oracle,clear,edges=fixture(Empty(),library)
    free,shuffled=macro_proposals(n,s,o,c,clear,np.array([[1.,1.,1.]]),np.array([np.diag([.8,.4,.2])]),limit=30)
    assert len(free)==len(shuffled)==60
    free2,shuffled2=macro_proposals(n,s,o,c,clear,np.array([[1.,1.,1.]]),np.array([np.diag([.8,.4,.2])]),limit=30,seed=1)
    np.testing.assert_array_equal(free,free2)
    assert not np.array_equal(shuffled,shuffled2)
    more=accepted_macros(free,n,clear,oracle)
    a=CommonPlanner(n,edges,clear,oracle,library,c);b=CommonPlanner(n,np.vstack([edges,more]),clear,oracle,library,c)
    for i,j in edges:assert b.graph[i,j]==a.graph[i,j]
    p,ma=a.query([.1,.1,.1],[1.8,1.8,1.8]);q,mb=b.query([.1,.1,.1],[1.8,1.8,1.8])
    assert ma['status']==mb['status']=='ok';assert mb['raw_length']<=ma['raw_length']+1e-9


def test_voxel_unknown_and_boundaries():
    v=VoxelOccupancy(np.zeros((2,2,2)),np.zeros(3),np.ones(3)*2)
    assert v.occupied(np.array([[.2,.2,.2],[-1.,0,0]])).tolist()==[False,True]
    v.logodds[0,0,0]=1;assert v.occupied(np.array([[.2,.2,.2]])).item()


def test_body_and_segment_are_not_point_robot():
    o=BodyOracle(Wall(),[0,0,0],[2,2,2],[.12,.08,.08])
    assert not o.clear([[.8,1,1]])[0]
    assert not o.edges_clear([[.3,1,1]],[[1.7,1,1]])[0]
