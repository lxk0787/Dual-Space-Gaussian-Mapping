import numpy as np
from gmmapro.navigation.planning_scene_assets import voxel_boundary_triangles,extract_cpp_function


def area(tri):
    return np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1).sum()/2


def test_exposed_faces_remove_internal_surfaces_and_deduplicate():
    a=voxel_boundary_triangles([[0,0,0]],1.)
    assert len(a)==12 and area(a)==6
    b=voxel_boundary_triangles([[0,0,0],[1,0,0],[1,0,0]],1.)
    assert len(b)==20 and area(b)==10
    assert np.array_equal(b,voxel_boundary_triangles([[1,0,0],[0,0,0]],1.))


def test_negative_coordinates_and_scaled_surface():
    a=voxel_boundary_triangles([[-2,-1,0]],.1)
    assert np.isclose(area(a),.06)
    assert np.allclose(a.min((0,1)),[-.2,-.1,0])
    assert voxel_boundary_triangles([],.1).shape==(0,3,3)


def test_extract_verbatim_function():
    fn='void Generate() { for(int x=0;x<3;x++){ run(); } }'
    assert extract_cpp_function('prefix\n'+fn+'\nsuffix','Generate')==fn
