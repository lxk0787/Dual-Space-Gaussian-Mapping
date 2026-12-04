#!/usr/bin/env python3
"""Pinned official EGO generator -> explicit reference mesh -> native GMMap.

ROS/PCL transport is stubbed, original generation function is verbatim.
No planner/threshold is tuned here. Three map seeds are specified in advance.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import numpy as np
from gmmapro.navigation.ompl_common import save,sha
from gmmapro.navigation.planning_scene_assets import extract_cpp_function,voxel_boundary_triangles

ROOT=Path(__file__).resolve().parents[1]
UPSTREAM=Path('/data/external/navigation_references/ego-planner-scenes')
COMMIT='bfda51284c8c1b476043255a8145ef925a3778a5'
SOURCE_SHA='22d364aa4419173feb2b10dff02ac59196ae8091467050d828dda5fa025e0535'

HARNESS=r'''
#include <Eigen/Core>
#include <vector>
#include <random>
#include <cmath>
#include <fstream>
#include <iostream>
using namespace std;
namespace ros { bool ok(){return true;} }
#define ROS_WARN(x) ((void)0)
namespace pcl { struct PointXYZ {float x,y,z;}; }
struct Cloud {
 vector<pcl::PointXYZ> points; size_t width,height; bool is_dense;
 void push_back(pcl::PointXYZ p){points.push_back(p);} int makeShared(){return 0;}
} cloudMap;
struct Tree {void setInputCloud(int){}} kdtreeLocalMap;
bool _map_ok=false;
default_random_engine eng;
uniform_real_distribution<double> rand_x,rand_y,rand_w,rand_h,rand_inf;
uniform_real_distribution<double> rand_radius_,rand_radius2_,rand_theta_,rand_z_;
int _obs_num=200,circle_num_=200;
double _x_l=-20,_x_h=20,_y_l=-20,_y_h=20;
double _w_l=.5,_w_h=.7,_h_l=0.,_h_h=3.;
double _resolution=.1,_init_x=-18.,_init_y=0.,_min_dist=1.2;
double radius_l_=.5,radius_h_=.7,z_l_=.7,z_h_=.8,theta_=.5;
'''
MAIN=r'''
int main(int argc,char**argv){
 if(argc!=3)return 2;
 eng.seed(stoul(argv[1])); RandomMapGenerateCylinder();
 ofstream stream(argv[2],ios::binary);
 for(auto p:cloudMap.points){float xyz[3]={p.x,p.y,p.z};stream.write((char*)xyz,sizeof(xyz));}
 cout<<cloudMap.points.size()<<endl;
 return stream.good()?0:3;
}
'''


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/runs/ego-navigation-inputs-v1'));a=p.parse_args()
    import open3d as o3d
    a.root.mkdir(parents=True,exist_ok=True);assets=a.root/'assets';assets.mkdir(exist_ok=True)
    scenes=a.root/'scenes';scenes.mkdir(exist_ok=True)
    source=UPSTREAM/'random_forest_sensing.cpp';assert sha(source)==SOURCE_SHA
    function=extract_cpp_function(source.read_text(),'RandomMapGenerateCylinder')
    cpp=a.root/'official_generator_transport_adapter.cpp';cpp.write_text(HARNESS+function+MAIN)
    binary=a.root/'official_generator'
    subprocess.run(['g++','-O2','-std=c++14','-I/usr/include/eigen3',str(cpp),'-o',str(binary)],check=True)
    configuration=dict(source_commit=COMMIT,source_sha256=SOURCE_SHA,function_sha256=hashlib.sha256(function.encode()).hexdigest(),
        compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
        seeds=[0,1,2],bounds=[[-20,-20,0],[20,20,3]],resolution=.1,pillars=200,rings=200,min_distance=1.2,
        parameter_source='run_in_sim.launch + optional random_forest block in simulator.xml',
        adaptations=['Original C++ function verbatim; ROS/PCL transport stubs only',
            'explicit default_random_engine seed replaces random_device; GCC implementation pinned',
            'upstream ring radius endpoints .7,.5 reversed: sort to valid [.5,.7] before any experiment',
            'all points quantized to .1m cubes, clipped to declared workspace; exposed faces define synthetic world',
            '192 synthetic depth frames; common normalized robot and 20 tasks, not EGO closed-loop benchmark'])
    # libstdc++ maps default_random_engine seeds 0 and 1 to the same state.
    # Use distinct positive seeds 1,2,3, name them explicitly, not duplicate maps.
    configuration['seeds']=[1,2,3]
    save(a.root/'generator_config.json',configuration)
    spec=importlib.util.spec_from_file_location('native_prepare',ROOT/'scripts/prepare-ompl-native-benchmark.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    # Same previously audited camera-target safeguard; retain all 192 frames.
    src=(ROOT/'scripts/prepare-ompl-native-benchmark.py').read_text()
    old='target=pool[(i*353+711)%len(pool)]'
    assert src.count(old)==1
    src=src.replace(old,old+'\n        if np.linalg.norm(target-origin)<1e-10:\n            target=pool[((i*353+711)+1)%len(pool)]')
    exec(compile(src,'prepare-native[distinct-camera-target]','exec'),module.__dict__)
    exporter=Path('/runs/certified-free-inputs-v1/assimp_mesh')
    for seed in configuration['seeds']:
        name='EGO_forest_seed'+str(seed);out=scenes/name
        if (out/'manifest.json').exists():
            assert (out/'asset_provenance.json').exists();continue
        raw=assets/(name+'.bin');subprocess.run([str(binary),str(seed),str(raw)],check=True)
        points=np.fromfile(raw,np.float32).reshape(-1,3)
        cells=np.floor(points/.1).astype(np.int64)
        cells=cells[((cells>=np.array([-200,-200,0]))&(cells<np.array([200,200,30]))).all(1)]
        cells=np.unique(cells,axis=0)
        tri=voxel_boundary_triangles(cells,.1)
        mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(tri.reshape(-1,3)),
            o3d.utility.Vector3iVector(np.arange(tri.size//3).reshape(-1,3)))
        asset=assets/(name+'.ply');assert o3d.io.write_triangle_mesh(str(asset),mesh)
        lines=['[problem]','world = '+asset.name]
        for key,values in [('volume.min',[-20,-20,0]),('volume.max',[20,20,3]),('start',[-18,0,1]),('goal',[19,0,1])]:
            lines += [key+'.'+axis+' = '+str(x) for axis,x in zip('xyz',values)]
        (assets/(name+'.cfg')).write_text('\n'.join(lines)+'\n')
        module.prepare(scenes,name,exporter,views=192,episodes=20,width=160,height=120,source_dir=assets)
        save(out/'asset_provenance.json',dict(dataset='EGO-Planner official random forest generator; common-task surface adapter',
            source_commit=COMMIT,official_url='https://github.com/ZJU-FAST-Lab/ego-planner/tree/'+COMMIT,
            proxy=False,synthetic=True,seed=seed,source_hashes={p.name:sha(p) for p in UPSTREAM.iterdir() if p.is_file()},
            generator_configuration=configuration,raw_pointcloud_sha256=sha(raw),raw_points=len(points),
            occupied_reference_cells=len(cells),reference_triangles=len(tri),asset_sha256=sha(asset),
            native_preparation_adapter_sha256=hashlib.sha256(src.encode()).hexdigest(),
            warning='Voxel-union reference world from official points, not a real GT mesh or unmodified EGO flight experiment'))
        print(name,'prepared',flush=True)
    save(a.root/'manifest.json',dict(scenes=['EGO_forest_seed'+str(s) for s in configuration['seeds']],
        generator=configuration,script_sha256=sha(__file__),module_sha256=sha(ROOT/'src/gmmapro/navigation/planning_scene_assets.py')))


if __name__=='__main__':main()
