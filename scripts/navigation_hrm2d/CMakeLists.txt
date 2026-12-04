cmake_minimum_required(VERSION 3.10)
project(hrm2d_controlled LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE Release)
option(REPAIR_REFINEMENT "Resize official HRM2D intersection buffers before refined sweeps" OFF)
option(COMMON_PLANAR "Common radius-.2 planar task" OFF)
set(HRM_ROOT /data/external/navigation_references/hrm CACHE PATH "Pinned official HRM checkout")
find_package(Eigen3 REQUIRED)
add_executable(hrm2d_controlled runner.cpp
 ${HRM_ROOT}/src/planners/HRM2D.cpp
 ${HRM_ROOT}/src/datastructure/FreeSpace2D.cpp
 ${HRM_ROOT}/src/datastructure/MultiBodyTree2D.cpp
 ${HRM_ROOT}/src/datastructure/Interval.cpp
 ${HRM_ROOT}/src/geometry/SuperEllipse.cpp
 ${HRM_ROOT}/src/geometry/SuperQuadrics.cpp
 ${HRM_ROOT}/src/geometry/TightFitEllipsoid.cpp
 ${HRM_ROOT}/src/geometry/LineIntersection.cpp
 ${HRM_ROOT}/src/geometry/PointInPoly.cpp
 ${HRM_ROOT}/src/util/DistanceMetric.cpp
 ${HRM_ROOT}/src/util/ExponentialFunction.cpp
 ${HRM_ROOT}/src/util/InterpolateSE3.cpp)
target_include_directories(hrm2d_controlled PRIVATE ${HRM_ROOT}/include ${EIGEN3_INCLUDE_DIRS})
if(REPAIR_REFINEMENT)
 target_compile_definitions(hrm2d_controlled PRIVATE REPAIR_REFINEMENT=1)
endif()
if(COMMON_PLANAR)
 target_compile_definitions(hrm2d_controlled PRIVATE COMMON_PLANAR=1)
endif()
target_include_directories(hrm2d_controlled PRIVATE
 /data/external/navigation_dependencies/fcl-0.6.1/include
 /data/external/navigation_dependencies/fcl-build/include
 /data/external/navigation_dependencies/prefix/include)
