import importlib.util
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


def _write(path, order, faces, *, identity=7):
    points=np.array([(0.,0.,0.),(1.,0.,0.),(0.,1.,0.),(1.,1.,0.)])
    vertex=np.zeros(4,dtype=[("x","f4"),("y","f4"),("z","f4"),
                            ("red","u1"),("green","u1"),("blue","u1"),("id","i4")])
    for i,k in enumerate(("x","y","z")): vertex[k]=points[order,i]
    vertex["id"]=identity
    triangles=np.empty(len(faces),dtype=[("vertex_index","O")])
    inverse=np.argsort(order)
    for i,face in enumerate(faces): triangles[i][0]=inverse[np.array(face,np.int32)]
    PlyData([PlyElement.describe(vertex,"vertex"),PlyElement.describe(triangles,"face")],text=True).write(path)


def test_mesh_audit_handles_parallel_order_but_detects_label_or_topology_changes(tmp_path):
    script=Path(__file__).resolve().parents[1]/"scripts/generate-findanything-stereo-audit-report.py"
    spec=importlib.util.spec_from_file_location("stereo_report",script)
    report=importlib.util.module_from_spec(spec); spec.loader.exec_module(report)
    a,b,c,d=(tmp_path/name for name in ("a.ply","b.ply","c.ply","d.ply"))
    _write(a,[0,1,2,3],[(0,1,2),(1,3,2)])
    _write(b,[3,2,0,1],[(2,3,1),(2,1,0)])
    _write(c,[3,2,0,1],[(2,3,1),(2,1,0)],identity=8)
    _write(d,[0,1,2,3],[(0,1,3),(0,3,2)])
    assert a.read_bytes()!=b.read_bytes()
    assert report.mesh_signature(a)==report.mesh_signature(b)
    assert report.mesh_signature(a)!=report.mesh_signature(c)
    assert report.mesh_signature(a)!=report.mesh_signature(d)
