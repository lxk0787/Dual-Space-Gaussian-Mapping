import importlib.util
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('contact_witness',Path(__file__).resolve().parents[1]/'scripts/audit-navigation-contact-witnesses.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_segment_interior_witness_and_no_false_clear_claim():
    tri=np.array([[[0,0,0],[4,0,0],[0,4,0]]],float)
    w=module.witness([1,1,-1],[1,1,1],tri)
    assert w is not None and abs(w['distance_m'])<1e-12 and abs(w['t']-.5)<1e-12
    assert module.witness([1,1,1],[2,1,1],tri) is None


def test_parallel_edge_and_degenerate_geometry_witness():
    tri=np.array([[[0,0,0],[0,4,0],[0,0,0]]],float)
    w=module.witness([.1,-1,0],[.1,5,0],tri)
    assert w is not None and abs(w['distance_m']-.1)<1e-12
    assert module.witness([5,5,5],[5,5,5],tri) is None
