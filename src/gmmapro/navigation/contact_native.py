"""Optional CPU native contact evaluator, explicitly selected by audit runners.

Build artifacts are content-addressed under /runs, never in the source tree.
No monkeypatch is performed on import. Kernel agreement must be audited before
using it to accelerate a baseline. Same formula/bounds; different scalar solver.
"""
import ctypes
import hashlib
import subprocess
from pathlib import Path
import numpy as np


def load_contact(build_root=Path('/runs/navigation-contact-native-build')):
    source=Path(__file__).with_suffix('.cpp');digest=hashlib.sha256(source.read_bytes()).hexdigest()
    folder=Path(build_root)/digest;folder.mkdir(parents=True,exist_ok=True);library=folder/'contact.so'
    if not library.exists():
        command=['g++','-std=c++14','-O3','-DNDEBUG','-shared','-fPIC','-I/usr/include/eigen3',str(source),'-o',str(library)]
        subprocess.run(command,check=True,capture_output=True,text=True)
    dll=ctypes.CDLL(str(library));fn=dll.gmmap_contact
    pointer=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    fn.argtypes=[pointer,pointer,pointer,pointer];fn.restype=ctypes.c_int
    def contact(displacement,a,b):
        d=np.ascontiguousarray(displacement,dtype=np.float64);A=np.ascontiguousarray(a,dtype=np.float64);B=np.ascontiguousarray(b,dtype=np.float64)
        if d.shape!=(3,) or A.shape!=(3,3) or B.shape!=(3,3):raise ValueError('3D contact arrays required')
        out=np.empty(5);status=fn(d,A,B,out)
        if status:raise ValueError('invalid native contact inputs, code '+str(status))
        return dict(value=float(out[0]),gamma=float(out[1]),translation_gradient=out[2:].copy())
    contact.source_sha256=digest
    contact.library_sha256=hashlib.sha256(library.read_bytes()).hexdigest()
    contact.library_path=str(library)
    return contact
