from pathlib import Path
import pytest
from gmmapro.real_capture.publication import install


def test_readout_publication_never_calls_evaluation_mesh_or_shadow_serialization(tmp_path):
    class Backend:
        def save_artifacts(self,path):
            Path(path).mkdir();(Path(path)/'map.gmmap').write_bytes(b'native geometry test fixture')
            return dict(total_serialized=28)
    class Runtime:
        backend_name='gmmap_instance';gmmap_condition='common_surface';backend=Backend()
        last_surface_path='old'
        def generate_instance_mesh(self,*args):raise AssertionError('No deployment mesh required')
        def save_map_artifacts(self,*args):raise AssertionError('Do not serialize TSDF shadow for readout publication')
        def memory_breakdown(self):return dict(native=10,tsdf_shadow=12345)
    scope=dict(experiment_kind='real_capture_sensor_only',benchmark_dataset=None,accuracy_evaluated=False)
    install(Runtime,scope);r=Runtime()
    assert r.generate_instance_mesh(tmp_path,'200') and r.last_surface_path is None
    result=r.save_map_artifacts(tmp_path/'serialized_map')
    assert not result['sensor_publication']['resumable_full_mapper']
    assert r.memory_breakdown()['tsdf_shadow']==12345
    assert (tmp_path/'serialized_map/map.gmmap').exists()


def test_deployment_hooks_cannot_skip_public_benchmark_surface():
    with pytest.raises(ValueError,match='forbidden'):
        install(type('R',(),{}),dict(experiment_kind='benchmark',benchmark_dataset='replica',accuracy_evaluated=True))
