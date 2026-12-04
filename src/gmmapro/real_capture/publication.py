"""Deployment-only publication adapter; does not alter a single map update.

The public benchmark still exports its identical evaluation surface and full
TSDF shadow state. Real captures need the native occupied/free map plus object
readout, not a hundred-million-vertex duplicate mesh. Runtime TSDF memory and
the lack of full-mapper resumability remain explicit in the receipt.
"""
from pathlib import Path
from .io import atomic_json


def install(runtime_class,scope):
    if (scope.get('experiment_kind')!='real_capture_sensor_only' or scope.get('benchmark_dataset') is not None
            or scope.get('accuracy_evaluated') is not False):
        raise ValueError('Readout-only publication is forbidden for benchmark evaluation')
    def require(runtime):
        if runtime.backend_name!='gmmap_instance' or runtime.gmmap_condition!='common_surface':
            raise ValueError('Only the frozen real-capture indoor backend is supported')
        if getattr(runtime,'gmmap_final_ovi_surface_compaction',False):
            raise ValueError('A surface-dependent final fit cannot use readout-only publication')
    def mesh(runtime,output_folder,frame_num):
        require(runtime);runtime.last_surface_path=None
        atomic_json(Path(output_folder)/'sensor_publication_policy.json',dict(scope=scope,
            evaluation_mesh_generated=False,all_online_map_updates_preserved=True,
            reason='Real RGB-D deployment readout, not a common-surface accuracy evaluation',
            tsdf_used_for_identity_during_mapping=True,resumable_full_mapper=False))
        return True
    def save(runtime,output_folder):
        require(runtime)
        result=dict(runtime.backend.save_artifacts(str(output_folder)))
        result['sensor_publication']=dict(readout_only=True,resumable_full_mapper=False,
            native_occupied_free_and_object_gmm_saved=True,tsdf_shadow_serialized=False,
            runtime_tsdf_memory_still_counted=True,scope=scope)
        atomic_json(Path(output_folder)/'sensor_publication.json',result['sensor_publication'])
        return result
    runtime_class.generate_instance_mesh=mesh
    runtime_class.save_map_artifacts=save
