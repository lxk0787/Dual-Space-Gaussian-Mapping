"""Independent online observer for the local-only publication control."""
import time

from .field_observer import OutdoorFieldObserver
from .field_replay import atomic_json
from .local_core_refinement import decode_local_surface


class LocalFieldObserver(OutdoorFieldObserver):
    def export(self, mapper, xyz, labels, confidence, instance_ids, *,
               graph_mapping, radii, **kwargs):
        if self.capture_only:
            return super().export(mapper, xyz, labels, confidence, instance_ids,
                                  graph_mapping=graph_mapping, radii=radii, **kwargs)
        tick = time.perf_counter()
        self.backend.save(self.output / 'field_map')
        core_ids = kwargs.get('reference_core_ids', instance_ids)
        if core_ids is None:
            core_ids = instance_ids
        out = decode_local_surface(self.backend, xyz, labels, confidence, core_ids,
                                   graph_mapping, radii)
        details = dict(self.backend.ledger.statistics(),
                       condition='local_only_publication_v1',
                       local_publication=out[5], export_s=time.perf_counter() - tick,
                       files={p.name: p.stat().st_size for p in (self.output / 'field_map').iterdir() if p.is_file()})
        atomic_json(self.output / 'field_export.json', details)
        return (*out[:4], details)
