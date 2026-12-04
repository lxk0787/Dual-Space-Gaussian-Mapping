import copy
import numpy as np

from gmmapro.outdoor.semantic_map import GaussianSemanticConfig, GaussianSemanticMap
from test_outdoor_semantic_map import FakeNativeMap


class ReferenceMap(GaussianSemanticMap):
    def _mode_index_key(self, mode):
        c = np.floor(mode.center / self.config.mode_index_cell_m).astype(np.int64)
        return (int(mode.parent_component_id), int(mode.class_id), *map(int,c))

    def _update_local_mode(self, mode, *args, **kwargs):
        self._deindex_mode(mode.mode_id)
        return super()._update_local_mode(mode, *args, **kwargs)

    def _expire_tentative_modes(self, current_step):
        threshold = current_step-self.config.mode_tentative_max_age_frames
        expired=[m.mode_id for m in sorted(self._local_modes.values(),key=lambda m:m.mode_id)
                 if m.state=="tentative" and m.last_update_step<threshold]
        for mid in expired:self._rollback_mode(mid,"tentative_window_expired")


def test_scalar_index_ieee_cell_boundaries():
    mapper=GaussianSemanticMap(FakeNativeMap(),GaussianSemanticConfig(mode_index_cell_m=1.25))
    reference=ReferenceMap(FakeNativeMap(),mapper.config)
    from types import SimpleNamespace
    for scale in (-1000.,-1.,0.,1.,1000.):
        center=np.array([scale*1.25]*3)
        for p in (center,np.nextafter(center,np.inf),np.nextafter(center,-np.inf)):
            m=SimpleNamespace(center=p,parent_component_id=2**40,class_id=7)
            assert mapper._mode_index_key(m)==reference._mode_index_key(m)


def test_index_motion_and_expiration_exact_vs_redundant_reference():
    config=GaussianSemanticConfig(adaptive_spatial_modes=True,mode_activation_observations=3,
        mode_activation_view_bins=2,mode_tentative_max_age_frames=3,mode_retain_rolled_back=False)
    fast=GaussianSemanticMap(FakeNativeMap(),config)
    slow=ReferenceMap(FakeNativeMap(),config)
    rng=np.random.RandomState(4)
    for step in range(12):
        for mapper in (fast,slow):mapper._selected_frame_step=step
        center=rng.uniform(-2,2,3)
        for mapper in (fast,slow):
            mapper._create_local_mode(10,1,1.,center,np.outer(center,center)+np.eye(3)*.02,
                                      step,np.array([0.,-3.,0.]))
        ids=list(fast._local_modes)
        for mid in ids[::2]:
            p=rng.uniform(-3,3,3)
            for mapper in (fast,slow):
                mapper._update_local_mode(mapper._local_modes[mid],1.,p,np.outer(p,p)+np.eye(3)*.02,
                                          step,np.array([3.,0.,0.]))
        if step%3==0:
            # Reverse insertion order, proving rollback order is explicit.
            for mapper in (fast,slow):mapper._local_modes=dict(reversed(list(mapper._local_modes.items())))
        for mapper in (fast,slow):mapper._expire_tentative_modes(step)
        assert fast._mode_spatial_index==slow._mode_spatial_index
        assert fast._mode_index_key_by_id==slow._mode_index_key_by_id
        assert fast._mode_rollback_events==slow._mode_rollback_events
        assert fast._local_modes.keys()==slow._local_modes.keys()
        for mid,m in fast._local_modes.items():
            r=slow._local_modes[mid]
            for key,value in vars(m).items():np.testing.assert_array_equal(value,getattr(r,key))
