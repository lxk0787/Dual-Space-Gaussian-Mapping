"""Auxiliary capture namespaces cannot change the frozen R inference path."""
from dataclasses import replace

import numpy as np
from scipy.ndimage import minimum_filter, maximum_filter

from gmmapro.outdoor.field_backend import FieldBackend
from gmmapro.outdoor.field_evidence import FieldConfig
from gmmapro.outdoor.field_regions import REGION_BASE
from test_outdoor_field import backend_observations


def with_residual(obs, residual_id):
    mask=np.r_[obs.entities,residual_id][None]
    boundary=(mask>0)&((minimum_filter(mask,size=3,mode='constant',cval=0)!=mask)
                      |(maximum_filter(mask,size=3,mode='constant',cval=0)!=mask))
    return replace(obs,points=np.vstack((obs.points,[[1.,0,0]])),entities=mask[0],
        colors=np.vstack((obs.colors,[[0.,0,0]])),pixel_rc=np.column_stack((np.zeros(9,int),np.arange(9))),
        boundary=boundary[0],depth=np.full((1,9),2.),entity_mask=mask,
        native_components=np.r_[obs.native_components,np.uint64(0)],
        native_likelihood=np.r_[obs.native_likelihood,0.],native_labels=np.r_[obs.native_labels,0],
        feature_ids=np.r_[obs.feature_ids,REGION_BASE+1] if residual_id else obs.feature_ids,
        features=np.vstack((obs.features,[[.5,.5]])) if residual_id else obs.features,
        feature_weights=np.r_[obs.feature_weights,1.] if residual_id else obs.feature_weights)


def test_residual_capture_cannot_change_r_graph_labels_or_language(tmp_path):
    plain,captured=FieldBackend(FieldConfig(stage='R')),FieldBackend(FieldConfig(stage='R'))
    for obs,snapshot,lineage in backend_observations(6):
        first,second=with_residual(obs,0),with_residual(obs,REGION_BASE+1)
        np.testing.assert_array_equal(first.boundary[:8],second.boundary[:8])
        a,_=plain.update(first,snapshot,lineage);b,_=captured.update(second,snapshot,lineage)
        np.testing.assert_array_equal(a,b)
        assert plain.graph._positive==captured.graph._positive
        assert plain.ledger.state()==captured.ledger.state()
    plain.save(tmp_path/'plain');captured.save(tmp_path/'captured')
    for filename in ('field_geometry.npz','field_language_bank.npz','field_modes.npz','field_query.npz'):
        with np.load(tmp_path/'plain'/filename) as left,np.load(tmp_path/'captured'/filename) as right:
            assert set(left.files)==set(right.files)
            for key in left.files:np.testing.assert_array_equal(left[key],right[key])
