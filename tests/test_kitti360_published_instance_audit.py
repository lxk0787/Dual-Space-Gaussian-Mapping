import importlib.util
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('published_audit',Path(__file__).resolve().parents[1]/'scripts/audit-kitti360-published-instances.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def test_separates_wrong_class_from_fragmented_geometry_without_modifying_predictions():
    g=np.full(200,26);ids=np.ones(200,int);p=np.ones(200,int)
    wrong=audit.overlap_diagnostics(g,ids,p,np.array([0,11]))
    assert wrong['best_iou_ignoring_category']==1 and wrong['best_iou_matching_category']==0
    p[100:]=2
    split=audit.overlap_diagnostics(g,ids,p,np.array([0,26,26]))
    assert split['best_iou_ignoring_category']==.5 and split['fragment_fraction']==1
    assert split['merge_fraction']==0 and split['unlabeled_target_points']==0


def test_merge_counts_two_gt_objects_inside_same_prediction():
    g=np.full(200,26);ids=np.r_[np.ones(100,int),np.full(100,2)];p=np.ones(200,int)
    merged=audit.overlap_diagnostics(g,ids,p,np.array([0,26]))
    assert merged['merge_fraction']==1 and merged['fragment_fraction']==0
