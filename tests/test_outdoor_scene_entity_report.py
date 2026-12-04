import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('scene_entity_report',ROOT/'scripts/report-outdoor-scene-entity.py')
report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)


def fixture_run(tmp_path):
    def write(name,value):
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value))
    write('config.json',{'candidate':'U16'})
    config=report.record(tmp_path/'config.json')
    write('manifest.json',dict(status='complete',failures=[],config=config,source_files=[],
                              contract=dict(gt_in_mapping=False,vocabulary_in_identity=False)))
    write('config.resolved.json',dict(selected_frames=[0,10]))
    write('summary.json',dict(frames=2))
    write('maps/scene_entity_state.json',dict(aliases={'3':1}))
    (tmp_path/'raw_predictions').mkdir()
    np.savez(tmp_path/'raw_predictions/identity_surface.npz',entity_ids=[1,2],instance_ids=[1,0])
    np.savez(tmp_path/'raw_predictions/gmmap_ellipsoids.npz',semantic_labels=[0,0])
    return config['sha256']


def test_report_rejects_partial_or_changed_frame_contract(tmp_path):
    digest=fixture_run(tmp_path)
    report.validate_run(tmp_path,2,[0,10],digest)
    with pytest.raises(ValueError,match='frame protocol'):
        report.validate_run(tmp_path,2,[0,11],digest)
    manifest=report.read(tmp_path/'manifest.json');manifest['status']='mapping'
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='incomplete'):
        report.validate_run(tmp_path,2,[0,10],digest)


def test_report_rejects_background_instance_and_language_on_gaussians(tmp_path):
    digest=fixture_run(tmp_path)
    np.savez(tmp_path/'raw_predictions/identity_surface.npz',entity_ids=[1,2],instance_ids=[1,2])
    with pytest.raises(ValueError,match='context exported'):
        report.validate_run(tmp_path,2,[0,10],digest)
    np.savez(tmp_path/'raw_predictions/identity_surface.npz',entity_ids=[1,2],instance_ids=[1,0])
    np.savez(tmp_path/'raw_predictions/gmmap_ellipsoids.npz',semantic_labels=[0,3])
    with pytest.raises(ValueError,match='Gaussian contains'):
        report.validate_run(tmp_path,2,[0,10],digest)
