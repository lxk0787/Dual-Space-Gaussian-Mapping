import importlib.util
from pathlib import Path


def test_report_covers_all_datasets_and_adapted_findanything_names():
    path=Path(__file__).parents[1]/'scripts/report-outdoor-identity-ontology.py'
    spec=importlib.util.spec_from_file_location('ontology_report_test',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    assert [s[2] for s in m.SCENES]==[955,4071,103,112,145]
    rows=[{'scene':'kitti360_0000','method':'FindAnything-StereoSmall-adapted'},
          {'scene':'semantickitti_08','method':'FindAnything-adapted'}]
    assert m.get(rows,'kitti360_0000','FindAnything')==rows[0]
    assert m.get(rows,'semantickitti_08','FindAnything')==rows[1]
