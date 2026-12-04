import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('prepare_tartanground', Path(__file__).parents[1]/'scripts/prepare-tartanground-expansion.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_download_plan_is_bounded_to_one_camera_and_one_trajectory(tmp_path):
    config = {'new_heldout_environments':['Nature'], 'sequence':'Data_omni/P0000'}
    names = [f'Nature/Data_omni/P0000/{m}_lcam_front.zip' for m in ('image','depth','seg')]
    names += ['Nature/Data_omni/P0000/metadata.zip','Nature/seg_labels.zip','Nature/Nature_sem_pcd.zip']
    catalog = tmp_path/'catalog.txt'
    catalog.write_text('\n'.join(f'{n} 0.1 G' for n in names)+ '\nOther/extra.zip 100 G')
    rows = module.plan(config,catalog)
    assert [r['filename'] for r in rows] == names
    assert sum(r['approximate_bytes'] for r in rows) == 600_000_000
    config['new_heldout_environments'] = ['Missing']
    with pytest.raises(KeyError): module.plan(config,catalog)


def test_extract_rejects_traversal_and_preserves_existing_files(tmp_path):
    import zipfile
    z = tmp_path/'bad.zip'
    with zipfile.ZipFile(z,'w') as f: f.writestr('../escape','bad')
    with pytest.raises(ValueError,match='unsafe'): module.safe_extract(z,tmp_path/'out')
    with zipfile.ZipFile(z,'w') as f: f.writestr('images/0.png','data')
    assert module.safe_extract(z,tmp_path/'out') == 1
    with pytest.raises(FileExistsError): module.safe_extract(z,tmp_path/'out')
    assert (tmp_path/'out/images/0.png').read_text() == 'data'
